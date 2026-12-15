"""Interactively align a fixed box with an E1 reference motion in Viser."""

import argparse
from dataclasses import replace
from html import escape
from math import cos, radians, sin
from pathlib import Path
from queue import Empty, SimpleQueue
import socket
import time

from mjviser import ViserMujocoScene
import mujoco
import numpy as np
import viser

from play_dataset import DATASET, MODEL, load_motion
from tasks.mimic.scene import (
  BOX_GEOM, BoxScene, box_scene_path, load_box_scene, save_box_scene,
)

LIMBS = {
  "左手": ["left_hand_collision"],
  "右手": ["right_hand_collision"],
  "左脚": [f"left_foot{i}_collision" for i in range(1, 8)],
  "右脚": [f"right_foot{i}_collision" for i in range(1, 8)],
}


class Reference:
  """Evaluate the reference pose without stepping dynamics or solving contacts."""

  def __init__(self, motion: Path):
    self.motion = motion
    self.original = load_box_scene(motion)
    self.initial = self.original or BoxScene(
      (0.65, 1.0, 0.6), (1.5, 0.0, 0.3), 0.0, "New box preset"
    )
    spec = mujoco.MjSpec.from_file(str(MODEL))
    self.initial.add_to(spec)
    self.model = spec.compile()
    self.poses, self.fps = load_motion(motion, self.model)
    if len(self.poses) < 2:
      raise ValueError("The timeline requires at least two frames.")
    self.data = mujoco.MjData(self.model)
    self.box_id = self.model.geom(BOX_GEOM).id
    # The editable Viser box replaces the static geometry rendered by mjviser.
    self.model.geom_rgba[self.box_id, 3] = 0
    self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    self.limbs = {
      name: [self.model.geom(g).id for g in geoms] for name, geoms in LIMBS.items()
    }

  def measure(self, frame: int, box: BoxScene):
    """Return signed minima and the nearest point on the box for each limb."""
    m, d, i = self.model, self.data, self.box_id
    d.qpos[:] = self.poses[frame]
    mujoco.mj_fwdPosition(m, d)
    # Query the two geoms directly. No broad-phase cache or physics step is used.
    m.geom_size[i] = box.half_size
    m.geom_rbound[i] = np.linalg.norm(box.half_size)
    d.geom_xpos[i] = box.center_m
    mujoco.mju_quat2Mat(d.geom_xmat[i], np.asarray(box.quat))
    result = {}
    segment = np.empty(6)
    for name, ids in self.limbs.items():
      best = float("inf")
      for geom in ids:
        distance = mujoco.mj_geomDistance(m, d, geom, i, mujoco.mjMAXVAL, segment)
        if distance < best:
          best = distance
          result[name] = distance, segment[3:].copy()
    return result


def box_values(box: BoxScene):
  x, y, z = box.center_m
  return (x, y, z - box.half_size[2], *box.size_m, box.yaw_deg)


def edited_box(previous: BoxScene, values, ground: bool, lock_front: bool) -> BoxScene:
  x, y, bottom, length, width, height, yaw = values
  if lock_front:
    # Keep the local -X face fixed when the length changes, including rotated boxes.
    shift = (length - previous.size_m[0]) / 2
    x += shift * cos(radians(yaw))
    y += shift * sin(radians(yaw))
  z = (0.0 if ground else bottom) + height / 2
  return BoxScene((length, width, height), (x, y, z), yaw, previous.source)


class SceneEditor:
  def __init__(self, server: viser.ViserServer, ref: Reference, frame: int):
    self.server, self.ref = server, ref
    self.box = self.saved = ref.initial
    self.frame = frame
    self.events = SimpleQueue()
    self.deadline = 0.0
    self.server.scene.set_up_direction("+z")
    self.robot = ViserMujocoScene(server, ref.model, num_envs=1)
    self.robot.camera_tracking_enabled = False
    self.robot.site_groups_visible = [False] * 6
    self.robot._sync_visibilities()
    self.cube = server.scene.add_box(
      "/box", color=(223, 145, 65), opacity=0.55, side="double", cast_shadow=False,
    )
    self.drag = server.scene.add_transform_controls(
      "/move", scale=0.45, active_axes=(True, True, False),
      disable_rotations=True, depth_test=False, visible=False,
    )
    self.drag.on_update(self._enqueue("drag", lambda h: h.position.copy()))
    self.points = {
      name: server.scene.add_icosphere(
        f"/contacts/{name}", radius=0.014, visible=False, cast_shadow=False
      ) for name in LIMBS
    }
    self._controls()
    self._sync_box(reset_ground=True)
    self.render()
    server.on_client_connect(lambda client: self.camera(client, "全景"))

  def camera(self, client, view):
    x, y, z = self.box.center_m
    target = np.array([x, y, z + self.box.half_size[2]])
    offset = np.array([0.0, -2.1, 0.06])
    if view == "全景":
      roots = self.ref.poses[:, :3]
      target = (roots.min(axis=0) + roots.max(axis=0)) / 2
      target[2] *= 0.85
      span = max(3.0, float(np.ptp(roots[:, 0])) + 1.2)
      offset = np.array([-0.22, -1.0, 0.3]) * span
    elif view == "俯视":
      offset = np.array([0.0, -0.001, 2.6])
    client.camera.up_direction = (0.0, 0.0, 1.0)
    client.camera.position = target + offset
    client.camera.look_at = target

  def _enqueue(self, name, read=None):
    # Capture browser events in order, ignoring programmatic slider updates.
    async def callback(event):
      if event.client_id is not None:
        self.events.put((name, read(event.target) if read else None))
    return callback

  def _controls(self):
    gui, ref = self.server.gui, self.ref
    gui.configure_theme(control_layout="fixed", control_width="large",
                        show_logo=False, show_share_button=False, brand_color=(12, 119, 129))
    last = len(ref.poses) - 1
    gui.add_html(f"<b>E1 · {escape(ref.motion.name)}</b>　{last + 1} 帧 · {ref.fps:g} Hz")
    self.status = gui.add_html("")
    self.seek = gui.add_slider("当前帧", 0, last, 1, self.frame)
    self.seek.on_update(self._enqueue("seek", lambda h: h.value))
    self.play = gui.add_checkbox("播放  ·  空格", False)
    self.play.on_update(self._enqueue("clock"))
    step = gui.add_button_group("步进", ("-10", "-1", "+1", "+10"))
    step.on_click(self._enqueue("step", lambda h: int(h.value)))
    for key, delta in (("arrowleft", -1), ("arrowright", 1)):
      for scale in (1, 10):
        n = scale * delta
        cmd = gui.add_command(f"步进 {n:+d} 帧", hotkey=key,
                              modifier="shift" if scale == 10 else None)
        cmd.on_trigger(lambda _, amount=n: self.events.put(("step", amount)))
    gui.add_command("播放 / 暂停", hotkey="space").on_trigger(
      lambda _: self.events.put(("toggle", None)))
    with gui.add_folder("速度与循环区间", expand_by_default=False):
      self.speed = gui.add_slider("倍速", 0.05, 2.0, 0.05, 0.5)
      self.loop = gui.add_checkbox("循环播放", True)
      self.bounds = gui.add_multi_slider("起止帧", 0, last, 1, (0, last), min_range=1)
      self.speed.on_update(self._enqueue("clock"))
      self.bounds.on_update(self._enqueue("clock"))
    view = gui.add_button_group("视角", ("全景", "侧视", "俯视"))
    view.on_click(lambda e: self.camera(e.client, e.target.value))
    self.distances = gui.add_html("")
    jump = gui.add_button_group("最小距离帧", tuple(LIMBS),
                                hint="在所选区间查找该部位间隙最小或穿透最深的一帧")
    jump.on_click(self._enqueue("minimum", lambda h: h.value))
    with gui.add_folder("箱体标定  ·  米 / 度"):
      self.ground = gui.add_checkbox("箱底贴地", True)
      self.front = gui.add_checkbox("改长度时固定前沿", False, hint="沿箱体局部 −X 面对齐")
      self.move = gui.add_checkbox("在场景中拖动 X / Y", False)
      self.move.on_update(self._enqueue("display"))
      self.ground.on_update(self._enqueue("edit"))
      self.fields = []
      controls = [
        ("中心 X", -5., 5., 0.0001), ("中心 Y", -5., 5., 0.0001),
        ("箱底 Z", -1., 3., 0.001), ("长度", 0.001, 4., 0.001),
        ("宽度", 0.001, 4., 0.001), ("高度", 0.001, 3., 0.001),
        ("偏航角", -180., 180., 0.01),
      ]
      for (label, low, high, step), value in zip(controls, box_values(self.box)):
        handle = gui.add_slider(label, min(low, value), max(high, value), step, float(value))
        handle.on_update(self._enqueue("edit"))
        self.fields.append(handle)
    self.save = gui.add_button("保存场景 JSON", color="teal")
    self.save.on_click(self._enqueue("save"))
    gui.add_button("恢复上次保存", color="gray").on_click(self._enqueue("reset"))
    with gui.add_folder("显示选项"):
      self.opacity = gui.add_slider("箱体不透明度", 0., 1., 0.01, 0.55)
      self.visual = gui.add_checkbox("机器人外观", True)
      self.collision = gui.add_checkbox("碰撞体", False)
      self.mark = gui.add_checkbox("标记接近与穿透位置", True)
      for handle in (self.opacity, self.visual, self.collision, self.mark):
        handle.on_update(self._enqueue("display"))
    gui.add_html(f'<small style="overflow-wrap:anywhere">{escape(str(box_scene_path(ref.motion)))}</small>')

  def _sync_box(self, reset_ground=False):
    for field, value in zip(self.fields, box_values(self.box)):
      if value < field.min:
        field.min = value
      if value > field.max:
        field.max = value
      field.value = value
    if reset_ground:
      self.ground.value = abs(box_values(self.box)[2]) < 1e-10
    self.fields[2].disabled = self.ground.value
    self.save.disabled = self.ref.original is not None and self.box == self.saved
    self.cube.position = self.box.center_m
    self.cube.dimensions = self.box.size_m
    self.cube.wxyz = self.box.quat
    self.drag.position = self.box.center_m
    self.status.content = ("● 有未保存的修改" if self.box != self.saved else
                           "已加载场景" if self.ref.original else "预设箱体 · 尚未写入文件")

  def render(self):
    measurements = self.ref.measure(self.frame, self.box)
    self.robot.update_from_mjdata(self.ref.data)
    self.seek.value = self.frame
    cells = []
    for name, (distance, point) in measurements.items():
      mm = 1000 * distance
      color = "#c24137" if mm < -5 else "#00856e" if mm <= 5 else "#64748b"
      marker = self.points[name]
      marker.visible = self.mark.value and mm <= 5
      if marker.visible:
        marker.position = point
        marker.color = (225, 60, 45) if mm < -5 else (0, 190, 142)
      cells.append(f'<span style="color:{color}">{name} <b>{mm:+.1f}</b></span>')
    self.distances.content = (
      f"<small>{self.frame / self.ref.fps:.2f} s　距离 mm · 正为间隙，负为穿透</small>"
      '<div style="display:grid;grid-template-columns:1fr 1fr;font-variant-numeric:tabular-nums">'
      + "".join(cells) + "</div>"
    )

  @property
  def period(self):
    # The numeric input can briefly hold zero while typing a fractional speed.
    return 1 / (self.ref.fps * max(0.05, min(2.0, self.speed.value)))

  def handle(self, event, value=None):
    if event in ("toggle", "clock"):
      if event == "toggle":
        self.play.value = not self.play.value
      self.deadline = time.monotonic() + self.period if self.play.value else 0.0
      start, end = self.bounds.value
      if self.play.value and not start <= self.frame < end:
        self.frame = start
    elif event == "minimum":
      self.play.value = False
      start, end = self.bounds.value
      self.frame = min(range(start, end + 1), key=lambda i: self.ref.measure(i, self.box)[value][0])
    elif event in ("seek", "step"):
      self.play.value = False
      target = value if event == "seek" else self.frame + value
      self.frame = max(0, min(len(self.ref.poses) - 1, target))
    elif event == "display":
      self.drag.visible = self.move.value
      self.cube.opacity = self.opacity.value
      self.robot.geom_groups_visible[2:4] = [self.visual.value, self.collision.value]
      self.robot._sync_visibilities()
    elif event == "reset":
      self.box = self.saved
      self._sync_box(reset_ground=True)
    elif event in ("drag", "edit"):
      values = [h.value for h in self.fields]
      if event == "drag":
        values[:2] = [round(float(v), 4) for v in value[:2]]
      try:
        self.box = edited_box(self.box, values, self.ground.value, self.front.value)
      except ValueError:
        self.status.content = "尺寸必须大于零，请检查输入"
        self.save.disabled = True
        return
      self._sync_box()
    elif event == "save" and not self.save.disabled:
      try:
        box = replace(self.box, source="Manually aligned with E1 in scripts/edit_scene.py")
        path = save_box_scene(self.ref.motion, box)
      except (OSError, ValueError) as exc:
        self.status.content = f"保存失败 · {escape(str(exc))}"
        return
      self.box = self.saved = self.ref.original = box
      self.save.disabled = True
      self.status.content = f"已保存 · {escape(path.name)}"
      print(f"Saved {path}", flush=True)

  def advance(self, now):
    start, end = self.bounds.value
    period = self.period
    ticks = 1 + int((now - self.deadline) / period)
    self.deadline += ticks * period
    self.frame += ticks
    if self.frame > end:
      if self.loop.value:
        self.frame = start + (self.frame - start) % (end - start + 1)
      else:
        self.frame = end
        self.play.value = False

  def run(self):
    # Viser callbacks enqueue work. Only this thread touches MuJoCo and writes files.
    while True:
      timeout = max(0., self.deadline - time.monotonic()) if self.play.value else 0.25
      try:
        event = self.events.get(timeout=timeout)
      except Empty:
        event = None
      if event is None and not self.play.value:
        continue
      with self.server.atomic():
        if event is not None:
          self.handle(*event)
        now = time.monotonic()
        if self.play.value and self.deadline and now >= self.deadline:
          self.advance(now)
        self.render()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("motion", type=Path, nargs="?", default=DATASET / "I11.npz")
  parser.add_argument("--frame", type=int, default=0, help="Initial frame (zero-based)")
  parser.add_argument("--port", type=int, default=8080)
  args = parser.parse_args()
  if args.motion.suffix.lower() != ".npz" or not args.motion.is_file():
    parser.error("Choose an existing E1 .npz file.")
  if not 1 <= args.port <= 65535:
    parser.error("Port must be in 1..65535.")
  try:
    ref = Reference(args.motion)
  except (KeyError, OSError, ValueError) as exc:
    parser.error(str(exc))
  if not 0 <= args.frame < len(ref.poses):
    parser.error(f"Frame must be in 0..{len(ref.poses) - 1}.")
  # Fail promptly on systems where Viser would retry blocked sockets indefinitely.
  try:
    with socket.socket() as probe:
      probe.bind(("127.0.0.1", 0))
  except OSError as exc:
    parser.error(f"Cannot open a local Viser port: {exc}")
  server = viser.ViserServer(host="127.0.0.1", port=args.port, label="E1 · 箱体标定")
  try:
    editor = SceneEditor(server, ref, args.frame)
    print(f"Open http://127.0.0.1:{server.get_port()}  ·  Ctrl+C to exit", flush=True)
    editor.run()
  except KeyboardInterrupt:
    pass
  finally:
    server.stop()


if __name__ == "__main__":
  main()
