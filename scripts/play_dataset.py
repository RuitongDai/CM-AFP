"""Play E1 reference motions from the NPZ files produced by csv_to_npz.py."""

import argparse
from pathlib import Path
from queue import SimpleQueue
import time

import mujoco
import numpy as np


ASSETS = Path(__file__).resolve().parents[1] / "cm-afp" / "asset"
MODEL = ASSETS / "robot/E1/mjcf/E1_25dof.xml"
DATASET = ASSETS / "motion/npz"


def load_motion(path: Path, model: mujoco.MjModel) -> tuple[np.ndarray, float]:
  # The converter stores the pelvis first, followed by the other robot bodies.
  with np.load(path, allow_pickle=False) as motion:
    fps = float(motion["fps"].item())
    joints = motion["joint_pos"]
    positions = motion["body_pos_w"]
    quaternions = motion["body_quat_w"]
    frames = len(joints)
    if (
      frames == 0
      or joints.shape != (frames, model.nq - 7)
      or positions.shape != (frames, model.nbody - 1, 3)
      or quaternions.shape != (frames, model.nbody - 1, 4)
    ):
      raise ValueError(f"{path}: expected a clip for the E1 25-DOF model")
    # NPZ and MJCF use wxyz here. Only the source CSV used xyzw.
    poses = np.column_stack((positions[:, 0], quaternions[:, 0], joints))
  if not np.isfinite(fps) or fps <= 0 or not np.isfinite(poses).all():
    raise ValueError(f"{path}: invalid pose or frame rate")
  return poses, fps


def set_frame(model, data, pose):
  data.qpos[:] = pose
  mujoco.mj_forward(model, data)


def setup_camera(camera, model):
  camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  camera.trackbodyid = model.body("pelvis").id
  camera.distance = 2.8
  camera.azimuth = 105
  camera.elevation = -12


def play(paths, model, speed):
  import mujoco.viewer

  data = mujoco.MjData(model)
  keys = SimpleQueue()
  index = 0
  paused = False

  def select(i):
    poses, fps = load_motion(paths[i], model)
    print(f"[{i + 1}/{len(paths)}] {paths[i].name} | {len(poses)} frames | {fps:g} Hz", flush=True)
    return poses, fps

  poses, fps = select(index)
  set_frame(model, data, poses[0])
  print("Space: pause/resume | N/P: next/previous clip | close window to exit", flush=True)
  with mujoco.viewer.launch_passive(model, data, key_callback=keys.put) as viewer:
    with viewer.lock():
      setup_camera(viewer.cam, model)
      viewer.opt.geomgroup[3] = 0
    frame = 0
    deadline = time.monotonic()
    while viewer.is_running():
      while not keys.empty():
        key = keys.get()
        if key == ord(" "):
          paused = not paused
        elif key in (ord("N"), ord("P")):
          index = (index + (1 if key == ord("N") else -1)) % len(paths)
          poses, fps = select(index)
          frame = 0
          deadline = time.monotonic()
      if frame == len(poses):
        if len(paths) > 1:
          index = (index + 1) % len(paths)
          poses, fps = select(index)
        frame = 0
      with viewer.lock():
        set_frame(model, data, poses[frame])
      viewer.sync()
      if not paused:
        frame += 1
      period = min(1 / 30, 1 / (fps * speed)) if paused else 1 / (fps * speed)
      deadline = max(deadline + period, time.monotonic())
      time.sleep(max(0, deadline - time.monotonic()))


def export_video(path, output, model, speed):
  import imageio_ffmpeg

  poses, fps = load_motion(path, model)
  data = mujoco.MjData(model)
  camera = mujoco.MjvCamera()
  setup_camera(camera, model)
  options = mujoco.MjvOption()
  options.geomgroup[3] = 0
  output.parent.mkdir(parents=True, exist_ok=True)
  with mujoco.Renderer(model, width=640, height=480) as renderer:
    writer = imageio_ffmpeg.write_frames(str(output), (640, 480), fps=fps * speed)
    writer.send(None)
    try:
      for pose in poses:
        set_frame(model, data, pose)
        renderer.update_scene(data, camera=camera, scene_option=options)
        writer.send(renderer.render().tobytes())
    finally:
      writer.close()
  print(f"Saved {len(poses)} frames to {output}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("motion", nargs="?", type=Path, default=DATASET,
                      help="One NPZ file or a directory of clips (default: project dataset)")
  parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
  parser.add_argument("--video", type=Path, help="Render a single clip to a local MP4")
  args = parser.parse_args()
  if not np.isfinite(args.speed) or args.speed <= 0:
    parser.error("--speed must be positive and finite")
  paths = sorted(args.motion.glob("*.npz")) if args.motion.is_dir() else [args.motion]
  if not paths or not all(p.is_file() and p.suffix.lower() == ".npz" for p in paths):
    parser.error(f"No NPZ motion found at {args.motion}")
  model = mujoco.MjModel.from_xml_path(str(MODEL))
  if args.video:
    if len(paths) != 1 or args.video.suffix.lower() != ".mp4":
      parser.error("--video requires one motion and an .mp4 output path")
    export_video(paths[0], args.video, model, args.speed)
  else:
    play(paths, model, args.speed)


if __name__ == "__main__":
  main()
