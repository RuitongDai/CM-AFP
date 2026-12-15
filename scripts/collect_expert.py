"""Record E1 mimic policy rollouts with MuJoCo-Warp forces and accelerations."""

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cm-afp"))
from tasks.mimic.config import TASK_ID
from tasks.mimic.scene import BOX_GEOM, MOTIONS, configure_motion_scene


def add_recording_sensors(spec: mujoco.MjSpec, scene_hook) -> None:
  if scene_hook is not None:
    scene_hook(spec)
  for body in spec.bodies:
    if not body.name.startswith("robot/"):
      continue
    for label, kind in (
      ("lin", mujoco.mjtSensor.mjSENS_FRAMELINACC),
      ("ang", mujoco.mjtSensor.mjSENS_FRAMEANGACC),
    ):
      spec.add_sensor(
        name=f"record/{label}/{body.name}",
        type=kind,
        objtype=mujoco.mjtObj.mjOBJ_XBODY,
        objname=body.name,
      )


class Recorder:
  def __init__(self, env: ManagerBasedRlEnv, box):
    self.sim = env.sim
    self.robot = env.scene["robot"]
    self.box = box
    model = self.sim.mj_model
    device = self.sim.wp_data.qpos.device
    geoms = self.sim.wp_data.naconmax
    self.contact_ids = wp.array(np.arange(geoms, dtype=np.int32), device=device)
    self.contact_buffer = wp.zeros(geoms, dtype=wp.spatial_vector, device=device)
    self.body_ids = np.array([model.body(f"robot/{name}").id for name in self.robot.body_names])
    self.body_columns = {body: col for col, body in enumerate(self.body_ids)}
    self.box_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, BOX_GEOM)
    self.ground_id = model.geom("terrain").id
    self.geom_bodies = model.geom_bodyid
    self.acc_indices = {
      label: np.array([
        int(model.sensor(f"record/{label}/robot/{name}").adr.item()) + np.arange(3)
        for name in self.robot.body_names
      ])
      for label in ("lin", "ang")
    }

  def _forces(self) -> tuple[np.ndarray, np.ndarray]:
    data = self.sim.wp_data
    count = int(data.nacon.numpy()[0])
    if count > data.naconmax:
      raise RuntimeError("Contact capacity exceeded during expert collection.")
    ground = np.zeros((len(self.body_ids), 3), dtype=np.float32)
    box = np.zeros_like(ground)
    mjwarp.contact_force(self.sim.wp_model, data, self.contact_ids, True, self.contact_buffer)
    # contact_force returns force followed by torque, acting on geom 2.
    contact_forces = self.contact_buffer.numpy()[:count, :3]
    for (first, second), force in zip(data.contact.geom.numpy()[:count], contact_forces):
      for surface, result in ((self.ground_id, ground), (self.box_id, box)):
        if first == surface:
          col = self.body_columns.get(self.geom_bodies[second])
          if col is not None:
            result[col] += force
        elif second == surface:
          col = self.body_columns.get(self.geom_bodies[first])
          if col is not None:
            result[col] -= force
    return ground, box

  def sample(self, frame: int) -> dict:
    robot = self.robot.data
    ground, box = self._forces()
    sensors = self.sim.wp_data.sensordata.numpy()[0]
    position = robot.body_link_pos_w[0].cpu().numpy().copy()
    condition = np.zeros(2, dtype=np.float32)
    if self.box is not None:
      # Paper Eq. (3) uses world X and nominal length.
      axial = position[0, 0] - self.box.center_m[0]
      condition[:] = abs(axial) - self.box.half_size[0], 1 if axial < 0 else -1
    return {
      "reference_frame": frame,
      "joint_pos": robot.joint_pos[0].cpu().numpy().copy(),
      "joint_vel": robot.joint_vel[0].cpu().numpy().copy(),
      "body_pos_w": position,
      "body_quat_w": robot.body_link_quat_w[0].cpu().numpy().copy(),
      "body_lin_vel_w": robot.body_link_lin_vel_w[0].cpu().numpy().copy(),
      "body_ang_vel_w": robot.body_link_ang_vel_w[0].cpu().numpy().copy(),
      "ground_force_w": ground,
      "box_force_w": box,
      "contact_force_w": ground + box,
      "body_lin_acc_w": sensors[self.acc_indices["lin"]],
      "body_ang_acc_w": sensors[self.acc_indices["ang"]],
      "projected_gravity_b": robot.projected_gravity_b[0].cpu().numpy().copy(),
      "obstacle_condition": condition,
    }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("motion", type=Path)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--output-dir", type=Path)
  parser.add_argument("--rollouts", type=int, default=1)
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--allow-partial", action="store_true",
                      help="Keep failed rollouts as diagnostic files marked completed=False")
  args = parser.parse_args()
  if args.rollouts < 1 or not args.checkpoint.is_file():
    parser.error("Provide an existing checkpoint and a positive rollout count.")
  if args.allow_partial and args.output_dir is None:
    parser.error("Specify a separate --output-dir when saving diagnostic rollouts.")
  output = args.output_dir or MOTIONS / "expert" / args.motion.stem
  paths = [output / f"rollout_{index:03d}.npz" for index in range(args.rollouts)]
  if any(path.exists() for path in paths):
    parser.error("Output already contains a rollout. Choose a separate --output-dir.")

  cfg = load_env_cfg(TASK_ID, play=True)
  cfg.scene.num_envs = 1
  cfg.auto_reset = False
  box = configure_motion_scene(cfg, args.motion)
  cfg.scene.spec_fn = partial(add_recording_sensors, scene_hook=cfg.scene.spec_fn)
  agent_cfg = load_rl_cfg(TASK_ID)
  env = ManagerBasedRlEnv(cfg, device=args.device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  try:
    runner = load_runner_cls(TASK_ID)(wrapped, asdict(agent_cfg), device=args.device)
    runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
    command = env.command_manager.get_term("motion")
    recorder = Recorder(env, box)
    env_ids = torch.tensor([0], device=args.device)
    total_frames = command.motion.time_step_total
    for path in paths:
      wrapped.reset()
      # MJLab's reset advances the command once. Recompute the observation at frame zero.
      command.reset_to_frame(env_ids, 0)
      env.scene.write_data_to_sim()
      env.sim.forward()
      command.update_relative_body_poses()
      env.sim.sense()
      obs = wrapped.get_observations()
      frames = [recorder.sample(0)]
      done = False
      with torch.inference_mode():
        for frame in range(1, total_frames):
          obs, _, dones, _ = wrapped.step(policy(obs))
          frames.append(recorder.sample(frame))
          done = bool(dones.item())
          if done:
            break
      target = command.motion.body_pos_w[-1, 0].cpu().numpy()
      final_root_error = float(np.linalg.norm(frames[-1]["body_pos_w"][0] - target))
      completed = not done and len(frames) == total_frames and final_root_error <= 0.25
      termination = env.termination_manager
      stop_terms = [
        name for name in termination.active_terms if termination.get_term(name)[0].item()
      ] if done else []
      if not completed and not args.allow_partial:
        raise RuntimeError(
          f"Rollout failed at {len(frames)}/{total_frames} frames "
          f"(termination: {', '.join(stop_terms) or 'final root deviation'}, "
          f"distance to final root target {final_root_error:.3f} m)."
        )

      arrays = {key: np.stack([sample[key] for sample in frames]) for key in frames[0]}
      if not all(np.isfinite(value).all() for value in arrays.values()):
        raise RuntimeError("Non-finite state in expert rollout.")
      output.mkdir(parents=True, exist_ok=True)
      with TemporaryDirectory(dir=output) as scratch:
        staged = Path(scratch) / path.name
        np.savez(
          staged,
          fps=[1 / env.step_dt],
          body_names=recorder.robot.body_names,
          joint_names=recorder.robot.joint_names,
          completed=completed,
          termination_terms=np.asarray(stop_terms, dtype=str),
          final_root_error=final_root_error,
          reference_file=str(args.motion.resolve()),
          checkpoint_file=str(args.checkpoint.resolve()),
          box_size_m=box.size_m if box else (),
          box_center_m=box.center_m if box else (),
          box_yaw_deg=box.yaw_deg if box else 0.0,
          **arrays,
        )
        path.hardlink_to(staged)
      print(f"{path}: {len(frames)}/{total_frames} frames, completed={completed}")
  finally:
    wrapped.close()


if __name__ == "__main__":
  main()
