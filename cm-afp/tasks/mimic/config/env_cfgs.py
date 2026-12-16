"""PRCF-style finite reference tracking with CM-AFP's E1 and box scenes."""

from dataclasses import fields

from asset.robot.E1 import E1_25DOF_ACTION_SCALE, get_e1_25dof_robot_cfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp.terminations import bad_anchor_pos
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

from ..mdp.actions import ReferenceJointPositionActionCfg
from ..mdp.commands import FiniteMotionCommandCfg
from ..mdp.tracking import (
  body_position_error,
  body_world_position_tracking,
  motion_finished,
  root_position_error,
)

END_EFFECTORS = (
  "left_ankle_roll_link",
  "right_ankle_roll_link",
  "left_wrist_pitch_link",
  "right_wrist_pitch_link",
)


def e1_mimic_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_env_cfg()
  # Keep this project's actuator settings, collision geoms and soft limits intact.
  cfg.scene.entities = {"robot": get_e1_25dof_robot_cfg()}
  cfg.scene.num_envs = 1 if play else 1024
  robot = ContactMatch(mode="subtree", pattern="pelvis", entity="robot")
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=robot,
      secondary=robot,
      fields=("found", "dist"),
      reduce="mindist",
    ),
  )
  cfg.sim.mujoco.iterations = 20
  cfg.sim.nconmax = 256
  cfg.sim.njmax = 1024
  cfg.episode_length_s = 60.0  # configure_motion_scene sets the actual clip duration.
  cfg.actions["joint_pos"] = ReferenceJointPositionActionCfg(
    entity_name="robot", actuator_names=(".*",), scale=dict(E1_25DOF_ACTION_SCALE)
  )
  base = cfg.commands["motion"]
  motion = FiniteMotionCommandCfg(**{f.name: getattr(base, f.name) for f in fields(base)})
  cfg.commands["motion"] = motion
  motion.anchor_body_name = "torso_link"
  # Keep pelvis first for root initialization. Critic features follow PRCF order.
  motion.body_names = (
    "pelvis",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_pitch_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_pitch_link",
  )
  motion.pose_range = {}
  motion.velocity_range = {}
  motion.joint_position_range = (0.0, 0.0)
  motion.debug_vis = play
  motion.sampling_mode = "start" if play else "adaptive"
  motion.adaptive_uniform_ratio = 0.5
  cfg.observations["actor"].enable_corruption = False
  cfg.events.clear()

  cfg.rewards["feet_world_position"] = RewardTermCfg(
    func=body_world_position_tracking,
    weight=1.0,
    params={"body_names": ("left_ankle_roll_link", "right_ankle_roll_link"), "std": 0.15},
  )
  # The torso is already the global anchor. Track both shoulders for flat walking.
  cfg.rewards["shoulders_world_position"] = RewardTermCfg(
    func=body_world_position_tracking,
    weight=0.5,
    params={"body_names": ("left_shoulder_roll_link", "right_shoulder_roll_link"), "std": 0.15},
  )
  cfg.terminations["anchor_pos"].func = bad_anchor_pos
  cfg.terminations["anchor_pos"].params["threshold"] = 0.35
  cfg.terminations["ee_body_pos"].params["body_names"] = END_EFFECTORS
  cfg.terminations["motion_finished"] = TerminationTermCfg(func=motion_finished, time_out=True)
  cfg.metrics = {
    "global_root_error": MetricsTermCfg(func=root_position_error),
    "global_body_error": MetricsTermCfg(func=body_position_error),
  }
  cfg.viewer.body_name = "torso_link"
  return cfg
