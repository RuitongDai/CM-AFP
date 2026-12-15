"""E1 25-DOF whole-body tracking for the first stage of AFP."""

from asset.robot.E1 import E1_25DOF_ACTION_SCALE, get_e1_25dof_robot_cfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

END_EFFECTORS = (
  "left_ankle_roll_link",
  "right_ankle_roll_link",
  "left_wrist_pitch_link",
  "right_wrist_pitch_link",
)


def e1_mimic_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_env_cfg()
  cfg.scene.entities = {"robot": get_e1_25dof_robot_cfg()}
  robot = ContactMatch(mode="subtree", pattern="pelvis", entity="robot")
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=robot,
      secondary=robot,
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )
  cfg.sim.nconmax = 128
  cfg.sim.njmax = 512

  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = E1_25DOF_ACTION_SCALE

  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  motion.anchor_body_name = "torso_link"
  # MotionCommand uses the first tracked body to initialize the floating root.
  motion.body_names = (
    "pelvis",
    "torso_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "left_knee_link",
    "right_knee_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_elbow_link",
    "right_elbow_link",
    *END_EFFECTORS,
  )
  motion.pose_range = {}
  motion.velocity_range = {}
  motion.joint_position_range = (0.0, 0.0)
  cfg.events.clear()
  cfg.terminations["ee_body_pos"].params["body_names"] = END_EFFECTORS
  cfg.viewer.body_name = "torso_link"

  if play:
    motion.sampling_mode = "start"
    cfg.observations["actor"].enable_corruption = False
    cfg.episode_length_s = 1e9

  return cfg
