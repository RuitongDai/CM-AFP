"""World-frame tracking reward, metrics and episode boundary."""

import torch


def body_world_position_tracking(env, body_names: tuple[str, ...], std: float, command_name="motion"):
  """Average individual world-space tracking scores without anchor alignment."""
  motion = env.command_manager.get_term(command_name)
  indices = [motion.cfg.body_names.index(name) for name in body_names]
  delta = motion.body_pos_w[:, indices] - motion.robot_body_pos_w[:, indices]
  return torch.exp(-delta.square().sum(-1) / std**2).mean(-1)


def root_position_error(env):
  motion = env.command_manager.get_term("motion")
  return torch.linalg.vector_norm(motion.anchor_pos_w - motion.robot_anchor_pos_w, dim=-1)


def body_position_error(env):
  motion = env.command_manager.get_term("motion")
  return torch.linalg.vector_norm(motion.body_pos_w - motion.robot_body_pos_w, dim=-1).mean(-1)


def motion_finished(env):
  return env.command_manager.get_term("motion").finished
