"""Reference-centred PD targets, using the local E1 action scales."""

from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg


class ReferenceJointPositionAction(JointPositionAction):
  def process_actions(self, actions: torch.Tensor) -> None:
    motion = self._env.command_manager.get_term(self.cfg.command_name)
    # The policy and action_rate_l2 use raw residuals. Only the PD target
    # includes the reference pose, gathered in action target order.
    reference = motion.joint_pos[:, self.target_ids]
    self._raw_actions.copy_(actions)
    self._processed_actions.copy_(reference + actions * self._scale)
    if self.cfg.clip is not None:
      self._processed_actions.clamp_(min=self._clip[..., 0], max=self._clip[..., 1])


@dataclass(kw_only=True)
class ReferenceJointPositionActionCfg(JointPositionActionCfg):
  command_name: str = "motion"
  use_default_offset: bool = False

  def build(self, env):
    return ReferenceJointPositionAction(self, env)
