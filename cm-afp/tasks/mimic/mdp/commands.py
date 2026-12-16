"""Finite reference clips and PRCF's uniform / failure-weighted reset sampling."""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg


def adaptive_bin_probabilities(failures, kernel, uniform_ratio):
  """Mix normalized distributions so the uniform share is independent of batch size."""
  if not 0 <= uniform_ratio <= 1:
    raise ValueError("adaptive_uniform_ratio must be between 0 and 1")
  weights = F.conv1d(
    F.pad(failures.clamp_min(0)[None, None], (0, len(kernel) - 1), mode="replicate"),
    kernel[None, None],
  ).flatten()
  uniform = torch.full_like(weights, 1.0 / len(weights))
  total = weights.sum()
  difficulty = torch.where(total > 0, weights / total.clamp_min(torch.finfo(weights.dtype).tiny), uniform)
  return (1 - uniform_ratio) * difficulty + uniform_ratio * uniform


class FiniteMotionCommand(MotionCommand):
  @property
  def finished(self):
    # Derive this from the frame so reset_to_frame and the viewer scrubber agree.
    return self.time_steps >= self.motion.time_step_total - 1

  def _adaptive_sampling(self, env_ids):
    failed = self._env.termination_manager.terminated[env_ids]
    bins = self.time_steps[env_ids] * self.bin_count // self.motion.time_step_total
    self._current_bin_failed.scatter_add_(
      0, bins, failed.to(self.bin_failed_count.dtype) / self.num_envs
    )
    probabilities = adaptive_bin_probabilities(
      self.bin_failed_count, self.kernel, self.cfg.adaptive_uniform_ratio
    )
    sampled = torch.multinomial(probabilities, len(env_ids), replacement=True)
    fraction = torch.rand(len(env_ids), device=self.device)
    self.time_steps[env_ids] = (
      (sampled + fraction) / self.bin_count * (self.motion.time_step_total - 1)
    ).long()
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
    self.metrics["sampling_entropy"][:] = entropy / math.log(self.bin_count) if self.bin_count > 1 else 1.0
    maximum, index = probabilities.max(dim=0)
    self.metrics["sampling_top1_prob"][:] = maximum
    self.metrics["sampling_top1_bin"][:] = index.float() / self.bin_count

  def compute(self, dt, env_ids=None):
    # MJLab passes zero for reset worlds, including a per-world dt on auto-reset.
    self._advance = dt > 0
    # The parent reads relative targets for metrics before advancing the frame.
    self.update_relative_body_poses()
    super().compute(dt, env_ids)

  def _update_command(self, env_ids=None):
    last = self.motion.time_step_total - 1
    if env_ids is None:
      self.time_steps.add_(self._advance).clamp_(max=last)
    elif self._advance:
      self.time_steps[env_ids] = (self.time_steps[env_ids] + 1).clamp(max=last)
    if self._pending_forward:
      self._pending_forward = False
      self._env.sim.forward()
    self.update_relative_body_poses()
    if env_ids is None and self.cfg.sampling_mode == "adaptive":
      self.bin_failed_count.lerp_(self._current_bin_failed, self.cfg.adaptive_alpha)
      self._current_bin_failed.zero_()


@dataclass(kw_only=True)
class FiniteMotionCommandCfg(MotionCommandCfg):
  def build(self, env):
    return FiniteMotionCommand(self, env)
