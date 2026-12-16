"""Keep the project's motion-aware ONNX export and distinguish residual policies."""

from pathlib import Path

import torch
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

ACTION_MODE = "e1_reference_residual_v1"


class ReferenceTrackingRunner(MotionTrackingOnPolicyRunner):
  def save(self, path: str, infos=None):
    super().save(path, {**(infos or {}), "action_mode": ACTION_MODE})

  def load(self, path, load_cfg=None, strict=True, map_location=None):
    # Both networks have the same input/output dimensions. Check before loading
    # any weights, including when the viewer swaps checkpoints.
    checkpoint = torch.load(path, map_location="meta", weights_only=True)
    if (checkpoint.get("infos") or {}).get("action_mode") != ACTION_MODE:
      raise ValueError(
        f"{path} is not a CM-AFP E1 reference-residual checkpoint. "
        "Use a new model from e1_mimic_reference. Old e1_mimic targets use a different offset."
      )
    return super().load(path, load_cfg, strict, map_location)

  def export_policy_to_onnx(self, path, filename="policy.onnx", verbose=False):
    super().export_policy_to_onnx(path, filename, verbose)
    attach_metadata_to_onnx(str(Path(path) / filename), {
      "action_mode": ACTION_MODE,
      "joint_target": "joint_pos + action_scale * actions",
      "control_dt": self.env.unwrapped.step_dt,
    })
