"""Align two E1 motion clips by their box poses and rebuild a 50 Hz reference."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from csv_to_npz import main as convert_csv
from tasks.mimic.scene import load_box_scene


def read_clip(path: Path) -> tuple[np.ndarray, Rotation, np.ndarray]:
  with np.load(path, allow_pickle=False) as data:
    if data["fps"].item() != 50 or data["joint_pos"].shape[1] != 25:
      raise ValueError(f"{path}: expected an E1 25-DOF clip at 50 Hz.")
    return (
      data["body_pos_w"][:, 0],
      Rotation.from_quat(data["body_quat_w"][:, 0], scalar_first=True),
      data["joint_pos"],
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("up", type=Path)
  parser.add_argument("down", type=Path)
  parser.add_argument("output", type=Path, help="Destination for the joined NPZ")
  parser.add_argument("--blend-frames", type=int, default=15,
                      help="Number of transition frames between the two standing poses")
  parser.add_argument("--device", default="cpu")
  args = parser.parse_args()
  if args.output.suffix != ".npz" or args.output.resolve() in {
    args.up.resolve(), args.down.resolve()
  }:
    parser.error("Choose a separate .npz output path.")
  if args.blend_frames < 1:
    parser.error("--blend-frames must be positive.")
  up_box, down_box = (load_box_scene(path) for path in (args.up, args.down))
  if up_box is None or down_box is None:
    parser.error("Both clips need a box description.")
  if not np.allclose(up_box.size_m, down_box.size_m):
    parser.error("Both clips must describe the same box dimensions.")

  up_pos, up_rot, up_joints = read_clip(args.up)
  down_pos, down_rot, down_joints = read_clip(args.down)
  alignment = Rotation.from_euler("z", up_box.yaw_deg - down_box.yaw_deg, degrees=True)
  down_pos = alignment.apply(down_pos - down_box.center_m) + up_box.center_m
  down_rot = alignment * down_rot
  pos_gap = np.linalg.norm(up_pos[-1] - down_pos[0])
  joint_gap = np.max(np.abs(up_joints[-1] - down_joints[0]))
  rotation_gap = (up_rot[-1].inv() * down_rot[0]).magnitude()
  if pos_gap > 0.15 or joint_gap > 0.5 or rotation_gap > 0.35:
    parser.error(
      f"Seam poses differ too much ({pos_gap:.3f} m root, "
      f"{joint_gap:.3f} rad maximum joint, {rotation_gap:.3f} rad orientation). "
      "Check the box transforms and standing endpoints."
    )

  weight = np.linspace(0.0, 1.0, args.blend_frames + 2)[1:-1]
  weight = weight**3 * (10 + weight * (-15 + 6 * weight))
  blend_rot = Slerp([0, 1], Rotation.concatenate([up_rot[-1], down_rot[0]]))(weight)
  blend_pos = up_pos[-1] + weight[:, None] * (down_pos[0] - up_pos[-1])
  blend_joints = up_joints[-1] + weight[:, None] * (down_joints[0] - up_joints[-1])
  motion_csv = np.column_stack((
    np.concatenate((up_pos, blend_pos, down_pos)),
    Rotation.concatenate([up_rot, blend_rot, down_rot]).as_quat(),
    np.concatenate((up_joints, blend_joints, down_joints)),
  ))
  with TemporaryDirectory() as scratch:
    csv_path = Path(scratch) / "joined.csv"
    np.savetxt(csv_path, motion_csv, delimiter=",")
    convert_csv(str(csv_path), str(args.output), device=args.device)

  meta = asdict(up_box)
  meta["input_clips"] = [args.up.name, args.down.name]
  meta["blend_frames"] = args.blend_frames
  args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
  print(f"Standing seam: {pos_gap:.3f} m root gap, {joint_gap:.3f} rad max joint gap.")


if __name__ == "__main__":
  main()
