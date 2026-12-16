"""Fixed boxes for E1 reference motions, expressed in NPZ world coordinates."""

from dataclasses import asdict, dataclass
import json
from math import cos, isfinite, radians, sin
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / "asset"
MOTIONS = ASSETS / "motion"
BOX_GEOM = "mimic_box"
BOX_RGBA = (0.72, 0.44, 0.21, 1.0)


@dataclass(frozen=True)
class BoxScene:
  size_m: tuple[float, float, float]
  center_m: tuple[float, float, float]
  yaw_deg: float
  source: str

  def __post_init__(self):
    if len(self.size_m) != 3 or not all(isfinite(x) and x > 0 for x in self.size_m):
      raise ValueError("Box size_m must contain three positive full dimensions.")
    if len(self.center_m) != 3 or not all(isfinite(x) for x in self.center_m):
      raise ValueError("Box center_m must contain three finite coordinates.")
    if not isfinite(self.yaw_deg):
      raise ValueError("Box yaw_deg must be finite.")

  @property
  def half_size(self) -> tuple[float, ...]:
    return tuple(size / 2 for size in self.size_m)

  @property
  def quat(self) -> tuple[float, float, float, float]:
    half_yaw = radians(self.yaw_deg) / 2
    return cos(half_yaw), 0.0, 0.0, sin(half_yaw)

  def add_to(self, spec: mujoco.MjSpec) -> None:
    spec.worldbody.add_geom(
      name=BOX_GEOM,
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=self.half_size,
      pos=self.center_m,
      quat=self.quat,
      contype=1,
      conaffinity=1,
      condim=3,
      rgba=BOX_RGBA,
    )


def box_scene_path(motion: Path) -> Path:
  """Resolve the same JSON for editing, playback and training."""
  motion = motion.resolve()
  sidecar = motion.with_suffix(".json")
  if not sidecar.is_file() and motion.parent == MOTIONS / "npz":
    sidecar = MOTIONS / "scenes" / sidecar.name
  return sidecar


def save_box_scene(motion: Path, box: BoxScene) -> Path:
  """Keep clip metadata, back up the last JSON and atomically replace it."""
  path = box_scene_path(motion)
  path.parent.mkdir(parents=True, exist_ok=True)
  previous = path.read_bytes() if path.is_file() else None
  raw = json.loads(previous) if previous is not None else {}
  raw.update(asdict(box))
  content = json.dumps(raw, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
  if previous is not None:
    path.with_suffix(".json.bak").write_bytes(previous)
  tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
  tmp_path = Path(tmp.name)
  try:
    with tmp:
      tmp.write(content)
    tmp_path.replace(path)
  finally:
    tmp_path.unlink(missing_ok=True)
  return path


def load_box_scene(motion: Path) -> BoxScene | None:
  sidecar = box_scene_path(motion)
  if not sidecar.is_file():
    return None
  raw = json.loads(sidecar.read_text())
  return BoxScene(
    size_m=tuple(raw["size_m"]),
    center_m=tuple(raw["center_m"]),
    yaw_deg=raw["yaw_deg"],
    source=raw["source"],
  )


def configure_motion_scene(cfg, motion_file: str | Path) -> BoxScene | None:
  """Validate the input rate and place the box for all independent Warp worlds."""
  motion = Path(motion_file).resolve()
  with np.load(motion, allow_pickle=False) as data:
    fps = float(data["fps"].item())
    joints = data["joint_pos"]
    if joints.ndim != 2 or joints.shape[1] != 25 or len(joints) < 2:
      raise ValueError(f"{motion}: expected at least two frames of E1 25-DOF motion.")
  control_dt = cfg.sim.mujoco.timestep * cfg.decimation
  if not np.isclose(fps * control_dt, 1.0):
    raise ValueError(f"{motion}: {fps:g} Hz does not match the {1 / control_dt:g} Hz task.")
  cfg.commands["motion"].motion_file = str(motion)
  cfg.episode_length_s = (len(joints) + 2) * control_dt
  box = load_box_scene(motion)
  if box is not None:
    # Keep the original climbing reward set for all clips with a box.
    cfg.rewards.pop("shoulders_world_position", None)
    cfg.scene.spec_fn = box.add_to
    # Worlds simulate independently, so the single fixed geom can share one origin.
    cfg.scene.env_spacing = 0.0
    print(f"[INFO] Box for {motion.stem}: {box.size_m} m at {box.center_m}. {box.source}")
  return box
