from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfgs import e1_mimic_env_cfg
from .rl_cfg import e1_mimic_ppo_runner_cfg

TASK_ID = "CM-AFP-Mimic-E1-25DOF"

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=e1_mimic_env_cfg(),
  play_env_cfg=e1_mimic_env_cfg(play=True),
  rl_cfg=e1_mimic_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
