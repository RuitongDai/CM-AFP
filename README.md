# CM-AFP

## 虚拟环境配置

本项目使用 Python 3.13 和 `uv` 管理依赖。MJLab 1.6.0 来自 PyPI，安装在项目自己的 `.venv` 中。安装 MJLab 时会自动安装 RSL-RL 5.4.2，Python 导入名为 `rsl_rl`。

在项目根目录按 `uv.lock` 创建或同步环境，然后激活：

```bash
uv sync --locked --python 3.13
source .venv/bin/activate
```

在 PyCharm 中可选择项目下的 `.venv/bin/python` 作为解释器。

运行以下命令，确认 MJLab 的加载位置，并验证训练接口可以导入：

```bash
python - <<'PY'
from importlib.metadata import version

import mjlab
from mjlab.rl import MjlabOnPolicyRunner
from rsl_rl.algorithms import PPO

print(f"MJLab {version('mjlab')} — {mjlab.__file__}")
print(f"RSL-RL {version('rsl-rl-lib')} — {PPO.__name__}, {MjlabOnPolicyRunner.__name__}")
PY
```

MJLab 的加载路径应位于 `.venv/lib/python3.13/site-packages/mjlab/`。环境固定了间接依赖 `mjviser==0.0.14`，以兼容 MJLab 使用的 MuJoCo 3.11.0。
