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

## E1 Mimic 与专家轨迹

任务 ID 为 `CM-AFP-Mimic-E1-25DOF`。使用 RSL-RL PPO 和 PRCF Reference 的残差控制。物理仿真每步 5 ms，每四步更新一次策略，与 50 Hz 参考同步。每个物理步的约束求解迭代上限为 20。

策略输出 25 维残差，位置目标为 `q_target = q_ref[t] + action_scale * actions`。保留本项目的 E1 执行器、动作缩放、碰撞和 0.9 软限位系数。初始化时 MJLab 会按软限位裁剪关节位置。Actor 观测维度为 140，Critic 为 266。训练关闭观测噪声和域随机化，策略初始标准差为 0.5。

训练从整段均匀分布和按失败率加权的分布各取 50% 的采样概率。增加双脚世界坐标跟踪奖励（权重 1.0，标准差 0.15 m），躯干三维位置误差超过 0.35 m 时终止。回放从第 0 帧开始，动作结束按超时重置。TensorBoard 的 `global_root_error` 和 `global_body_error` 分别记录躯干锚点和 14 个跟踪刚体的全局位置误差。

无箱体的平地动作（如 `017.npz`）额外启用 `shoulders_world_position`，权重 0.5，误差尺度 0.15 m。左右肩分别计算世界坐标跟踪得分后取平均。带箱动作保留原有的攀爬奖励配置。

旧版 `e1_mimic` 的 checkpoint 使用默认站姿作为动作偏置，切换后请从头训练。新 checkpoint 和 ONNX 均标有 `action_mode=e1_reference_residual_v1`。ONNX 的 `actions` 输出需要结合相同参考帧的 `joint_pos` 和本项目的 `action_scale` 计算关节目标。下一步观测中的上次动作仍使用原始残差。

| 参考动作 | 场景 |
|---|---|
| `017.npz` | 平地 |
| `I11.npz` / `I12.npz` | 约 0.63 m 箱体的上箱、下箱动作 |
| `I15.npz` / `I16.npz` | 约 0.90 m 箱体的上箱、下箱动作 |
| `reference/I11_I12.npz` | 对齐后合成的低箱完整动作 |

原始 NPZ 的箱体描述位于 `cm-afp/asset/motion/scenes/`，拼接轨迹的描述与 NPZ 同名同目录。四组描述记录完整长宽高、世界系中心、绕 Z 轴的偏航角及来源。箱体根据手脚轨迹估计，宽度暂取 1.0 m。

### 交互标定箱体

在项目根目录运行以下命令，打开终端显示的本地网址（默认 `http://127.0.0.1:8080`）。示例从 I11 第 210 帧开始，帧号从 0 起算。可用 `--port 8081` 更换端口，按 Ctrl+C 退出服务。

```bash
.venv/bin/python scripts/edit_scene.py cm-afp/asset/motion/npz/I11.npz --frame 210
```

1. 空格播放或暂停，左右键逐帧移动，按住 Shift 每次移动 10 帧。也可以直接拖动时间轴。展开「速度与循环区间」调整倍速和起止帧。
2. 切到侧视，找到机器人站在箱顶的帧。打开「碰撞体」，必要时关闭「机器人外观」。先勾选「箱底贴地」调高度，再看手部支撑阶段。开启「在场景中拖动 X / Y」后可拖动坐标轴，也可在滑条右侧输入精确数值。
3. 中心 X、Y 和箱底 Z 的单位是米。长宽高为完整尺寸，偏航角单位是度。「改长度时固定前沿」会保持箱体局部 −X 面的位置。保存时自动将箱底高度转换为中心高度。
4. 「最小距离帧」会在所选区间查找对应部位的最小有符号距离。正数表示间隙，负数表示穿透。绿色标记为 ±5 mm 内，红色表示穿透超过 5 mm。每只脚取 7 个碰撞体中的最小值。读数仅描述参考姿态的几何关系，无法判断支撑力。
5. 「保存场景 JSON」写入面板显示的文件，已有的 JSON 会备份为同目录的 `.json.bak`，仅保留上一版。「恢复上次保存」撤销尚未保存的修改。没有场景文件时会显示预设箱体，只有保存后训练才会加载该箱体。

建议先标定 I11 与 I12，再处理 I15 与 I16。每对动作应使用相同的长宽高，各自调整位置和偏航角。改动原始场景后，需重新运行下方的拼接命令才能更新拼接轨迹。直接编辑拼接轨迹的 JSON 不会回写原片段。

### 预览与拼接

先预览带箱的参考动作，可以加 `--speed 0.5` 慢放：

```bash
.venv/bin/python scripts/play_dataset.py cm-afp/asset/motion/reference/I11_I12.npz
```

如修改了箱体描述，可以重新对齐两段动作，插入 15 帧站姿过渡并重算 E1 刚体运动学：

```bash
.venv/bin/python scripts/prepare_reference.py \
  cm-afp/asset/motion/npz/I11.npz cm-afp/asset/motion/npz/I12.npz \
  cm-afp/asset/motion/reference/I11_I12.npz
```

### 训练与采集

训练时自动加载参考对应的箱体。可以先将参考路径换成 `cm-afp/asset/motion/npz/017.npz` 验证平地，或者使用 `I11.npz` 单独训练上箱。

```bash
.venv/bin/python scripts/train.py CM-AFP-Mimic-E1-25DOF \
  --env.commands.motion.motion-file cm-afp/asset/motion/reference/I11_I12.npz \
  --env.scene.num-envs 1024
```

默认日志位于 `logs/rsl_rl/e1_mimic_reference/`。在 CPU 上检查入口时，可使用 `--gpu-ids None --env.scene.num-envs 2 --agent.num-steps-per-env 4 --agent.max-iterations 1`。用训练时相同的参考回放 checkpoint：

```bash
.venv/bin/python scripts/play.py CM-AFP-Mimic-E1-25DOF \
  --motion-file cm-afp/asset/motion/reference/I11_I12.npz \
  --checkpoint-file path/to/model.pt
```

跟踪策略能完整通过箱体后，用对应 checkpoint 从第一帧采集：

```bash
.venv/bin/python scripts/collect_expert.py \
  cm-afp/asset/motion/reference/I11_I12.npz path/to/model.pt --rollouts 4
```

输出位于 `cm-afp/asset/motion/expert/I11_I12/`，每次 rollout 单独保存。采样包含实际关节状态、所有 E1 刚体的世界系位姿和速度、地面和箱体分别施加的接触合力、刚体原点的线比力与角加速度、骨盆投影重力及障碍物条件。通过 `--allow-partial --output-dir /tmp/e1-diagnostics` 可以保留失败回放用于调试，文件中会标记 `completed=False`。采集后检查手的箱顶支撑力和脚的承重时序，再选取可用轨迹。
