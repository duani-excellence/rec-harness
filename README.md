# Recoverability Harness

在 MuJoCo 中使用 Franka Panda 研究具身程序执行、物理反馈和反事实信用分配。确定性基线和离线数值复算都可以在没有 API Key 的情况下运行。

- [原生桌面任务](src/recoverability/native/README.md) 与 [长程任务](src/recoverability/native/long_horizon/README.md)
- [六层塔因果建模研究](docs/tower-study.md) · [教师生成的模型](outputs/frontier_causal_modeling/teacher/bundle/model.py) · [学习曲线](outputs/frontier_causal_modeling/evaluation/learning.png)
- [Franka Panda 资产及许可证](src/recoverability/resources/SOURCE.md) · [独立的旧版 CaP-X 适配器](capx_local/README.md)

## 快速验证

在仓库根目录用 Python 3.12 和 uv 安装锁定依赖，然后运行测试和六层塔基线。

```sh
uv sync --locked --no-editable
uv run --locked --no-editable pytest -q
uv run --locked --no-editable python -m recoverability.native ordered_tower --seed 42
```

要复算研究中的 16 组离线预测，在相同的锁定环境中运行以下命令。脚本将计算结果与冻结文件逐一核对。原实验使用 macOS ARM64，跨平台的浮点结果可能存在差异。

```sh
DEST=$(mktemp -d)
uv run --locked --no-editable python outputs/frontier_causal_modeling/offline_check.py --out "$DEST/forecasts"
```

仓库包含研究代码、冻结的训练输入、预测、配对标签、汇总和示例视频。原始 API 回执、本机配置、虚拟环境、完整逐帧轨迹和快照归档保留在实验机器上。物理重放、全量审计及部分研究测试依赖这些归档。原生仿真不依赖旧版 CaP-X 及其外部资产。

## V0.1 与 Reach Target

Recoverability Harness 用真实 MuJoCo 物理仿真执行具身 Policy。M1 提供 Franka Panda
仿真环境、Reach Target 确定性基线、独立 Oracle 评估以及可查询的 Episode 记录。

## 安装

已在 Apple Silicon ARM64 上验证。依赖由 `uv.lock` 固定，MuJoCo 使用官方
`mujoco-core[rendering]` 原生发行包，仓库自带固定提交的模型资产。

```bash
uv python install 3.12.13
uv sync --locked --no-editable
```

项目使用正常的 wheel 安装。开发时修改源码后可用
`uv sync --locked --no-editable --reinstall-package recoverability-harness` 刷新安装。
需要安装 uv 时可用 Homebrew 的 `brew install uv`。

## 运行

```bash
# Headless Reach Target
uv run --locked --no-editable recoverability

# macOS 的 Viewer 由 CLI 自动交给 MuJoCo 提供的 mjpython
uv run --locked --no-editable recoverability --viewer

# 测试和静态检查
uv run --locked --no-editable pytest
uv run --locked --no-editable ruff check .
uv run --locked --no-editable ruff format --check .
```

默认设置在 [reach.yaml](src/recoverability/resources/reach.yaml)。可以复制后修改 seed、
目标、容差、动作预算、Episode 预算或输出目录，再运行自己的实验。多次指定
`--config` 会顺序启动独立 Episode。相对输出路径从启动目录解析。
Viewer 中橙色球标记目标，青色 site 标记机械臂 TCP，结果停留时间由 YAML 配置。
启动器在当前进程中加入 uv 管理的 Python 动态库路径，供 macOS 加载 `mjpython`。

```bash
cp src/recoverability/resources/reach.yaml experiment.yaml
uv run --locked --no-editable recoverability --config experiment.yaml
```

退出码 `0` 表示全部 Episode 通过独立评估和运行约束，`1` 表示有 Episode
失败，`2` 表示配置、仿真启动或记录保存等 Harness 错误。

## Policy、控制和评估

- Policy 通过 `Robot.observe()`、`Robot.move_to(position, orientation=None)` 和
  `Robot.wait(seconds)` 取得 `ActionResult`。其 `observation` 是公开的
  `AgentObservation`。位置为世界坐标中的米，姿态为世界坐标中的 XYZW 四元数。
- reset 从上游 `home` keyframe 出发，仅给七个手臂关节添加可配置的、有 seed
  的初始扰动。控制器在独立的求解数据上用 MuJoCo TCP Jacobian 解阻尼最小二乘
  IK，再给真实仿真的原装位置执行器下发带关节限位、命令速度限制和静态重力补偿
  的位置命令。真实关节速度随物理动力学变化。
- 单动作和 Episode 预算使用完整的仿真步。动作时长是仿真秒，Episode 的
  `execution_time` 是 Policy 墙钟秒，`simulation_time` 是物理仿真秒。
- Reach 评估器从仿真 Oracle 快照计算 TCP 与目标的欧氏距离，阈值与控制器
  共用 `task.parameters.position_tolerance_m`。动作失败、动作超时和任务超时
  使用结构化错误码。M1 的成功判定取动作结束时的最终位置。
- `TaskRegistry` 将任务名和参数映射到任务对象。任务分别提供场景、Policy
  上下文和 Evaluator，可通过 `scene_setup` 为官方场景添加任务物体。
  M1 运行受信任的本地 Policy。双 Provider、程序校验与执行、Monitor、
  Recovery 在本版本提供类型契约。

## 日志

每个 Episode 在 `runs/episodes/<episode_id>.jsonl` 保存起始记录、Oracle 状态、
动作参数、每次动作前后的状态、结构化结果及最终评估。动作记录包括显式观察
和失败动作。SQLite 文件 `runs/episodes.sqlite3` 保存 Episode 索引、仿真与
墙钟耗时、失败原因和评估指标。

```bash
sqlite3 runs/episodes.sqlite3 \
  'SELECT episode_id, task_name, seed, success, failure_reason, metrics_json FROM episodes;'
```

MuJoCo Menagerie 的提交、目录校验标识及 Apache-2.0 许可证见
[模型来源](src/recoverability/resources/SOURCE.md)。
