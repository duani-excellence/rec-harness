# 长程桌面操作 benchmark

在工程根目录使用锁定的 Python 3.12 环境。单个任务默认使用确定性策略，输出在 `runs/long_horizon/`。

```sh
uv sync --frozen
uv run --frozen python -m recoverability.native multi_object_sorting --seed 42
uv run --frozen python -m recoverability.native ordered_tower --seed 42
uv run --frozen python -m recoverability.native multi_object_rearrangement --seed 42
uv run --frozen python -m recoverability.native.long_horizon.benchmark --out runs/long_horizon_repeat_01
```

批量入口先写协议和三份任务 YAML，再运行 42 至 51 的全部种子，每个任务和种子运行一次。输出需要一个新的目录。任务所在模块分别为 `sorting.py`、`tower.py` 和 `rearrangement.py`。空间配置、物理阈值及预算保存在同名任务 YAML。可用 `--config 路径` 为一个单独 episode 传入完整任务配置。

## 观测和评分

`robot.observe()` 提供夹爪垫中点、开度、仿真时间与带匿名 ID 的物体列表。三台标定相机观测标准色方块。追踪器用颜色、可见表面的三维聚类以及跨帧空间匹配区分同色实例。现有轨迹在遮挡时返回 `visibility=UNKNOWN, position=None`。公开夹爪位移可以辅助关联，置信度是启发式值，朝向为 null。

基线通过原有 `move_to`、`open_gripper`、`close_gripper`、`wait` 完成物理操作。每次动作关联仿真时间和公开观测。独立评分器读取模拟器采样的持物接触、支撑边、释放状态、位置和速度。最终稳定窗口至少 0.35 秒，两个相邻样本至多间隔 0.075 秒。每个任务还会验证搬运顺序所需的物理证据。

输出中的 `episodes/` 存放每次实验的配置、状态指纹、第一份公开观测、独立最终状态、汇总和 SQLite 索引。`trajectories/` 下的 JSONL 记录动作、观测与操作阶段；压缩物理轨迹可用于离线重新评分。`frames/` 下的 PNG 是实际执行时从前方相机采集的关键帧。`verify.verify(root)` 可从已保存的 30 次轨迹重新核验。

## 模型接口

Astra 入口沿用现有图像生成器与受限解释器，在命令中加入 `--policy astra` 会通过本地配置的 OpenAI Key 请求生成一次程序。任务新提示提供公开目标、匿名轨迹接口和共同动作语义。当前 RGB 协议下，`--policy deepseek` 对 V4 Pro 记录输入不兼容，并保留零调用回执。若要比较两个指定模型，需要另立双方均使用相同公开文本观测的协议并分别测量。
