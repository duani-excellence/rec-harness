# 原生桌面操作 Harness

在工程根目录安装已锁定的 Python 3.12 环境，使用同一个 MuJoCo 4.1 环境运行三个独立任务。默认策略使用公开视觉观测，在探测性抬升后比较方块和夹爪的位移，抓空时重新定位并抓取。

```sh
uv sync --frozen
uv run --frozen python -m recoverability.native cube_lifting --seed 42
uv run --frozen python -m recoverability.native cube_stack --seed 42
uv run --frozen python -m recoverability.native cube_restack --seed 42
uv run --frozen pytest -q tests
```

将 `OPENAI_API_KEY` 配置在本机项目的 `.env` 中，可以用 RGB 图、任务指令和公开机器人接口生成一次 Astra 策略。每个 episode 单独运行。模型参数见相邻的 `provider.yaml`。V4 Pro 的输入能力与本协议的 RGB 要求不兼容。

```sh
uv run --frozen python -m recoverability.native cube_lifting --policy astra --seed 42
```

## 物理、观测与评分

- `physics.py` 从 M1 加载固定版本的 Menagerie Panda 资产与关节伺服，添加桌面和两个可自由运动的 4 cm 方块。所有运动使用 MuJoCo 执行器和接触动力学。
- `perception.py` 使用三台固定针孔相机与 MuJoCo CPU 射线求交，取每个像素的可见表面颜色与深度。颜色分割、相机标定和已知方块边长共同给出公制中心估计。图像使用平面材质色，受遮挡影响；完全不可见时定位返回 `None`。首帧展示前方相机视角。
- `tasks.py` 提供任务注册表、确定性策略和独立评分。抬升要求红块离桌、双指接触并稳定；叠放要求绿块着桌、红块由绿块支撑、夹爪已释放且两块稳定。重新堆叠还检查初态为绿上红下。阈值在 `settings.yaml` 中。
- `program.py` 与 `astra.py` 将生成程序限制在公开动作、观测和有界计算内。生成程序可以自行读取反馈并修正动作。确定性策略另外提供本地重抓逻辑。
- `episode.py` 持有独立评分所需的仿真真值，包括刚体状态、接触、关节与控制量。模型和策略从 `robot` 获取观测与动作回执。

默认记录在 `runs/native/<episode_id>/`，包括输入与终态 PNG、参数、JSONL 动作与状态、评分和耗时。付费生成另外保留模型回执、程序与哈希。SQLite 索引在 `runs/native/episodes.sqlite3`。策略执行结束且评分失败的 episode 保留原始结果，基础设施和程序错误另有状态。退出码 0 表示任务成功，1 表示任务未达到物理标准，2 表示程序或基础设施出错。可用 `--out`、`--seed` 和 `--config` 指定实验目录、种子和 YAML 配置。
