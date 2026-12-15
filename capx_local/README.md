# Mac 本地 CaP-X 后端

在正式项目根目录执行以下命令。后端使用独立的 CPython 3.12 ARM64 环境，通过本地归档内的
Robosuite fork 加载 Panda 和三个 Cube 场景。相机需要在有 WindowServer 访问权的 Mac 登录会话中运行。

## 安装和核验

正式目录已安装。下列步骤可在新的干净检出中重建；源码提取程序要求目标目录尚未存在。
提取范围为 CaP-X 一方代码、任务配置以及 Robosuite fork 的代码和资产。

```bash
uv venv --python 3.12.13 .venv-capx-local
uv pip sync --python .venv-capx-local/bin/python capx_local/requirements-macos-arm64.txt
.venv-capx-local/bin/python capx_local/prepare_sources.py "$HOME/Downloads/cap-x-20261106.tar.gz" capx_local/vendor-nov06
PYTHONPATH=src .venv-capx-local/bin/python -m pytest -q capx_local/tests
.venv-capx-local/bin/python capx_local/run.py qualify
```

`qualify` 顺序运行三个独立物理验收。每次读取原相机，给 Panda 一个小幅关节命令，
闭合再打开夹爪，记录每个动作边界的真实物理状态，并调用该场景的原评分方法。

## 模型和实验

本机凭据文件为项目根目录的 `.env`，键名为 `OPENAI_API_KEY` 和 `DEEPSEEK_API_KEY`。
`capx_local/providers.local.json` 管理模型 ID、官方服务 URL、图像细节、推理选项、请求超时、
Token 上限、费率和每次请求的费用上限。新检出可用 `providers.example.json` 和
`.env.example` 初始化这两个本地文件。仓库中只保留模板。

```bash
.venv-capx-local/bin/python capx_local/run.py preflight
.venv-capx-local/bin/python capx_local/run.py pilot --seed 42
```

`preflight` 核对凭据、模型配置和账户可见的模型列表。
`pilot` 先运行 GPT 和 DeepSeek 的 Lifting，再运行 Stack 和 Restack。每个模型每个任务
最多生成一次，重试为零，墙钟预算 1800 秒，每个 Episode 最多 USD 2；示例费率配置另设
更低的单次请求上限。OpenAI 使用 Responses，DeepSeek 使用 Chat Completions。
本实验要求原始 RGB 图像和公开机器人观测。GPT-6.3 Astra 支持该输入。DeepSeek V4 Pro 的官方输入模态只有文本，在预检中记录为图像不兼容。费用估算使用配置的标准费率。
[OpenAI 图像输入](https://developers.openai.com/api/docs/guides/images-vision) ·
[DeepSeek 模型能力和费率](https://api-docs.deepseek.com/quick_start/pricing/)

程序原文及 SHA-256 均落盘。运行器解释有限 Python 语法，包括数值计算、索引、分支、
有界循环和五个公开机器人方法。模型可在程序内依据机器人观测选择后续动作。
每个 Episode 可以不限次数调用 Robot API，所有调用逐条记录。连续纯计算受解释器指令预算限制，
一次机器人调用返回后重新计算该预算。仿真步数与墙钟预算仍按任务和实验配置执行。
高层视觉和笛卡尔规划服务的复用状态见验收报告。

## 数据

`outputs/capx_local/qualify-*/` 和 `pilot-*/` 分别归档物理验收和模型实验。
同一批次按任务、模型建立子目录，保存初态指纹、初末 RGB、调用参数、动作回执、
每次动作前后的关节与物体状态，以及原生任务的 reward 和完成标志。成功模型响应额外保留
`prompt.txt`、`policy.py`、`response.json` 和解析后的用量。批次索引为
`episodes.jsonl` 和 `results.sqlite3`。预检未通过时，原因保存在 `preflight.json`。

## 本机 CPU 扩展

已经安装的独立 `capx_local/pyroki/.venv` 提供归档中的 PyRoKi、Panda URDF 和 JAX CPU 服务。
在正式项目根目录的一个终端启动服务，另一个终端使用 `--pyroki` 运行真机仿真资格验证或实验。

```bash
sh capx_local/pyroki/run-cpu-ik.sh serve
```

```bash
.venv-capx-local/bin/python capx_local/run.py qualify --pyroki --seed 42
.venv-capx-local/bin/python capx_local/run.py pilot --pyroki --seed 42
```

策略可读取 Panda 基座到手部的位姿，调用 `robot.solve_ik(pose, prev_cfg=None)`
获得原服务的八个配置值，前七项使用 `move_to_joints` 交给原控制器。每个 Episode 在付费生成前用
当前手部位姿实际检查该接口。默认的关节模式不需要启动服务。单独重建和规划诊断见
`capx_local/pyroki/README.md`。完整的候选抓取服务和语义识别仍有依赖限制，详情见验收报告。

## 指定模型的 RGB 冒烟

当前实验配置使用 OpenAI `gpt-6.3-astra` 和 DeepSeek `deepseek-v4-pro`。
同一模型在 `summary.json`、归档的请求配置及原始响应中均有记录。
保留原始 RGB 时，成对预检会报告 V4 Pro 图像不兼容。
在已启动本地 PyRoKi 的登录会话，可以单独运行 Astra Lifting。

```bash
.venv-capx-local/bin/python capx_local/run.py preflight --provider openai --task cube_lifting
.venv-capx-local/bin/python capx_local/run.py pilot --provider openai --task cube_lifting --pyroki --seed 42
```

[OpenAI 模型说明](https://developers.openai.com/api/docs/models/gpt-6.3-astra) · [DeepSeek 模型和输入能力](https://api-docs.deepseek.com/quick_start/pricing/)
