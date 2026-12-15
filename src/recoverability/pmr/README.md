# 单次生成的 Policy、Monitor 与 Recovery

PMR 是 Native Harness 的可选执行入口。独立进程中的可信 Python 调度器解释三个受限程序，各程序仅接收按值复制的 JSON。每次调用重新建立局部变量，角色只通过自己返回的 mem 保留状态。观测来自原三相机 RGB-D 与本体感知。Oracle 数据只在归档、扰动测试装置和独立评分器内使用。

## 运行

从正式项目根目录使用既有锁定环境。生成命令读取本机的 OpenAI 凭据，向官方 Responses 发送已归档的同任务、同 seed 的初始相机 PNG 及公开目标。每个生成目录只使用一次。请求与响应直接存入该目录，完整字符串按角色写入 policy.py、monitor.py、recovery.py。正式研究的冻结版本可直接运行，不需要 API Key。

```sh
study=runs/pmr_exploration_v1/study
.venv/bin/python -m recoverability.pmr.cli run multi_object_sorting --seed 42 \
    --bundle "$study/generations/sorting_v1" --mode active --perturb \
    --out runs/pmr_local_replay
.venv/bin/python -m recoverability.pmr.cli generate ordered_tower --seed 42 \
    --bundle runs/pmr_new_tower_generation
```

`policy_only` 运行同一份 Policy 的全部反馈逻辑。`shadow` 把相同事件交给 Monitor 并记录判断。`active` 执行告警与授权；选用 `--allow-one-escalation` 时，Recovery 显式请求可触发至多一次新三程序生成。每次调用独立限额 2 USD，默认测量组的线上追加额度为零。模型的后续输入仅含当前公开 RGB、动作历史、告警和公开观测。重新生成会丢弃所有生成角色的旧内存并创建新授权代次。该命令使用原任务的物理、预算及评分。施力挑战只在分拣和有序塔 seed 42 做了可恢复性校准。

## 执行契约

`contract.py` 是实际送入模型的三方契约。每次从 `ctx` 读入，在 `out` 写出结果。Policy、Recovery 每次提议一个动作或终止请求；只有调度器可以执行动作。Monitor 接收动作前、模拟期间的定时采样、动作后及终止/续接事件，返回 pass、unknown 或 alarm。运行中的原语结束后才能切换所有者，期间采样发现的告警会锁存。影子/激活/普通三种条件均以相同频率采集传感器。

`goal` 是公开的任务要求，`intent`、`evidence`、`mem` 是各角色的声明。调度器记录实际原语、参数、回执、时间和当前授权；是否完成物理目标由独立 Oracle 重算。

进入 Recovery 后，旧 Policy 的执行栈和记忆失效。恢复程序的 resume 提议需要更新时刻的公开观测、不同时间的比较帧和 Monitor 放行。随后 Policy 从空记忆与当前观测重新判断任务进度。这个交接能消除旧变量，能否正确识别已完成目标取决于生成逻辑；不可见与不可逆的历史事件需要另行处理。所有物理运动、控制器误差和监控采样都具有有限时间分辨率。

`language.py` 扩展原受限 AST 解释器，仅处理 JSON 及有界计算。动态列表拼接与局部单层下标赋值有长度和内存限制。角色、预算、输出协议异常分别保留在 runtime.status 和 detail；同一条记录另含 Oracle 的物理成绩。请同时查看两者。测试可执行 `.venv/bin/python -m pytest tests/pmr`。
