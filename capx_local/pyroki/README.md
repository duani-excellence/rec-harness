# 可选的 CaP-X 本机 PyRoKi 服务

此目录供 `capx_local/pyroki/` 使用。原版服务在 macOS ARM64 的独立 Python 3.12.13 环境中运行，监听 `127.0.0.1:8116`。先用现有的 `capx_local/prepare_sources.py` 准备 Nov 6 CaP-X 归档。安装会从官方 PyPI 和 GitHub 取回锁定的依赖与模型。

```sh
sh capx_local/pyroki/run-cpu-ik.sh prepare
```

依赖锁保留了 CaP-X 归档里的 PyRoKi、JAXLS、JAX 和 Panda URDF 版本。安装脚本校验 Git 提交并按所需子目录稀疏检出。OpenCV 使用与主体原生环境一致的 `4.11.0.86`，以保留 `NumPy 1.26.4`。 [PyRoKi 源码](https://github.com/chungmin99/pyroki/tree/95afccc22658c461ab1042a048ae4e9c24bc2a47) · [JAXLS 源码](https://github.com/brentyi/jaxls/tree/6fe7cf9d56223736b2c0272d080ec7346203c648) · [Panda 模型](https://github.com/Gepetto/example-robot-data/tree/d0d9098d752014aec3725b07766962acf06c5418/robots/panda_description)

在同一工程根目录分别运行一次 CPU 求解和服务。CPU 求解生成后续诊断使用的起点和目标位姿。

```sh
sh capx_local/pyroki/run-cpu-ik.sh solve
sh capx_local/pyroki/run-cpu-ik.sh serve
```

服务启动后，在另一个终端发出一次实际 `/ik` 请求，把返回的前七个关节角交给归档里的 Robosuite 控制器，再检查末端相对 Panda 基座的真实位姿。此诊断使用现有 `.venv-capx-local` 和本机 WindowServer。

```sh
CAPX_ARCHIVE_SOURCE="$PWD/capx_local/vendor-nov06" \
PYTHONPATH="$PWD/src" \
./.venv-capx-local/bin/python capx_local/pyroki/validate_dispatch.py
sh capx_local/pyroki/run-cpu-ik.sh plan
```

`plan` 验证原版 `/plan` 的短距离四点笛卡尔插值和逐点 IK。该端点的当前实现未使用请求中的障碍物列表。诊断文件 `cpu-solve.json`、`physical-dispatch.json` 和 `plan.json` 写入本目录。验证完毕后可在服务终端按 `Ctrl-C` 关闭服务。

接入策略时，可把归档的 `init_pyroki` 客户端作为可选本机能力，并用现有 `move_to_joints` 派发。`/ik` 采用 Panda 基座坐标系下的 `panda_hand` 位姿以及 WXYZ 四元数。接入前需校对策略坐标系、工具中心点和四元数顺序，并依据真实末端状态判断动作结果。

## 本机实测

- `/ik` 和 `/plan` 均返回 HTTP 200。JAX 0.4.29 使用 CPU，JAXLIB 动态库为 Mach-O ARM64。
- `/ik` 返回的关节解在 MuJoCo 中经过 21 个控制步到达目标附近，耗费 1.05 秒仿真时间。真实 `panda_hand` 位置误差为 1.919 mm，姿态误差为 2.925 mrad。该次动作是运动诊断，Lift 官方成功标志为 `false`。
- `/plan` 为 78.308 mm 的笛卡尔路径生成四个关节路点。依据 Panda URDF 的正运动学复算，最大路点位置残差约 0.000101 mm。
- [本机实测数据](evidence.json) 保留了目标、关节解、物理测量、规划路点和原始评分字段。
