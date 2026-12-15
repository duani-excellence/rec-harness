# Contact-GraspNet Mac CPU 验证

用 CaP-X 2026-11-06 本地归档里的 Contact-GraspNet 网络和原始权重，在 Mac ARM64 CPU 上对真实 MuJoCo RGBD 或点云执行前向推理。脚本从原 TAR 定点提取网络、PointNet++、权重、夹爪资产和随附许可证，源文件按字节保留。此目录仅包含脚本和小型实测输入。

## 环境

已实测 macOS 26.5.1 ARM64，CPython 3.12.13，PyTorch 2.11.0 CPU。模型进程借用现有 PyTorch 环境的 `site-packages`，其余依赖从 CaP-X 本机隔离环境解析。

| 包 | 实测版本 |
| --- | --- |
| torch | 2.11.0 |
| NumPy | 1.26.4 |
| SciPy | 1.15.3 |
| PyYAML | 6.0.3 |
| Pillow | 12.1.1 |
| opencv-python | 4.11.0.86 |
| trimesh | 4.12.2 |
| tqdm | 4.67.3 |
| networkx | 3.7 |

若已有匹配的 ARM64 Python 3.12 环境，可直接指定该环境的解释器。若解释器环境只缺 PyTorch，可用 `--torch-site` 指向另一个同架构、同 Python 次版本环境的 `lib/python3.12/site-packages`。脚本优先使用解释器自带包，以附加目录作为后备来源。

需要新环境时，可在独立工作目录按上表配置。以下是可选的环境创建命令。

```zsh
uv venv --python 3.12.13 .venv-grasp-cpu
uv pip install --python .venv-grasp-cpu/bin/python \
  'torch==2.11.0' 'numpy==1.26.4' 'scipy==1.15.3' 'PyYAML==6.0.3' \
  'Pillow==12.1.1' 'opencv-python==4.11.0.86' 'trimesh==4.12.2' \
  'tqdm==4.67.3' 'networkx==3.7'
```

## 离线运行

以下命令从正式项目根目录执行。示例使用已验证的两个本机隔离环境。也可把 `CGN_PYTHON` 改为安装了上表所列依赖的独立解释器，并从推理命令省略 `--torch-site`。

```zsh
CGN_PYTHON="$PWD/.venv-capx-local/bin/python"
CGN_TORCH_SITE="$HOME/Projects/visuo-tactile/.venv/lib/python3.12/site-packages"
CGN_ARCHIVE="$HOME/Downloads/cap-x-20261106.tar.gz"
CGN_WORK="$PWD/capx_local/grasp_cpu"

if [[ ! -d "$CGN_WORK/vendor" ]]; then
  "$CGN_PYTHON" -B capx_local/grasp_cpu/grasp_cpu.py prepare \
    --archive "$CGN_ARCHIVE" --vendor "$CGN_WORK/vendor"
fi

"$CGN_PYTHON" -B capx_local/grasp_cpu/grasp_cpu.py infer \
  --vendor "$CGN_WORK/vendor" --torch-site "$CGN_TORCH_SITE" \
  --output "$PWD/outputs/capx_local/grasp-cpu-$(date +%Y%m%d-%H%M%S)"
```

`prepare` 核验 TAR SHA-256 `db90bb02cf85b10f75d5a71d5153d202bf6528ee9a55233d04193339f508dbd1`，只读取 `cap-x-20261106/capx/third_party/contact_graspnet_pytorch/` 中的 16 个目标文件。归档的 `SUBMODULES.txt` 将该 fork 标记为 `uynitsuj/contact_graspnet_pytorch` 的 `da3dcfb2f53e43b186083ee4a9d1e232f73efc98`。命令可以离线完成。换一个空的 `--output` 目录即可重复推理。权重可以复用已准备好的 `--vendor` 目录，其 SHA-256 是 `39fc3439d5814043ba64e0715c127c2e8aca6ea376c22614e11af1bc89317762`。

原版 `CheckpointIO.load()` 在无 CUDA 机器上复现了 CUDA 张量反序列化错误。脚本以 `map_location="cpu"` 映射原始存储，启用 `weights_only=True`，并将 NumPy 标量和 dtype 元数据限定在白名单中。以 `strict=True` 加载并逐项复核键、形状、dtype、CPU 设备、有限性和数值相等。模型、PointNet++ 和权重文件本身保持原样。

## 输入与结果

附带的 `cube_rgbd.npz` 来自原版 CaP-X Cube Stack，seed 0，Robosuite 1.5.1 / MuJoCo 3.5.0。使用 WindowServer 从 `robot0_robotview` 读取 512×512 RGBD，把真实 MuJoCo 的 Cube A 几何分割用作接触点距离核对。样本包含 228,255 个有效场景点和 1,328 个方块表面点。文件 SHA-256 为 `65ee7aa28c7261e65ed251f0307610298517b4d147b1f1cadf713a99a3faa277`。

通过 `--input` 可替换为带 `depth`、`camera_k` 和可选 `target` 布尔掩码的 RGBD NPZ，或带 `xyz` 和可选 `target_xyz` 的点云 NPZ。深度和点的位置以米表示。点云采用 OpenCV 相机坐标，X 向右、Y 向下、Z 向前。RGB 可以随输入保存，网络使用深度点云做推理。

`raw_inference.json` 记载环境、耗时、权重核验和原始分数。 `cube_grasp_raw.npz` 保留同一相机坐标系的 `poses`（N×4×4）、`scores`（N）和 `contacts`（N×3）。若输入带目标点，另存每个预测接触点到目标表面的最近距离。

原实测中全部 295 个状态条目（2,207,770 个元素）与映射后的权重数值一致。网络从 20,000 个输入点得到 2,048 个原始候选，CPU 前向 0.687 秒。全场景最高分 0.29347，14 个原始预测接触点距方块表面至多 0.1 mm，该子集最高分 0.16710。距离仅用于核对输入和输出，全部原始候选均会保存。按上述脚本重新提取并运行得到相同姿态、分数和接触点。

本附件验证到原始模型前向。原服务的 `GraspEstimator` 层会导入 `pyrender`，当前隔离环境缺少该依赖。服务的局部裁剪、候选阈值与后处理、运动规划以及执行抓取均需单独验证。
