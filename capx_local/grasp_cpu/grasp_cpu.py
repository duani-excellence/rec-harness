"""Run the archived Contact-GraspNet network on a Mac CPU."""

import json
import shutil
import sys
import tarfile
from argparse import ArgumentParser, Namespace
from contextlib import chdir
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ARCHIVE_ROOT = "cap-x-20261106/capx/third_party/contact_graspnet_pytorch"
ARCHIVE_SHA = "db90bb02cf85b10f75d5a71d5153d202bf6528ee9a55233d04193339f508dbd1"
CHECKPOINT = "checkpoints/contact_graspnet/checkpoints/model.pt"
CHECKPOINT_SHA = "39fc3439d5814043ba64e0715c127c2e8aca6ea376c22614e11af1bc89317762"
FILES = frozenset(
    (
        "License.pdf",
        "README.md",
        "Pointnet_Pointnet2_pytorch/LICENSE",
        "Pointnet_Pointnet2_pytorch/models/pointnet2_utils.py",
        "checkpoints/contact_graspnet/config.yaml",
        CHECKPOINT,
        "contact_graspnet_pytorch/__init__.py",
        "contact_graspnet_pytorch/checkpoints.py",
        "contact_graspnet_pytorch/config_utils.py",
        "contact_graspnet_pytorch/contact_graspnet.py",
        "contact_graspnet_pytorch/mesh_utils.py",
        "contact_graspnet_pytorch/utils.py",
        "gripper_control_points/panda.npy",
        "gripper_control_points/panda_gripper_coords.pickle",
        "gripper_models/panda_gripper/finger.stl",
        "gripper_models/panda_gripper/hand.stl",
    )
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def prepare(archive: Path, vendor: Path) -> None:
    if vendor.exists():
        raise FileExistsError(f"Vendor directory already exists: {vendor}")
    if sha256(archive) != ARCHIVE_SHA:
        raise ValueError("The TAR SHA-256 differs from the recorded CaP-X archive.")

    vendor.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=vendor.parent) as temporary:
        staging = Path(temporary) / "contact_graspnet_pytorch"
        pending = set(FILES)
        prefix = f"{ARCHIVE_ROOT}/"
        with tarfile.open(archive, mode="r|gz") as source:
            for member in source:
                if not member.name.startswith(prefix):
                    continue
                relative = member.name.removeprefix(prefix)
                if relative not in FILES:
                    continue
                if not member.isfile() or relative not in pending:
                    raise ValueError(f"Invalid or duplicate archive member: {member.name}")
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                payload = source.extractfile(member)
                if payload is None:
                    raise ValueError(f"Cannot read archive member: {member.name}")
                with payload, target.open("xb") as stream:
                    shutil.copyfileobj(payload, stream)
                pending.remove(relative)
        if pending:
            raise ValueError(f"Missing archive files: {', '.join(sorted(pending))}")
        if sha256(staging / CHECKPOINT) != CHECKPOINT_SHA:
            raise ValueError("The extracted checkpoint SHA-256 differs from the recorded one.")
        staging.rename(vendor)
    print(json.dumps({"vendor": str(vendor), "files": len(FILES), "archive_sha256": ARCHIVE_SHA}))


def load_cpu_checkpoint(torch: object, np: object, model: object, path: Path) -> dict:
    from numpy.core.multiarray import scalar as numpy_scalar

    allowed = {"numpy.core.multiarray.scalar", "numpy.dtype"}
    globals_found = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    if not set(globals_found) <= allowed:
        raise ValueError(f"Unexpected checkpoint metadata globals: {globals_found}")
    with torch.serialization.safe_globals(
        [
            (numpy_scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
            type(np.dtype("int64")),
        ]
    ):
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]

    expected = model.state_dict()
    if set(expected) != set(state):
        raise ValueError("The checkpoint keys differ from the archived model.")
    for name, tensor in state.items():
        target = expected[name]
        if (
            not torch.is_tensor(tensor)
            or tensor.device.type != "cpu"
            or tensor.shape != target.shape
            or tensor.dtype != target.dtype
            or not torch.isfinite(tensor).all().item()
        ):
            raise ValueError(f"Invalid CPU checkpoint tensor: {name}")
    model.load_state_dict(state, strict=True)
    loaded = model.state_dict()
    if any(not torch.equal(loaded[name], tensor) for name, tensor in state.items()):
        raise ValueError("A loaded tensor differs from its CPU-mapped source.")
    return {
        "checkpoint_sha256": CHECKPOINT_SHA,
        "map_location": "cpu",
        "weights_only": True,
        "strict": True,
        "verified_state_entries": len(state),
        "verified_state_elements": sum(tensor.numel() for tensor in state.values()),
        "numpy_metadata_globals": sorted(globals_found),
    }


def infer(args: Namespace) -> None:
    vendor = args.vendor.resolve()
    input_path = args.input.resolve()
    output = args.output.resolve()
    if args.torch_site is not None:
        site = args.torch_site.resolve()
        if not (site / "torch" / "__init__.py").is_file():
            raise FileNotFoundError(f"Torch package not found in {site}.")
        sys.path.append(str(site))
    sys.path[:0] = [str(vendor / "Pointnet_Pointnet2_pytorch"), str(vendor)]

    import numpy as np
    import torch
    from contact_graspnet_pytorch.config_utils import load_config
    from contact_graspnet_pytorch.contact_graspnet import ContactGraspnet
    from contact_graspnet_pytorch.utils import depth2pc, regularize_pc_point_count
    from scipy.spatial import cKDTree

    checkpoint = vendor / CHECKPOINT
    if sha256(checkpoint) != CHECKPOINT_SHA:
        raise ValueError("The checkpoint SHA-256 differs from the recorded archive.")
    if args.threads < 1 or args.seed < 0:
        raise ValueError("Specify a positive thread count and a non-negative seed.")
    device = torch.device("cpu")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    with chdir(vendor):
        config = load_config(str(checkpoint.parent.parent), batch_size=1)
        model = ContactGraspnet(config, device).to(device)
        verification = load_cpu_checkpoint(torch, np, model, checkpoint)
        model.eval()
        with np.load(input_path, allow_pickle=False) as source:
            if "xyz" in source:
                full = source["xyz"].astype(float)
                target = source["target_xyz"].astype(float) if "target_xyz" in source else None
            else:
                depth, camera_k = source["depth"], source["camera_k"]
                full, _ = depth2pc(depth, camera_k)
                target = None
                if "target" in source:
                    target, _ = depth2pc(depth * (source["target"] != 0), camera_k)
        if full.ndim != 2 or full.shape[1] != 3:
            raise ValueError("Expected an N×3 camera-frame point cloud.")
        full = full[np.isfinite(full).all(axis=1) & (full[:, 2] > 0.2) & (full[:, 2] < 2.0)]
        if len(full) == 0:
            raise ValueError("The input has no finite points in the model depth interval.")
        if target is not None:
            if target.ndim != 2 or target.shape[1] != 3 or not np.isfinite(target).all():
                raise ValueError("Expected finite N×3 target points in the same camera frame.")
            if len(target) == 0:
                target = None

        # Match the vendor's point count, camera-axis conversion and mean centering.
        points = regularize_pc_point_count(full, config["DATA"]["raw_num_points"]).copy()
        points[:, :2] *= -1
        mean = points.mean(axis=0)
        points -= mean
        tensor = torch.from_numpy(points[None]).to(dtype=torch.float32, device=device)
        started = perf_counter()
        with torch.inference_mode():
            prediction = model(tensor)
        elapsed = perf_counter() - started

    poses = prediction["pred_grasps_cam"].reshape(-1, 4, 4).cpu().numpy().copy()
    contacts = prediction["pred_points"].reshape(-1, 3).cpu().numpy().copy()
    scores = prediction["pred_scores"].reshape(-1).cpu().numpy()
    poses[:, :3, 3] += mean
    contacts += mean
    poses[:, :2] *= -1
    contacts[:, :2] *= -1
    if (
        len(scores) == 0
        or len(poses) != len(scores)
        or len(contacts) != len(scores)
        or not np.isfinite(poses).all()
        or not np.isfinite(contacts).all()
        or not np.isfinite(scores).all()
        or not np.allclose(poses[:, 3], [0, 0, 0, 1])
    ):
        raise ValueError("The model produced malformed grasp data.")

    best = int(scores.argmax())
    summary = {
        **verification,
        "torch_version": torch.__version__,
        "device": str(device),
        "seed": args.seed,
        "threads": args.threads,
        "forward_seconds": elapsed,
        "scene_points": len(full),
        "network_input_points": len(points),
        "raw_proposals": len(scores),
        "top_score": float(scores[best]),
        "top_pose_camera": poses[best].tolist(),
    }
    arrays = {"poses": poses, "scores": scores, "contacts": contacts}
    if target is not None:
        distances, _ = cKDTree(target).query(contacts)
        threshold = float(config["TEST"]["filter_thres"])
        close = distances <= threshold
        arrays["distance_to_target_surface_m"] = distances
        summary.update(
            target_points=len(target),
            target_distance_threshold_m=threshold,
            raw_contacts_near_target=int(close.sum()),
            best_score_near_target=float(scores[close].max()) if close.any() else None,
        )
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "cube_grasp_raw.npz", **arrays)
    report = json.dumps(summary, indent=2)
    (output / "raw_inference.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("prepare", help="Verify the pinned TAR and extract model files.")
    extract.add_argument("--archive", type=Path, required=True)
    extract.add_argument("--vendor", type=Path, required=True)
    run = commands.add_parser("infer", help="Run the original model network on CPU.")
    run.add_argument("--vendor", type=Path, required=True)
    run.add_argument("--input", type=Path, default=Path(__file__).with_name("cube_rgbd.npz"))
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--torch-site", type=Path)
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.archive.resolve(), args.vendor.resolve())
    else:
        infer(args)


if __name__ == "__main__":
    main()
