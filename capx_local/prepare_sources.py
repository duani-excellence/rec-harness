"""Extract the local CaP-X task sources and their matching Robosuite fork."""

import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

ARCHIVE_SHA256 = "db90bb02cf85b10f75d5a71d5153d202bf6528ee9a55233d04193339f508dbd1"
ROOT = "cap-x-20261106"


def required(path: str) -> bool:
    if path.startswith("capx/third_party/"):
        return path.startswith("capx/third_party/robosuite/")
    return path.startswith(("capx/", "env_configs/")) or path in {
        "LICENSE",
        ".gitmodules",
        "SUBMODULES.txt",
        "pyproject.toml",
        "uv.lock",
        "README.md",
    }


def prepare(archive: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Source archive differs from the audited snapshot")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp) / "source"
        with tarfile.open(archive, "r|gz") as tar:
            for entry in tar:
                rel = PurePosixPath(entry.name).relative_to(ROOT)
                if ".." in rel.parts:
                    raise ValueError("Invalid archive path")
                if not required(str(rel)) or not entry.isfile():
                    continue
                out = root / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(entry) as src, out.open("xb") as target:
                    shutil.copyfileobj(src, target)
        metadata = {"archive": archive.name, "sha256": ARCHIVE_SHA256}
        (root / "source-manifest.json").write_text(json.dumps(metadata, indent=2))
        root.rename(destination)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
