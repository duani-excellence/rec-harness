"""Pin only dependencies used by the native tower study. Do not copy the original repository."""
import hashlib
import json
from pathlib import Path
import platform
import sys
from importlib.metadata import version

root=Path.home()/'dqb/recoverability-harness'
src=root/'src/recoverability'
items=[root/'uv.lock',root/'pyproject.toml',root/'runs/long_horizon_acceptance/summary.json',
       root/'runs/execution_graph_recovery_v5/physics_v5.py',
       root/'runs/failure_trajectory_corpus_v3/SHA256SUMS']
for name in ['environment','native','schemas','resources/franka_emika_panda']:
    items.extend(p for p in (src/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('.'))
record=dict(project=str(root),system=platform.platform(),python=sys.version,library_versions={k:version(k) for k in ['mujoco-core','scipy','numpy','pydantic','pyyaml']},files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(items)})
out=Path(__file__).resolve().parent/'protocol/host.json'
if out.exists():
    assert json.loads(out.read_bytes())==record
    print('Identity check passed')
else:
    with out.open('x') as f:print(json.dumps(record,indent=2),file=f)
print(len(record['files']),'host files')
