"""Replay an existing physical trial in a fresh scratch directory, without spending API credits."""
from pathlib import Path
import argparse
import shutil
import tower_lab

ROOT=Path(__file__).resolve().parent

def replay(trial:str,destination:Path):
    original=ROOT/'runs'/trial
    if not original.is_relative_to(ROOT/'runs') or '..' in Path(trial).parts:
        raise ValueError('Expected a study-relative trial')
    spec=tower_lab.read(original/'spec.json')
    assert spec['name']==trial
    canonical=tower_lab.read(original/'result.json')
    destination.mkdir(parents=True,exist_ok=False)
    if spec.get('parent'):
        parent=spec['parent']
        source=ROOT/'runs'/parent
        anchor=destination/'runs'/parent
        for name in [f"before_{spec['fork']}.json",'calls.jsonl.gz','hashes.json','trajectories/trial/physics.jsonl.gz']:
            (anchor/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/name,anchor/name)
    tower_lab.HERE=destination
    observed=tower_lab.run(spec)
    checks={k:canonical[k]==observed[k] for k in ('controls','physics','score','policy_stop','logical_calls','samples','actual_calls','physical_steps')}
    tower_lab.save(destination/'comparison.json',dict(trial=trial,checks=checks))
    if not all(checks.values()):raise ValueError(checks)
    print('All rollout fields matched including native strict score and every physics sample.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trial');p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    replay(args.trial,args.out.resolve())
