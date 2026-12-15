"""Independent read-only audit of interventions, full histories, snapshots and program outputs."""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import hashlib
import platform
import sys
import mujoco
from tower_lab import HERE,read,records,sha,evaluate,CFG,STATE,save,specs
from features import example
from experiments import PRO,digest,split_lock,test_lock,ARMS

def verify(root):
    spec=read(root/'spec.json')
    result=read(root/'result.json')
    tr=root/'trajectories/trial'
    history=records(tr/'physics.jsonl.gz')
    log=records(root/'calls.jsonl.gz')
    assert len(history)==result['samples']
    assert sha(history)==result['physics'] and sha(log)==result['controls']
    assert result['score']==evaluate(CFG,history)
    assert sha(specs.setup(CFG,spec['seed']))==result['initial']
    stage_keys=sorted(int(x.stem.split('_')[1]) for x in root.glob('before_*.json'))
    start=spec.get('fork',1)
    assert stage_keys==list(range(start,result['stage']+1)),(root,stage_keys)
    receipts=[a for a in log if a['name']!='phase']
    assert len(receipts)==result['logical_calls']
    prefix=len(receipts)-result['actual_calls']
    actions=[json.loads(s) for s in (tr/'actions.jsonl').read_text().splitlines()]
    assert len(actions)==2*result['actual_calls']
    for c,a,b in zip(receipts[prefix:],actions[::2],actions[1::2],strict=True):
        assert a['id']==b['id'] and a['arguments']==c['args'] and a['action']==c['name']
        assert b['result']==c['result']
    if spec.get('parent'):
        parent=HERE/'runs'/spec['parent']
        assert result['restore_exact']
        source=read(parent/f'before_{start}.json')
        restored=read(root/f'before_{start}.json')
        assert {k:v for k,v in source.items() if k!='plan'}=={k:v for k,v in restored.items() if k!='plan'}
        assert source['plan'][:start-1]==spec['plan'][:start-1]
        assert read(root/'hashes.json')[str(start)]==read(parent/'hashes.json')[str(start)]
    hashes=read(root/'hashes.json')
    for k in stage_keys:
        s=read(root/f'before_{k}.json')
        assert s['policy_prefix']<len(log)
        n=s['history_len']
        assert s['scene']==sha(history[n-1])
        assert s['integration'][0]==history[n-1]['sim_time']
        assert s['prefix_digest']==sha(log[:s['policy_prefix']])
        assert s['plan']==spec['plan'] and s['layout']==result['initial']
        assert sha(history[:n])==hashes[str(k)]
        assert s['task_hash']==sha(CFG)
        first=log[s['policy_prefix']]
        assert first['name']=='phase' and first['args'][0]=='pick' and first['args'][1]['index']==k
        # For every actual release, independently reconstruct the commanded descent in metres.
        target=first['args'][1]['destination']
        requested=[x+y/1000 for x,y in zip(target,spec['plan'][k-1],strict=True)]
        requested[2]+=0.008
        end=len(log) if k==stage_keys[-1] else read(root/f'before_{k+1}.json')['policy_prefix']
        seq=log[s['policy_prefix']:end]
        opened=[seq[i-1]['args'][0] for i,r in enumerate(seq) if i and r['name']=='open_gripper'
                and seq[i-1]['name']=='move_to' and seq[i-1]['args'][0][2]<0.49]
        if k<=result['completed']:
            assert requested in opened,(spec['name'],k,requested,opened)
    return dict(path=spec['name'],seed=spec['seed'],initial=result['initial'],parent=spec.get('parent'),
                fork=spec.get('fork'),stages=stage_keys,score=result['score']['success'],reason=result['score']['reason'],
                layers=result['score']['metrics']['subgoals_completed'],policy_stop=result['policy_stop'],
                calls=result['actual_calls'],steps=result['physical_steps'],seconds=result['wall_seconds'],
                samples=len(history),physics=result['physics'],controls=result['controls'],plan=spec['plan'])

def main(dest):
    split_lock()
    test_lock()
    folders=sorted(p.parent for p in (HERE/'runs').rglob('spec.json'))
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(verify,folders))
    splits=Counter(r['path'].split('/')[0] for r in rows)
    assert splits==dict(pilot=18,initial=12,uniform=48,teacher=48,test=120,height=16),splits
    train={r['initial'] for r in rows if not r['path'].startswith(('test/','height/'))}
    test={r['initial'] for r in rows if r['path'].startswith('test/')}
    height={r['initial'] for r in rows if r['path'].startswith('height/')}
    assert train.isdisjoint(test) and len(test)==30
    assert len(height)==4 and height.isdisjoint(test|train)
    source=read(HERE/'teacher/bundle/output.json')['model_source']
    assert source.encode()==(HERE/'teacher/bundle/model.py').read_bytes()
    assert read(HERE/'teacher/bundle/usage.json')['llm_calls']==1
    for name,examples in [('initial',HERE/'teacher/observations.json'),('uniform',PRO/'uniform_examples.json'),('teacher',PRO/'teacher_examples.json')]:
        manifest=read(PRO/('initial.json' if name=='initial' else name+'_runs.json'))
        assert [example(c) for c in manifest]==read(examples)
    for r in rows:
        if 'pilot/replay' in r['path']:
            assert r['physics']==read(HERE/'runs/pilot/p00/result.json')['physics']
    native=read(HERE/'native_control/native_equivalence.json')
    td=HERE/'native_control/trajectories'/native['episode']
    hist=records(td/'physics.jsonl.gz')
    assert sha(hist)==native['physics_hash']==read(HERE/'runs/pilot/p00/result.json')['physics']
    assert evaluate(CFG,hist)==read(HERE/'runs/pilot/p00/result.json')['score']
    result=dict(passed=True,counts=splits,rollouts=len(rows)+1,native_controls=1,
                controller_actions=sum(r['calls'] for r in rows)+native['actions'],
                actual_suffix_seconds=sum(r['steps'] for r in rows)*0.002+native['simulation_seconds'],
                setup_steps_per_world=125,wall_seconds_sum=sum(r['seconds'] for r in rows)+native['duration'],
                snapshots=sum(len(r['stages']) for r in rows),
                exact_restores=sum(r['fork'] is not None for r in rows),heldout_initial_states=len(test),
                mechanism_states=len(height),development_states=len(train),cross_split_overlap=len(train&test),
                machine=platform.machine(),os=platform.platform(),python=platform.python_version(),mujoco=mujoco.__version__)
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/'verified.json',result)
    with (dest/'index.jsonl').open('x') as f:
        for r in rows:print(json.dumps(r,ensure_ascii=False,separators=(',',':')),file=f)
    print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'audit')
    main(p.parse_args().out)
