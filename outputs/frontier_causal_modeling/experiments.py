"""Run frozen acquisitions or obtain sealed four-way outcomes in the independent evaluator."""
from __future__ import annotations
import contextlib
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import sys
import argparse
from datetime import datetime,timezone

from tower_lab import HERE,read,run,save,sha
from protocol_builder import case
from features import example,frame
import gzip

PRO=HERE/'protocol'
TEACH=HERE/'teacher'
def now():return datetime.now(timezone.utc).isoformat()
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def locked(path,filters):
    values={str(p.relative_to(HERE)):digest(p) for p in filters}
    if path.exists():
        if values!=read(path)['files']:raise RuntimeError('Frozen inputs changed')
    else:
        save(path,dict(at=now(),files=values))

def split_lock():
    locked(PRO/'split_lock.json',[PRO/f for f in ('criteria.json','initial.json','candidate_pool.json','uniform.json','heldout.json','gate0.json')]+
           [HERE/x for x in ['tower_lab.py','features.py','protocol_builder.py','teacher/prompt.txt','teacher/observations.json']])

def training_jobs(source):
    pool=read(PRO/'candidate_pool.json')
    uniform=read(PRO/'uniform.json')
    indices=uniform['indices'] if source=='uniform' else read(PRO/'teacher_selection.json')['result']
    assert len(set(indices))==len(indices)==48 and all(type(i)==int and 0<=i<len(pool) for i in indices)
    return [case(f'{source}/t{n:02d}',s,pool[i]) for n,(s,i) in enumerate(zip(uniform['extra_layout_seeds'],indices,strict=True))]

def training(source,n):
    return read(TEACH/'observations.json')+read(PRO/(source+'_examples.json'))[:n]

def collect_training(source,workers):
    manifest=training_jobs(source)
    save(PRO/(source+'_runs.json'),manifest)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(run,manifest))
    save(PRO/(source+'_examples.json'),[example(c) for c in manifest])
    print('Training rollouts',len(results))

ARMS=('ref','fix1','fix2','joint')
def candidates(c):
    a,b=c['stages']
    plans=[deepcopy(c['plan']) for _ in ARMS]
    for p,k in [(plans[1],a),(plans[2],b),(plans[3],a),(plans[3],b)]:
        p[k-1]=[0,0,0]
    return plans

def create_fork(c,arm):
    if arm=='ref':return c
    changes=candidates(c)[ARMS.index(arm)]
    return {**c,'name':'test/'+c['scene']+'/'+arm,'plan':changes,'fork':c['cut'],'parent':c['name']}

def seal_episode(c):
    # Never echo outcomes from sealed runs to the selecting or fitting process.
    with (HERE/'runs'/('sealed_'+c['scene']+'_'+c['name'].split('/')[-1]+'.txt')).open('x') as f:
        with contextlib.redirect_stdout(f):
            run(c)
    return c['name']

def forecast_input(c):
    # Read only the prefix. Targets and the rest of the trajectory are never accessed here.
    d=HERE/'runs'/c['name']
    snap=read(d/f"before_{c['cut']}.json")
    with gzip.open(d/'trajectories/trial/physics.jsonl.gz','rt') as f:
        for _ in range(snap['history_len']):last=next(f)
    obs=json.loads(last)
    assert sha(obs)==snap['scene']
    return dict(state=frame(obs,c['cut']),plans=candidates(c))

def test_lock():
    inputs=[PRO/f for f in ('split_lock.json','uniform_examples.json','teacher_examples.json','teacher_selection.json','diagnostics.json')]+[
        HERE/x for x in ['experiments.py','predict.py','teacher/worker.py','teacher/bundle/model.py','evaluate_predictions.py','diagnostics.py','height_control.py']]
    inputs+=sorted((HERE/'analysis').glob('*.py'))
    locked(PRO/'test_lock.json',inputs)

def heldout(phase,workers):
    scenes=read(PRO/'heldout.json')
    assert len({c['seed'] for c in scenes})==30
    if phase=='ref':
        assert not (HERE/'runs/test').exists()
        test_lock()
        jobs=scenes
    else:
        assert (PRO/'test_lock.json').exists()
        test_lock()
        assert (PRO/'prediction_lock.json').exists()
        jobs=[create_fork(c,a) for c in scenes for a in ARMS[1:]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(seal_episode,jobs),1):
            if i%10==0:print('Sealed executions',i,flush=True)
    if phase=='ref':
        save(PRO/'inference_inputs.json',[forecast_input(c) for c in scenes])
    else:
        save(PRO/'physically_complete.json',dict(utc=now(),test_counts=[30,90]))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('op',choices=['uniform','teacher','ref','alternatives','lock'])
    parser.add_argument('--workers',type=int,default=6)
    a=parser.parse_args()
    split_lock()
    if a.op in ('uniform','teacher'):collect_training(a.op,a.workers)
    elif a.op!='lock':heldout(a.op,a.workers)
