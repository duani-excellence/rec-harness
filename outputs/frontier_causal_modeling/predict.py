"""Model fitting and blinded prediction. No simulation, physics scoring or evaluation labels."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from datetime import datetime, timezone
from analysis import DataModel,HumanModel,HeuristicModel

HERE=Path(__file__).resolve().parent
PRO=HERE/'protocol'
TEACH=HERE/'teacher'
OUT=HERE/'predictions'

def read(p):return json.loads(p.read_bytes())
def write(p,data):
    with p.open('x') as f:print(json.dumps(data,allow_nan=False,indent=2),file=f)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def launch(request):
    with TemporaryDirectory() as tmp:
        start=perf_counter()
        proc=subprocess.run([sys.executable,'-I','-B',str(TEACH/'worker.py')],
             input=json.dumps(request,allow_nan=False).encode(),env={'LANG':'en_US.UTF-8','VECLIB_MAXIMUM_THREADS':'1'},
             capture_output=True,timeout=130,cwd=tmp)
        if proc.returncode:
            raise RuntimeError((proc.returncode,proc.stderr.decode()[:900]))
        row=json.loads(proc.stdout)
        row['process_seconds']=perf_counter()-start
        return row

def select():
    assert not (PRO/'teacher_selection.json').exists()
    result=launch(dict(mode='select',training_data=read(TEACH/'observations.json'),
                       candidates=read(PRO/'candidate_pool.json'),count=48))
    assert len(set(result['result']))==48
    write(PRO/'teacher_selection.json',result)

def comparator(model,training,inputs):
    t=perf_counter()
    model.fit(training)
    fit=perf_counter()-t
    results=[]
    t=perf_counter()
    for item in inputs:
        state=item['state']
        plans=item['plans']
        ps=[model.predict(state,action) for action in plans]
        delta=[0.0]+[model.predict_effect(state,plans[0],action) for action in plans[1:]]
        results.append(dict(p=ps,effect=delta))
    return dict(result=results,fit_seconds=fit,infer_seconds=perf_counter()-t)

def forecast():
    for p,h in read(PRO/'test_lock.json')['files'].items():
        assert sha(HERE/p)==h,p
    OUT.mkdir(exist_ok=False)
    inputs=read(PRO/'inference_inputs.json')
    initial=read(TEACH/'observations.json')
    times=[]
    for n in [0,12,24,48]:
        for group in ['A','B','C','D']+(['Human','Heuristic'] if n==0 else []):
            if not n and group in ('B','D'):continue
            design='uniform' if group in ('A','C') else 'teacher'
            train=initial+read(PRO/f'{design}_examples.json')[:n]
            if group in ('C','D'):
                batch=launch(dict(mode='predict',training_data=train,candidates=inputs))
            else:
                cls={'Human':HumanModel,'Heuristic':HeuristicModel}.get(group,DataModel)
                batch=comparator(cls(),train,inputs)
            assert len(batch['result'])==len(inputs)==30
            for r in batch['result']:
                assert len(r['p'])==len(r['effect'])==4
                assert all(abs(p-r['p'][0]-e)<1.e-7 for p,e in zip(r['p'],r['effect']))
            dest=OUT/f'{group}_{n:02}.json'
            write(dest,batch['result'])
            times.append(dict(group=group,budget=n,n_training=len(train),**{k:v for k,v in batch.items() if k!='result'}))
            print(group,n,'fit',round(batch['fit_seconds'],5),'infer',round(batch['infer_seconds'],5),flush=True)
    write(OUT/'costs.json',times)
    write(PRO/'prediction_lock.json',dict(at=datetime.now(timezone.utc).isoformat(),files={p.name:sha(p) for p in sorted(OUT.glob('*.json'))},
        inputs_sha=sha(PRO/'inference_inputs.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('op',choices=['forecast','select','smoke'])
    op=p.parse_args().op
    if op=='select':select()
    if op=='forecast':forecast()
    if op=='smoke':
        initial=read(TEACH/'observations.json')
        inp=[dict(state=row['state'],plans=[row['intervention'],[[0,0,0] for _ in range(6)]]) for row in initial]
        out=launch(dict(mode='predict',training_data=initial,candidates=inp))
        write(PRO/'teacher_smoke.json',out)
        print('Ran',len(out['result']),'development input pairs')
