"""Prospective P3. Every trajectory starts in a fresh world; one current-state decision, no rewind."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime,timezone
import contextlib
from pathlib import Path
from random import Random
import sys
from time import perf_counter
import argparse
import json
import tower_lab as lab
from features import frame
from experiments import HERE,PRO,ARMS,read,save,training,candidates,sha,locked,test_lock
from protocol_builder import case,plan
from predict import launch
from analysis import DataModel,HumanModel,HeuristicModel

ONLINE=HERE/'online'
GROUPS=('reference','Heuristic','Human','A','D','both')
RAW=lab.Boundaries
def new_scenes():
    rng=Random(610146)
    def action():
        m=rng.choice([5,7,9,11,12,14,16,17])
        u,v=rng.choice([(1,0),(0,1),(-1,0),(0,-1)])
        return [m*u,m*v,rng.choice([0,0,0,5,10,15,20])]
    rows=[]
    for stratum in ['magnitude','late_stage','combination']:
        for index in range(10):
            a,b=sorted(rng.sample([2,3,4,5],2))
            if stratum=='magnitude':
                u,v=[rng.choice([6,8,10,13,15]) for _ in range(2)]
                sign=rng.choice([-1,1])
                d1=[u*sign,0,rng.choice([0,8,13])]
                d2=[v*(1 if index%2 else -1)*sign,0,rng.choice([0,8,13])]
            elif stratum=='late_stage':
                b=6
                d1,d2=action(),action()
            else:
                a=rng.choice([2,3,4]);b=a+1
                sign=rng.choice([-1,1])
                d1=[rng.choice([5,7,9,11])*sign,rng.choice([-7,5,9]),rng.choice([0,10])]
                d2=[rng.choice([-9,-5,5,7])*sign,rng.choice([-11,-7,5]),rng.choice([0,5,15])]
            i=len(rows)
            rows.append(dict(**case(f'o{i:02}',16000+i,plan({a:d1,b:d2})),stages=[a,b],stratum=stratum))
    return rows

def lock():
    test_lock()
    locked(ONLINE/'freeze.json',[Path(__file__).resolve(),HERE/'evaluation/p3_gate.json',
           ONLINE/'plan.json',PRO/'prediction_lock.json',PRO/'test_lock.json'])

def enroll():
    assert read(HERE/'evaluation/p3_gate.json')['advance']
    ONLINE.mkdir(exist_ok=False)
    save(ONLINE/'plan.json',dict(created=datetime.now(timezone.utc).isoformat(),scenes=new_scenes(),groups=GROUPS,
        question='One on-robot decision before any changed motion. No historical snapshot is loaded. Each arm re-executes the entire task forward.',
        arms='A,D at 48, fixed human and max-deviation heuristic may restore at most one of two offsets. Reference follows requested plan. Both simply restores both offsets and is an unrestricted comparator.',
        rule='Propose change only for strictly positive maximum predicted effect >1e-10. Choose first in an exact positive tie. No action resampling. No intermediate decision or extra LLM. Current simulator frame is the same privileged input modality as the offline study.',
        metrics='Strict outcomes, changed arms vs matched reference, unproductive corrections (same or worse binary result), actual calls including observation, simulated and aggregate wall time. Reference failures avoided are prevention, not rescue from a failed state. Paired scene bootstrap.'))
    lock()

def act(group,state,plans):
    if group in ('reference','both'):return (0 if group=='reference' else 3),{}
    t=perf_counter()
    if group=='D':
        raw=launch(dict(mode='predict',training_data=training('teacher',48),candidates=[dict(state=state,plans=plans[:3])]))
        p=raw['result'][0]
        p.update(fit_seconds=raw['fit_seconds'],infer_seconds=raw['infer_seconds'])
    else:
        cls={'A':DataModel,'Human':HumanModel,'Heuristic':HeuristicModel}[group]
        model=cls()
        data=training('uniform',48)
        start=perf_counter()
        model.fit(data)
        fit=perf_counter()-start
        start=perf_counter()
        prob=[model.predict(state,a) for a in plans[:3]]
        p=dict(p=prob,effect=[v-prob[0] for v in prob],fit_seconds=fit,infer_seconds=perf_counter()-start)
    p.update(decision_wall_seconds=perf_counter()-t)
    best=max(p['effect'])
    j=0 if best<=1e-10 else next(j for j,v in enumerate(p['effect']) if v>=best-1e-10)
    return j,p

def execute(job):
    c,group=job
    lab.HERE=ONLINE
    name=c['name']+'/'+group
    root=ONLINE/'runs'/name
    plans=candidates(c)
    class Forward(RAW):
        def phase(self,label,**fields):
            if label=='pick' and fields['index']==c['cut']:
                assert not self.prefix
                state=frame(self.rec.world.oracle(),c['cut'])
                start=perf_counter()
                index,detail=act(group,state,plans)
                self.plan=deepcopy(plans[index])
                save(root/'choice.json',dict(state=state,preaction_sim_time=self.rec.world.data.time,
                    index=index,arm=ARMS[index],command=self.plan,decision=detail,
                    wall_s=perf_counter()-start,existing_calls=self.rec.action_count))
            super().phase(label,**fields)
    lab.Boundaries=Forward
    with (ONLINE/(c['name']+'-'+group+'.stdout')).open('x') as out:
        with contextlib.redirect_stdout(out):
            try:
                lab.run({**c,'name':name,'method':group})
            finally:
                lab.Boundaries=RAW
    assert (root/'choice.json').is_file()
    return name

def main():
    p=argparse.ArgumentParser();p.add_argument('op',choices=['enroll','run'])
    p.add_argument('--workers',type=int,default=7)
    a=p.parse_args()
    if a.op=='enroll':enroll();return
    assert (ONLINE/'freeze.json').is_file()
    lock()
    spec=read(ONLINE/'plan.json')
    jobs=[(c,g) for c in spec['scenes'] for g in spec['groups']]
    Random(90771).shuffle(jobs)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for n,s in enumerate(pool.map(execute,jobs),1):
            if n%30==0:print('Online completed',n,flush=True)
    save(ONLINE/'complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),rollouts=len(jobs)))
if __name__=='__main__':main()
