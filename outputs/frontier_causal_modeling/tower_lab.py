"""Branch the existing RGB-D controller at an actual pick boundary, with no source changes."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
from recoverability.native.long_horizon import baseline, specs
from recoverability.native.long_horizon.recording import Recorder, SceneRobot, to_json
from recoverability.native.long_horizon.score import evaluate
from recoverability.native.long_horizon.tracker import _Track, _Detection
from recoverability.native.long_horizon.world import TabletopWorld

HERE = Path(__file__).resolve().parent
CFG = specs.load_task_config("ordered_tower")
ORDER = list(CFG["goal"]["stacks"]["tower"]["bottom_to_top"])
STATE = mujoco.mjtState.mjSTATE_INTEGRATION

def sha(obj):
    return hashlib.sha256(to_json(obj).encode()).hexdigest()

def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)

def read(path):
    return json.loads(path.read_bytes())

def records(path):
    with gzip.open(path,'rt') as f:
        return [json.loads(line) for line in f]

def integration(model,data):
    x=np.empty(mujoco.mj_stateSize(model,STATE))
    mujoco.mj_getState(model,data,x,STATE)
    return x.tolist()

def simple(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))

def snapshot(rec, layer, log, seed, plan):
    w=rec.world
    tr=rec.sensor.tracker
    obj=dict(seed=seed, stage=layer, plan=plan, layout=sha(w.layout),
             integration=integration(w.model,w.data), controller_scratch=integration(w.model,w._controller._scratch),
             rng=w._env._rng.bit_generator.state, steps=w._env.steps, next_sample=w._next_sample,
             task_hash=sha(CFG), observation=rec.sensor._cached, held=rec.sensor.held_hint,
             tracker=dict(tracks=[asdict(t) for t in tr._tracks], timestamp=tr._timestamp, held=tr._held_track_id, tcp=tr._tcp),
             actions=rec.action_count, time_origin=rec.time_origin, last_observation=rec.last_observation,
             phase=rec.phase_name, fields=rec.phase_fields, policy_prefix=len(log), prefix_digest=sha(log),
             history_len=len(rec.history), scene=sha(w.oracle()), frame_count=rec.frame_count)
    return json.loads(json.dumps(obj, default=simple,allow_nan=False))

def restore(rec,snap,history):
    w=rec.world
    assert sha(w.layout)==snap['layout'] and sha(CFG)==snap['task_hash']
    x=np.array(snap['integration'])
    mujoco.mj_setState(w.model,w.data,x,STATE)
    mujoco.mj_forward(w.model,w.data)
    # Forward dynamics fills cached kinematics and forces. Restore warm-start fields exactly.
    mujoco.mj_setState(w.model,w.data,x,STATE)
    mujoco.mj_setState(w.model,w._controller._scratch,np.array(snap['controller_scratch']),STATE)
    w._env._rng.bit_generator.state=snap['rng']
    w._env._steps=snap['steps']
    w._next_sample=snap['next_sample']
    tr=rec.sensor.tracker
    ts=snap['tracker']
    for t in ts['tracks']:
        d=t['detection']
        det=None if d is None else _Detection(np.array(d['position']),d['confidence'],tuple(d['views']))
        tr._tracks.append(_Track(t['track_id'],t['color'],np.array(t['last_position']),t['last_seen'],det,np.array(t['predicted_delta'])))
    tr._timestamp=ts['timestamp']
    tr._held_track_id=ts['held']
    tr._tcp=None if ts['tcp'] is None else np.array(ts['tcp'])
    rec.sensor._cached=deepcopy(snap['observation'])
    rec.sensor.held_hint=snap['held']
    rec.action_count=snap['actions']
    rec.time_origin=snap['time_origin']
    rec.last_observation=snap['last_observation']
    rec.phase_name=snap['phase']
    rec.phase_fields=snap['fields'].copy()
    rec.frame_count=snap['frame_count']
    rec.history.extend([{k:s[k] for k in ('sim_time','gripper_width','objects','contacts')} for s in history])
    for s in history:
        rec.physics.write(to_json(s)+'\n')
    assert integration(w.model,w.data)==snap['integration']
    assert sha(w.oracle())==snap['scene'], 'restored derived physical frame differs'

class Boundaries:
    """Reconstruct the policy stack from recorded public return values only, then hand back."""
    def __init__(self,rec,root,seed,plan,prefix):
        self.rec=rec
        self.live=SceneRobot(rec)
        self.root=root
        self.seed=seed
        self.plan=plan
        self.log=[]
        self.prefix=prefix
        self.frames=[]
        self.layer=0

    def phase(self,name,**fields):
        if name=='pick':
            self.layer=fields['index']
            if len(self.log)>=len(self.prefix):
                s=snapshot(self.rec,self.layer,self.log,self.seed,self.plan)
                save(self.root/f'before_{self.layer}.json',s)
                if self.prefix and len(self.log)==len(self.prefix):
                    assert {k:v for k,v in s.items() if k!='plan'}==self.check, 're-entry differs before treatment'
        if len(self.log)<len(self.prefix):
            assert self.prefix[len(self.log)]==dict(name='phase',args=[name,fields])
        else:
            self.live.phase(name,**fields)
        self.log.append(dict(name='phase',args=[name,fields]))

    def __getattr__(self,name):
        if name not in ('observe','move_to','close_gripper','open_gripper','wait'):
            raise AttributeError(name)
        def call(*args):
            request=dict(name=name,args=list(args))
            i=len(self.log)
            if i<len(self.prefix):
                saved=self.prefix[i]
                assert request=={k:saved[k] for k in request},'prefix policy diverged'
                result=saved['result']
            else:
                result=getattr(self.live,name)(*args)
            self.log.append({**request,'result':result})
            return deepcopy(result)
        return call

class Placement(baseline._Baseline):
    def _place(self,destination):
        i=self.active.index-1
        dx,dy,dz=self.robot.plan[i]
        x,y,z=destination
        return super()._place((x+dx/1000,y+dy/1000,z+dz/1000))

def run(case):
    root=HERE/'runs'/case['name']
    root.mkdir(parents=True,exist_ok=False)
    save(root/'spec.json',case)
    plan=case['plan']
    seed=case['seed']
    assert len(plan)==6 and all(len(d)==3 and max(abs(x) for x in d)<=35 and d[2]>=0 for d in plan)
    start=monotonic()
    layout=specs.setup(CFG,seed)
    parent=case.get('parent')
    fork=case.get('fork')
    prefix=[]
    with ExitStack() as stack:
        w=stack.enter_context(TabletopWorld('ordered_tower',seed,CFG,layout,CFG['palette']))
        rec=Recorder(w,CFG,root,'trial',stack,start)
        if parent:
            base=HERE/'runs'/parent
            s=read(base/f'before_{fork}.json')
            assert s['seed']==seed and s['plan'][:fork-1]==plan[:fork-1]
            prefix=records(base/'calls.jsonl.gz')[:s['policy_prefix']]
            assert sha(prefix)==s['prefix_digest']
            hist=records(base/'trajectories/trial/physics.jsonl.gz')[:s['history_len']]
            assert sha(hist)==read(base/'hashes.json')[str(fork)]
            restore(rec,s,hist)
        else:
            rec.sample_physics()
        w.sampler=rec.sample_physics
        if not parent:
            rec.capture()
            rec.keyframe('initial',{})
        robot=Boundaries(rec,root,seed,plan,prefix)
        if parent:
            robot.check={k:v for k,v in s.items() if k!='plan'}
        policy=Placement(robot,specs.public_goal(CFG))
        reason=None
        try:
            policy.build_stacks(None,'tower_transfer')
        except baseline.PolicyBlocked as exc:
            reason=exc.reason
            policy._phase('failed',reason=reason,detail=exc.details)
        else:
            policy.stage='final_validation'
            policy._phase('policy_completed',completed_operations=policy.operations)
        assert len(robot.log)>=len(prefix)
        rec.check_budget()
        assert w.wait(CFG['final_dwell_s'])['success']
        rec.sample_physics()
        rec.check_budget()
        verdict=evaluate(CFG,rec.history)
        assert verdict['reason'] not in {'invalid_oracle_state','invalid_oracle_history'}
        with gzip.open(root/'calls.jsonl.gz','xt',compresslevel=2) as f:
            for entry in robot.log:
                f.write(to_json(entry)+'\n')
        assert not any(w.data.warning.number)
        report=dict(name=case['name'],seed=seed,initial=sha(layout),score=verdict,
                    policy_stop=reason,completed=policy.operations,stage=robot.layer,logical_calls=rec.action_count,
                    actual_calls=rec.action_count-(s['actions'] if parent else 0),
                    physical_steps=w._env.steps-(s['steps'] if parent else 125),
                    sim_time=w.data.time,controls=sha(robot.log),parent=parent,fork=fork,restore_exact=True if parent else None)
    hist=records(root/'trajectories/trial/physics.jsonl.gz')
    assert evaluate(CFG,hist)==verdict
    report['physics']=sha(hist)
    report['samples']=len(hist)
    save(root/'hashes.json',{p.stem.split('_')[1]:sha(hist[:read(p)['history_len']]) for p in root.glob('before_*.json')})
    if parent:
        assert read(root/'hashes.json')[str(fork)]==read(base/'hashes.json')[str(fork)]
    report['wall_seconds']=monotonic()-start
    save(root/'result.json',report)
    print(case['name'],report['score']['success'],verdict['metrics']['subgoals_completed'],reason,round(report['wall_seconds'],1),flush=True)
    return report

def batch(cases,workers):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run,cases))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('--workers',default=5,type=int)
    args=p.parse_args()
    batch(read(args.manifest),args.workers)
