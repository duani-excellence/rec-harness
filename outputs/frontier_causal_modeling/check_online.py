"""Evaluate the fresh P3 trials only after all forward-only choices and scores are saved."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import defaultdict
from statistics import mean
import argparse
import numpy as np
import json
from prospective import ONLINE,lock,read,GROUPS,save,sha,ARMS,candidates
from tower_lab import records,CFG,evaluate
from features import frame

def check(c):
    records_out=[]
    prefixes=set()
    for g in GROUPS:
        d=ONLINE/'runs'/c['name']/g
        result=read(d/'result.json')
        spec=read(d/'spec.json')
        choice=read(d/'choice.json')
        i=choice['index']
        assert spec['plan']==c['plan'] and spec['seed']==c['seed']
        assert result['parent'] is None and result['logical_calls']==result['actual_calls']
        assert choice['command']==candidates(c)[i]
        if g in ('both','reference'):
            assert i=={'both':3,'reference':0}[g]
        else:
            scores=choice['decision']['effect']
            assert len(scores)==3
            best=max(scores)
            assert i==(0 if best<=1e-10 else next(k for k,v in enumerate(scores) if v>=best-1e-10))
        history=records(d/'trajectories/trial/physics.jsonl.gz')
        assert sha(history)==result['physics']
        assert evaluate(CFG,history)==result['score']
        calls=records(d/'calls.jsonl.gz')
        assert sha(calls)==result['controls']
        k=c['cut']
        snap=read(d/f'before_{k}.json')
        assert snap['plan']==choice['command']
        assert snap['actions']==choice['existing_calls']
        n=snap['history_len']
        assert choice['state']==frame(history[n-1],k)
        assert snap['integration'][0]==history[n-1]['sim_time']==choice['preaction_sim_time']
        prefixes.add(sha([sha(history[:n]),sha(calls[:snap['policy_prefix']]),{a:b for a,b in snap.items() if a!='plan'}]))
        for stage in range(1,result['stage']+1):
            meta=read(d/f'before_{stage}.json')
            assert meta['plan']==(c['plan'] if stage<k else choice['command'])
            if stage>result['completed']:continue
            start=meta['policy_prefix']
            end=len(calls) if stage==result['stage'] else read(d/f'before_{stage+1}.json')['policy_prefix']
            action=calls[start:end]
            target=action[0]['args'][1]['destination']
            xyz=[a+b/1000 for a,b in zip(target,choice['command'][stage-1],strict=True)]
            xyz[2]+=0.008
            assert any(a['name']=='move_to' and a['args']==[xyz] and b['name']=='open_gripper' for a,b in zip(action,action[1:]))
        records_out.append(dict(scene=c['name'],group=g,decision=ARMS[i],selected=i,success=int(result['score']['success']),
            stopped=result['policy_stop'],calls=result['actual_calls'],seconds=result['wall_seconds'],sim_seconds=result['physical_steps']*.002,
            decision_seconds=choice['wall_s'],physics=result['physics'],commands=result['controls'],initial=result['initial']))
    assert len(prefixes)==1
    for row in records_out:
        row['common_prefix_sha256']=next(iter(prefixes))
        row['diff']=row['success']-records_out[0]['success']
        row['extra_calls']=row['calls']-records_out[0]['calls']
        for r in records_out:
            if r['decision']==row['decision']:
                assert (r['physics'],r['commands'])==(row['physics'],row['commands'])
    return records_out

def ci(items):
    samples=np.random.default_rng(20261216).choice(items,size=(5000,len(items))).mean(axis=1)
    return dict(delta=mean(items),ci95=np.quantile(samples,[.025,.975]).tolist())

def main(dest):
    lock()
    assert read(ONLINE/'complete.json')['rollouts']==180
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=sum(list(pool.map(check,read(ONLINE/'plan.json')['scenes'])),[])
    assert len({r['initial'] for r in rows})==30
    earlier={json.loads(l)['initial'] for l in (ONLINE.parent/'audit/index.jsonl').read_text().splitlines()}
    assert len(earlier & {r['initial'] for r in rows})==0
    bygroup={g:[r for r in rows if r['group']==g] for g in GROUPS}
    ref_failed=sum(1-r['success'] for r in bygroup['reference'])
    totals={}
    for g,x in bygroup.items():
        changed=[r for r in x if r['selected']]
        saved=sum(r['diff']==1 for r in x)
        totals[g]=dict(n=len(x),success=sum(r['success'] for r in x),corrected=len(changed),
            changed_fail_to_success=saved,prevention_rate=saved/ref_failed if ref_failed else None,
            changed_success_to_fail=sum(r['diff']==-1 for r in x),unproductive_corrections=sum(r['diff']<=0 for r in changed),
            extra_calls=sum(r['extra_calls'] for r in x),mean_calls=mean(r['calls'] for r in x),mean_seconds=mean(r['seconds'] for r in x),
            mean_decision_seconds=mean(r['decision_seconds'] for r in x),mean_sim_seconds=mean(r['sim_seconds'] for r in x),
            teacher_minus_group=ci([a['success']-b['success'] for a,b in zip(bygroup['D'],x)]))
    result=dict(passed=True,rollouts=len(rows),distinct_scenes=30,matched_prefix_groups=30,original_failures=ref_failed,
        calls=sum(r['calls'] for r in rows),sim_seconds=sum(r['sim_seconds'] for r in rows),wall_seconds_sum=sum(r['seconds'] for r in rows),
        totals=totals)
    dest.mkdir(exist_ok=False)
    save(dest/'summary.json',result)
    with (dest/'trials.jsonl').open('x') as f:
        for r in rows:print(json.dumps(r),file=f)
    print([(g,v['success']) for g,v in totals.items()])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ONLINE/'audit')
    main(p.parse_args().out)
