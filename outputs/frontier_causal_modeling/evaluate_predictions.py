"""Join frozen blind predictions to independently executed, strictly rescored labels."""
from pathlib import Path
import json
from experiments import PRO,HERE,ARMS,read,save,split_lock,test_lock,digest,create_fork
from tower_lab import evaluate,CFG,records,sha
from analysis import analyze

def endpoints():
    labels={}
    for scene in read(PRO/'heldout.json'):
        key=scene['scene']
        rows={}
        common=set()
        for arm in ARMS:
            spec=create_fork(scene,arm)
            root=HERE/'runs'/spec['name']
            assert read(root/'spec.json')==spec
            row=read(root/'result.json')
            snap=read(root/f"before_{scene['cut']}.json")
            common.add(sha({k:v for k,v in snap.items() if k!='plan'}))
            physical=records(root/'trajectories/trial/physics.jsonl.gz')
            assert row['physics']==sha(physical)
            strict=evaluate(CFG,physical)
            assert strict==row['score']
            rows[arm]=dict(y=int(strict['success']),reason=strict['reason'],policy_stop=row['policy_stop'],
                endpoint_layers=strict['metrics']['subgoals_completed'],history_placements=strict['metrics']['physical_placement_count'],
                physical_steps=row['physical_steps'],actions=row['logical_calls'],path=spec['name'])
        assert len(common)==1
        ref=rows['ref']['y']
        labels[key]=dict(scores=rows,stratum=scene['stratum'],matched_snapshot=common.pop(),
            effects={arm:rows[arm]['y']-ref for arm in ARMS[1:]},
            interaction=rows['joint']['y']-rows['fix1']['y']-rows['fix2']['y']+ref)
    return labels

def processed(out):
    split_lock()
    test_lock()
    assert (PRO/'physically_complete.json').exists()
    freeze=read(PRO/'prediction_lock.json')
    assert freeze['inputs_sha']==digest(PRO/'inference_inputs.json')
    for f,s in freeze['files'].items():assert digest(HERE/'predictions'/f)==s
    out.mkdir(parents=True,exist_ok=False)
    labels=endpoints()
    save(out/'counterfactual_labels.json',labels)
    rows=[]
    for c in read(HERE/'predictions/costs.json'):
        g,n=c['group'],c['budget']
        predictions=read(HERE/'predictions'/f'{g}_{n:02}.json')
        for (scene,truth),pred in zip(labels.items(),predictions,strict=True):
            for j,arm in enumerate(ARMS):
                rows.append(dict(group=g,budget=n,scene=scene,stratum=truth['stratum'],arm=arm,
                                 y=truth['scores'][arm]['y'],p=pred['p'][j],effect=pred['effect'][j]))
    with (out/'scored.jsonl').open('x') as f:
        for r in rows:print(json.dumps(r,separators=(',',':')),file=f)
    print(analyze(rows,out))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=HERE/'evaluation')
    processed(p.parse_args().out)
