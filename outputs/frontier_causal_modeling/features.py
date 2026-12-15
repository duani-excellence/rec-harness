"""Project records onto a fixed, anonymous SI measurement schema. No evaluator imports."""
from pathlib import Path
from functools import lru_cache
import json
import gzip

ROOT=Path(__file__).resolve().parent
OBJECTS=['tower_r','tower_g','tower_b','tower_y','tower_p','tower_o']

def vector(xs):
    return [round(float(v),6) for v in xs]

def frame(s,k):
    objects=[s['objects'][n] for n in OBJECTS]
    return dict(k=k,t=round(s['sim_time'],5),p=[vector(o['position']) for o in objects],
        q=[vector(o['quaternion_wxyz']) for o in objects],v=[vector(o['linvel']) for o in objects],
        w=[vector(o['angvel']) for o in objects],table=[int(o['table_contact']) for o in objects],
        fingers=[list(map(int,o['finger_contacts'])) for o in objects],
        supports=[[OBJECTS.index(a)+1,OBJECTS.index(b)+1] for a,b in s['contacts']['supports']],
        tcp=vector(s['tcp_xyz']),width=round(s['gripper_width'],6))

def get(p):
    return json.loads(p.read_bytes())

def example(case):
    root=ROOT/'runs'/case['name']
    result=get(root/'result.json')
    cut=case['cut']
    with gzip.open(root/'trajectories/trial/physics.jsonl.gz','rt') as f:
        h=[json.loads(line) for line in f]
    def before(k):
        return h[get(root/f'before_{k}.json')['history_len']-1]
    xs=[frame(before(k+1),k) for k in range(cut,result['stage'])]
    xs.append(frame(h[-1],result['stage']))
    return dict(state=frame(before(cut),cut),intervention=case['plan'],trajectory=xs,y=int(result['score']['success']))

if __name__=='__main__':
    assert len(get(ROOT/'protocol/gate0.json')['exact_replays'])==6
    examples=[example(c) for c in get(ROOT/'protocol/initial.json')]
    assert len(examples)==12
    with (ROOT/'teacher/observations.json').open('x') as f:
        json.dump(examples,f,separators=(',',':'),allow_nan=False)
