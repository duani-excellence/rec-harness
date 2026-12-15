"""Selected post-evaluation mechanisms. The report includes the full outcome matrix separately."""
from math import dist
from tower_lab import HERE,CFG,ORDER,read,records,save
from experiments import ARMS,PRO
from recoverability.native.long_horizon.score import _samples,_stack_layers

def diagnose(c,arm):
    root=HERE/'runs/test'/c/arm
    samples=records(root/'trajectories/trial/physics.jsonl.gz')
    native=_samples(CFG,samples)
    ending=read(root/'result.json')
    rows=[]
    for o,layer in zip(samples,native,strict=True):
        pts=[o['cubes'][k] for k in ORDER]
        rows.append(dict(time=o['sim_time'],radius_mm=[dist(x[:2],(.48,0))*1000 for x in pts],
            gap_mm=[dist(x[:2],y[:2])*1000 for x,y in zip(pts,pts[1:])],layers=_stack_layers(layer,CFG['goal']['stacks'],CFG)))
    milestone=ending['score']['metrics']['transfers']['tower_y']['placement_confirmed_at_s']
    post=[r for r in rows if milestone is not None and r['time']>=milestone]
    first_loss=next((r for r in post if not r['layers']['tower_y']),None)
    return dict(scene=c,arm=arm,score=ending['score']['success'],red_to_orange_order=ORDER,
                yellow_confirmed_at=milestone,first_yellow_loss=first_loss,terminal=rows[-1])
if __name__=='__main__':
    ids=['s05','s11','s25']
    result=[diagnose(c,arm) for c in ids for arm in ARMS]
    save(HERE/'evaluation/representative_cases.json',result)
    for r in result:
        print(r['scene'],r['arm'], r['score'],round(r['terminal']['radius_mm'][3],3),round(r['terminal']['gap_mm'][2],3),
              round(r['yellow_confirmed_at'] or 0,3), round((r['first_yellow_loss'] or {}).get('time',0),3))
