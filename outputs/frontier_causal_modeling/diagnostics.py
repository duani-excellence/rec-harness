"""Secondary, frozen verification of teacher-measured physical quantities. No fitting after unsealing."""
from math import dist
from pathlib import Path
from statistics import mean
import argparse
from experiments import HERE,PRO,read,save,ARMS,create_fork,sha,forecast_input,digest,locked
from predict import launch
from tower_lab import ORDER,records
from protocol_builder import plan,case

def factorial():
    result=[]
    for i,(stage,axis) in enumerate([(2,(12,0)),(2,(0,-12)),(4,(-12,0)),(4,(0,12))]):
        for xy,h in ((0,0),(1,0),(0,1),(1,1)):
            name=f'height/h{i}_{xy}{h}'
            offset=(axis[0]*xy,axis[1]*xy,20*h)
            s=case(name,15000+i,plan({stage:offset}))
            s.update(cut=stage,xy=xy,height=h,block=i)
            if xy or h:s.update(parent=f'height/h{i}_00',fork=stage)
            result.append(s)
    return result

def enroll():
    save(PRO/'diagnostics.json',dict(
          scope='Registered after teacher proposal and before evaluation. Never fit on these 4x4 outcomes. Hold out from the 2x2 budget.',
          height=factorial(),
          height_contrast='Extra dz=20 versus 0 mm, at nominal XY and 12mm lateral. Four joint blocks (two earlier and two later; varying direction). Estimate paired binary contrasts by block and difference of contrasts; descriptive only.',
          geometry='Use D at 48 trained examples plus initial 12. Frozen internal channels median[5] terminal maximum adjacent Euclidean XY and [7] maximum radius (mm); compare to observed values on structurally intact arms at end. Report conditional coverage. Also check modeled survival on all arms vs final presence of all five supports. Diagnostic proxy only.',
          residual='For each observed, newly placed layer still supported immediately after placement in unperturbed joint arms, measure mean signed position minus target by layer. Compare with offsets from the teacher text. This is a descriptive check, not an identification of contact mechanics.'))
def predict_internal():
    cfg=read(PRO/'diagnostics.json')
    assert cfg['height']==factorial()
    inputs=read(PRO/'inference_inputs.json')
    train=read(HERE/'teacher/observations.json')+read(PRO/'teacher_examples.json')
    output=launch(dict(mode='diagnostic',training_data=train,candidates=inputs))
    primary=read(HERE/'predictions/D_48.json')
    assert len(output['result'])==30
    for a,b in zip(output['result'],primary,strict=True):
        assert len(a)==4
        assert all(abs(u['p']-v)<1.e-7 for u,v in zip(a,b['p'],strict=True))
    save(PRO/'mechanism_forecasts.json',output)

def outcomes():
    out=HERE/'evaluation'
    table=[]
    for c in factorial():
        result=read(HERE/'runs'/c['name']/'result.json')
        table.append(dict(block=c['block'],arm=str(c['xy'])+str(c['height']),layer=c['cut'],seed=c['seed'],
                          xyz_mm=c['plan'][c['cut']-1],y=int(result['score']['success']),
                          layers=result['score']['metrics']['subgoals_completed'],name=c['name']))
    contrasts=[]
    for i in range(4):
        x={r['arm']:r['y'] for r in table if r['block']==i}
        contrasts.append(dict(block=i,center=x['01']-x['00'],offset=x['11']-x['10'],
                              interaction=x['11']-x['10']-x['01']+x['00']))
    save(out/'height.json',dict(trials=table,contrasts=contrasts))
    expected=set(zip(ORDER,ORDER[1:]))
    records_out=[]
    residuals={i:[] for i in range(1,7)}
    for c,preds in zip(read(PRO/'heldout.json'),read(PRO/'mechanism_forecasts.json')['result'],strict=True):
        for arm,pred in zip(ARMS,preds,strict=True):
            spec=create_fork(c,arm)
            root=HERE/'runs'/spec['name']
            history=records(root/'trajectories/trial/physics.jsonl.gz')
            row=read(root/'result.json')
            last=history[-1]
            p=[last['cubes'][key][:2] for key in ORDER]
            edges=set(map(tuple,last['contacts']['supports']))
            intact=expected<=edges
            dr=max(dist(a,b) for a,b in zip(p,p[1:]))*1000
            rr=max(dist(a,[0.48,0]) for a in p)*1000
            features=pred['features_median']
            records_out.append(dict(name=c['scene'],arm=arm,intact=intact,success=row['score']['success'],
                adjacent_mm=dr,radius_mm=rr,predicted_adjacent_mm=features[5],predicted_radius_mm=features[7],
                survival=pred['survival'],finish=pred['finish'],p=pred['p']))
            if arm=='joint':
                for k in range(1,row['stage']+1):
                    sample=last
                    if k<row['stage']:
                        base=root if k+1>=c['cut'] else HERE/'runs'/c['name']
                        n=read(base/f'before_{k+1}.json')['history_len']
                        sample=history[n-1]
                    if k>1 and [ORDER[k-2],ORDER[k-1]] not in sample['contacts']['supports']:continue
                    x,y,_=sample['cubes'][ORDER[k-1]]
                    residuals[k].append([(x-.48)*1000,y*1000])
    kept=[r for r in records_out if r['intact']]
    decomp=dict(n=len(records_out),intact=len(kept),intact_but_failed=sum(not r['success'] for r in kept),
                survival_brier=mean((r['survival']-r['intact'])**2 for r in records_out),
                adjacent_mae_mm=mean(abs(r['predicted_adjacent_mm']-r['adjacent_mm']) for r in kept),
                radius_mae_mm=mean(abs(r['predicted_radius_mm']-r['radius_mm']) for r in kept),
                nominal_residual={k:dict(n=len(v),xy_mean_mm=list(map(mean,zip(*v)))) for k,v in residuals.items()})
    save(out/'mechanisms.json',dict(summary=decomp,physical_rows=records_out))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['enroll','predict','score'])
    a=p.parse_args()
    dict(enroll=enroll,predict=predict_internal,score=outcomes)[a.action]()
