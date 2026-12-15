"""Outcome-blind, deterministic split, intervention list and validation gates."""
from tower_lab import HERE, CFG, save, read, sha
from itertools import combinations
from random import Random
from datetime import datetime, timezone

R=HERE/'protocol'
def plan(changes):
    return [list(changes.get(i,(0,0,0))) for i in range(1,7)]
def case(name,seed,p):
    return dict(name=name,seed=seed,plan=p,cut=next((j for j,x in enumerate(p,1) if any(x)),2))

def main():
    base=read(HERE/'runs/pilot/p00/result.json')
    matches=[]
    for i in range(1,7):
        r=read(HERE/f'runs/pilot/replay{i}/result.json')
        assert r['restore_exact'] and all(r[k]==base[k] for k in ('controls','physics','score','samples'))
        matches.append(dict(i=i,physical_sha256=r['physics'],call_sha256=r['controls'],samples=r['samples'],matched=True))
    save(R/'gate0.json',dict(exact_replays=matches,original_task_hash=sha(CFG)))
    initial=[{}, {2:(7,0,0)}, {2:(16,0,0)}, {3:(0,0,20)}, {4:(-12,0,0)},
             {5:(0,-17,0)}, {3:(9,0,0),4:(-9,0,0)}, {3:(9,0,0)}, {4:(-9,0,0)},
             {2:(0,11,10),5:(0,-7,15)}, {2:(0,-14,0)}, {4:(0,7,5),5:(0,9,0)}]
    save(R/'initial.json',[case('initial/i%02d'%i,12000+i,plan(c)) for i,c in enumerate(initial)])
    pool=[]
    rng=Random(614032)
    def delta():
        x,y=rng.choice([(1,0),(0,1),(-1,0),(0,-1)])
        m=rng.choice([5,7,9,11,12,14,16,17])
        return (x*m,y*m,rng.choice([0,0,0,5,10,15,20]))
    while len(pool)<240:
        k,l=rng.sample([2,3,4,5],2)
        c={k:delta()}
        if rng.random()<0.7:
            c[l]=delta()
        proposal=plan(c)
        if proposal not in pool and c not in initial:
            pool.append(proposal)
    save(R/'candidate_pool.json',pool)
    uniform=rng.sample(range(len(pool)),48)
    save(R/'uniform.json',dict(indices=uniform,extra_layout_seeds=list(range(13000,13048))))
    # All four options share a common, unperturbed factual decision frame.
    test=[]
    for group in ['magnitude','late_stage','combination']:
        for index in range(10):
            i=len(test)
            a,b=sorted(rng.sample([2,3,4,5],2))
            if group=='late_stage':
                b=6
            if group=='magnitude':
                first,second=[rng.choice([6,8,10,13,15]) for _ in range(2)]
                x=rng.choice([-1,1])
                dx=(first*x,0,rng.choice([0,8,13]))
                dy=((second if index%2 else -second)*x,0,rng.choice([0,8,13]))
            elif group=='late_stage':
                dx,dy=delta(),delta()
            else:
                a=rng.choice([2,3,4])
                b=a+1
                sign=rng.choice([-1,1])
                dx=(rng.choice([5,7,9,11])*sign,rng.choice([-7,5,9]),rng.choice([0,10]))
                dy=(rng.choice([-9,-5,5,7])*sign,rng.choice([-11,-7,5]),rng.choice([0,5,15]))
            row=case(f'test/s{i:02}/ref',14000+i,plan({a:dx,b:dy}))
            test.append(dict(**row,scene=f's{i:02}',stratum=group,stages=[a,b]))
    assert len({t['seed'] for t in test})==30
    save(R/'heldout.json',test)
    save(R/'criteria.json',dict(date=datetime.now(timezone.utc).isoformat(),
        protocol='One endpoint forecast at the last shared state before first changed transfer. All 4 options available before execution: maintain plan, restore first deviation to nominal, restore second, or restore both. Same fixed feedback policy for remaining stages. Do not condition on reaching a later stage.',
        training='12 distinct initial layouts; two orderings of 240 plans, at each rank same new seed in both designs; at most 48 new physical trials per design. Include all outcomes. Uniform without replacement. No adaptive label feedback into teacher. Forecast labels are strict 0/1.',
        primary='Compare per-scene all-arm Brier and effect MAE on two single corrections. Joint effect and regret, signed interaction and best-hit secondary. Learning curve 12/24/48. Tie-aware. Full budget primary, identical set of 30 scenes. Seed is cluster.',
        p3='Only advance if at budget 48, D improves BOTH Brier vs A and single-fix effect MAE vs A with both 95% scene-bootstrap paired CIs strictly better and lower single-fix regret vs direct error, with at least 5 uniquely discriminating cases. An independent online set would be necessary. Retrospective oracle branching alone is never online recovery.',
        hypothesis='H1 teacher proposes falsifiable relationships consistent with controlled held-out effects. H2 architecture x acquisition alters learning at fixed physics budget. H3 offline effect prediction versus fixed baselines, not validated deployment.',
        groups='A and B use same conventional learner. C and D are unmodified teacher code. A/C share uniform. B/D share teacher schedule. Human/heuristic see identical inputs. Model evaluation is offline and label-blind. Holdout intervention payload and seeded truth withheld until frozen.'))
if __name__=='__main__':main()
