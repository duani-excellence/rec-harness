"""Describe intervention plans, outcome prevalence and (offline) decision disagreement."""
import json
from pathlib import Path
from collections import Counter
from math import hypot
from statistics import mean
from experiments import read,save,PRO,HERE
from itertools import combinations

def distribution(plans,examples):
    first=[next((k for k,r in enumerate(p,1) if any(r)),0) for p in plans]
    return dict(n=len(plans),count_first_stage=dict(Counter(first)),
           two_offsets=sum(sum(any(v) for v in p)==2 for p in plans),
           some_extra_height=sum(any(z for _,_,z in p) for p in plans),
           mean_peak_xy_mm=mean(max(hypot(x,y) for x,y,z in p) for p in plans),
           mean_peak_dz_mm=mean(max(z for x,y,z in p) for p in plans),
           observed_success=sum(e['y'] for e in examples))
def main():
    profile={}
    for label,filename in [('uniform','uniform.json'),('teacher','teacher_selection.json')]:
        pool=read(PRO/'candidate_pool.json')
        idx=read(PRO/filename)['indices' if label=='uniform' else 'result']
        examples=read(PRO/(label+'_examples.json'))
        plans=[pool[i] for i in idx]
        assert [e['intervention'] for e in examples]==plans
        profile[label]={str(n):distribution(plans[:n],examples[:n]) for n in [12,24,48]}
    a,b=read(PRO/'uniform.json')['indices'],read(PRO/'teacher_selection.json')['result']
    profile['overlap']={str(n):dict(plans=len(set(a[:n])&set(b[:n])),
                                   identical_layout_and_plan=sum(l==r for l,r in zip(a[:n],b[:n]))) for n in [12,24,48]}
    save(HERE/'evaluation/acquisition.json',profile)
    traces=read(HERE/'evaluation/per_scene.json')
    decisions={g:{r['scene']:r for r in traces if r['panel']=='single' and r['group']==g and r['budget']==n}
               for g,n in [('A',48),('B',48),('C',48),('D',48),('Human',0),('Heuristic',0)]}
    compare={}
    for a,b in combinations(decisions.keys(),2):
        left=decisions[a]
        right=decisions[b]
        delta={s:left[s]['choice_success']-right[s]['choice_success'] for s in left}
        compare[a+' vs '+b]=dict(wins=[s for s,v in delta.items() if v>0],
                                  losses=[s for s,v in delta.items() if v<0], ties=sum(v==0 for v in delta.values()))
    save(HERE/'evaluation/single_choice_comparison.json',compare)
if __name__=='__main__':main()
