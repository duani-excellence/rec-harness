"""Regression tests for the physical split, effect controls and immutable projections."""
from copy import deepcopy
from tower_lab import HERE,read,sha,records
from experiments import PRO,candidates,training_jobs
from features import example

def test_test_scenes_are_disjoint():
    held=read(PRO/'heldout.json')
    dev={c['seed'] for c in read(PRO/'initial.json')+training_jobs('uniform')}
    assert len({r['seed'] for r in held})==30
    assert not dev & {r['seed'] for r in held}
    for c in held:
        a,b=[k-1 for k in c['stages']]
        assert a==c['cut']-1 and a<b
        ref,x,y,both=candidates(c)
        for arm,changed in [(x,[a]),(y,[b]),(both,[a,b])]:
            assert [i for i in range(6) if ref[i]!=arm[i]]==changed
            assert all(not any(arm[k]) for k in changed)

def test_trajectory_projection_and_exclusions():
    frames=read(HERE/'teacher/observations.json')
    assert len(frames)==12
    assert {s['y'] for s in frames}=={0,1}
    for x,c in zip(frames,read(PRO/'initial.json'),strict=True):
        assert set(x)=={'state','trajectory','intervention','y'}
        assert set(x['state'])=={'k','t','p','q','v','w','table','fingers','supports','tcp','width'}
        assert x['state']['t']<x['trajectory'][0]['t']
        assert x==example(c)

def test_paired_replay_and_interaction():
    def load(name):return read(HERE/'runs/pilot'/name/'result.json')
    master=load('p00')
    for stage in range(1,7):
        r=load('replay'+str(stage))
        assert r['restore_exact']
        assert (r['physics'],r['controls'],r['score'])==(master['physics'],master['controls'],master['score'])
    assert [load(k)['score']['success'] for k in ['p00','p09','p10','p08']]==[True,True,True,False]
