from tower_lab import HERE,save,run,batch,read
if __name__=='__main__':
    specs=[{}, {2:[7,0,0]}, {2:[12,0,0]}, {2:[17,0,0]}, {2:[0,-15,0]}, {4:[12,0,0]}, {5:[-18,0,0]}, {4:[0,0,20]}, {3:[9,0,0],4:[-9,0,0]}, {3:[9,0,0]}, {4:[-9,0,0]}, {2:[9,0,10],5:[-7,5,15]}]
    cases=[dict(name=f'pilot/p{i:02}',seed=11031,plan=[s.get(k,[0,0,0]) for k in range(1,7)]) for i,s in enumerate(specs)]
    save(HERE/'protocol/pilot.json',cases)
    base=run(cases[0])
    branches=[dict(c,parent=cases[0]['name'],fork=next(j for j,x in enumerate(c['plan'],1) if any(x))) for c in cases[1:]]
    for i in (1,2,3,4,5,6):
        branches.append(dict(cases[0],name=f'pilot/replay{i}',parent=cases[0]['name'],fork=i))
    save(HERE/'protocol/pilot_branches.json',branches)
    batch(branches,5)
