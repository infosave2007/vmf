import json, sys, math
from pathlib import Path
repo=Path('/home/user/vmf/verification'); cp=Path(sys.argv[1])
def flat(o,p=''):
    if isinstance(o,dict):
        for k,v in o.items(): yield from flat(v,p+'/'+str(k))
    elif isinstance(o,list):
        for i,v in enumerate(o): yield from flat(v,p+f'[{i}]')
    else: yield p,o
for n in range(80,97):
    f=list(repo.glob(f'nvg_frontier{n}_*_results.json'))[0]
    a=dict(flat(json.load(open(f)))); b=dict(flat(json.load(open(cp/f.name))))
    worst=[];
    for k,v in a.items():
        if k not in b: worst.append((math.inf,k,v,None)); continue
        w=b[k]
        if isinstance(v,(int,float)) and not isinstance(v,bool) and isinstance(w,(int,float)):
            r=abs(v-w)/max(abs(v),1e-300) if v!=w else 0
            if r>1e-6: worst.append((r,k,v,w))
        elif v!=w and 'sha256' not in k: worst.append((-1,k,v,w))
    worst.sort(key=lambda x:-x[0] if x[0]!=-1 else 0)
    print(f'F{n}: {len(worst)} differing leaves of {len(a)}')
    for x in worst[:4]: print('   ',str(x)[:220])
