"""Own loader for HEPData Fig.3 JSON; featureless thermal baseline M^1.5 exp(-M/T) with free norm and T; compare with stored f91 chi2."""
import json, math, numpy as np
from scipy.optimize import minimize_scalar
raw=json.load(open('/home/user/vmf/verification/data/hepdata_hades_ins1758156_fig3_excess.json'))
rows=[]
for r in raw['values']:
    m=float(r['x'][0]['value'])*1000; y=r['y'][0]; v=float(y['value']); st=sy=0
    for e in y.get('errors',[]):
        l=str(e.get('label','')).lower(); s=float(e['symerror'])
        if 'syst' in l: sy=s
        else: st=math.hypot(st,s)
    rows.append((m,v,st,sy))
rows=np.array(rows); print('rows',len(rows),'doi',raw.get('doi'),'desc',raw.get('description'))
def fit(sel,err):
    m,y,e=rows[sel,0],rows[sel,1],err[sel]
    def chi(T):
        s=m**1.5*np.exp(-m/T); A=np.sum(y*s/e**2)/np.sum(s*s/e**2); return np.sum(((A*s-y)/e)**2)
    r=minimize_scalar(chi,bounds=(30,200),method='bounded'); return r.fun,r.x,int(sel.sum())
tot=np.hypot(rows[:,2],rows[:,3])
s20=(rows[:,0]>=220)&(rows[:,0]<=980); s23=(rows[:,0]>=130)&(rows[:,0]<=980)
out={'thermal_20_total':fit(s20,tot),'thermal_20_stat':fit(s20,rows[:,2]),'thermal_23_total':fit(s23,tot)}
st=json.load(open('/home/user/vmf/verification/nvg_frontier91_hades_hepdata_acceptance_chi2_audit_results.json'))
pa=st['part_a_hepdata_fig3_confrontation']
out['stored_keys']=list(pa.keys())
for k,v in pa.items():
    if isinstance(v,dict) and 'NVG_ArchA' in v: out['stored_'+k]={mm:({kk:vv for kk,vv in d.items() if 'chi2' in kk} if isinstance(d,dict) else d) for mm,d in v.items()}
print(json.dumps(out,indent=1)); json.dump(out,open('v34_hades.json','w'),indent=1)
