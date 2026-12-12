import numpy as np, json
from scipy.integrate import solve_ivp
Om=0.315
def run(aini,drag,fric='correct',A=0.045):
    def rhs(a,y):
        E2=Om*a**-3+1-Om; oma=Om*a**-3/E2
        dlnH=-1.5*Om*a**-4/E2   # dlnH/da
        fr=(3/a+dlnH) if fric=='correct' else 2/a
        g={'none':0,'1-a':A*(1-a),'a':A*a}[drag]
        return [y[1],-(fr+g/a)*y[1]+1.5*oma/a**2*y[0]]
    s=solve_ivp(rhs,(aini,1),[aini,1.0],rtol=1e-10,atol=1e-14,dense_output=True)
    return s
out={}
for aini in (0.005,1e-3,1e-4):
    r=run(aini,'1-a').y[0,-1]/run(aini,'none').y[0,-1]
    r2=run(aini,'a').y[0,-1]/run(aini,'none').y[0,-1]
    out[f'ratio_A(1-a)_aini{aini}']=r; out[f'ratio_A*a_aini{aini}']=r2
r=run(0.005,'1-a','printed').y[0,-1]/run(0.005,'none','printed').y[0,-1]; out['ratio_printed_2/a']=r
# matter era index of printed eq (Om=1): p^2+p-1.5=0
out['printed_index_analytic']=(-1+7**0.5)/2
s1=run(0.005,'1-a'); s0=run(0.005,'none')
for z in (50,10,2,0): a=1/(1+z); out[f'ratio_z{z}']=float(s1.sol(a)[0]/s0.sol(a)[0])
out['S8']=0.836*out['ratio_A(1-a)_aini0.005']
json.dump(out,open('v35_s8_growth.json','w'),indent=1); print(json.dumps(out,indent=1))
