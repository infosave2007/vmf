"""Verifier: onset of |chi| = K_max for M = 2 (threshold sensitivity check of builder's 1.85 km vs verifier's 1.11 km)."""
import numpy as np, json, sys
sys.argv=['x']
import importlib.util
spec = importlib.util.spec_from_file_location('v2', 'v2_ks_lagrangian.py')
src = open('v2_ks_lagrangian.py').read().split("out = {'psi_dot_symbolic'")[0]
exec(src)
from scipy.integrate import solve_ivp
res={}
for M in [2.0,10.0]:
    rs=2.95325*M; r0=0.75*rs; a0=np.sqrt(rs/r0-1); Ha0=rs/(2*r0**2*a0); Hb0=-a0/r0
    ev=lambda t,y: np.exp(y[1])-0.5; ev.terminal=True
    sol=solve_ivp(rhs,[0,100],[np.log(a0),np.log(r0),Ha0,Hb0,0.0],method='DOP853',rtol=1e-11,atol=1e-13,events=ev,dense_output=True)
    tt=np.linspace(0,sol.t[-1],200001); Y=sol.sol(tt); s=np.abs(np.sin(Y[4])); b=np.exp(Y[1])
    # GR expectation: |chi| = K at (ell^2 rs)^(1/3) for r<<rs
    out={}
    for thr in [0.9,0.99,0.999,0.9999]:
        i=np.argmax(s>thr); out[f'b_first_s>{thr}']=float(b[i]) if s.max()>thr else None
    # local maxima of s before b=1
    out['max_s_for_b>1.5']=float(s[b>1.5].max())
    res[M]=out
print(json.dumps(res,indent=1)); json.dump(res,open('v2b_onset.json','w'),indent=1)
