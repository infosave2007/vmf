import numpy as np
GM=1.476625038; ell=2.2016728785467903; r=np.linspace(1e-3,4,40000)
def hl(M,a): lm=ell/(GM*M); return np.min(r*r-2*r**4/(r**3+2*lm**2)+a*a)>0
for M in (3,4.8,6,10,20):
    amin=next((a for a in np.linspace(0,0.999,1000) if hl(M,a)),None); print(f"M={M} Msun: horizonless (echo comb exists) only for a >= {amin}")
