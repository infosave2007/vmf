"""Verifier 6.7: own horizon-existence threshold a_max(M) for Kerr-Hayward (Delta = r^2 - 2 m(r) r + a^2, m = r^3/(r^3+2 l^2))
and standard Kerr efficiency eta(a) for the 'eta-matched' column. No package code executed."""
import json, math, numpy as np
from scipy.optimize import minimize_scalar, brentq
GM=1.476625038; ELL=2.201673
def amax(M):
    l2=(ELL/(GM*M))**2
    F=lambda r: -(2*r*r**3/(r**3+2*l2)-r*r)
    r=minimize_scalar(F,bounds=(0.05,2.5),method="bounded",options=dict(xatol=1e-12))
    return math.sqrt(max(-r.fun,0.0))
def kerr_eta(a):
    z1=1+(1-a*a)**(1/3)*((1+a)**(1/3)+(1-a)**(1/3)); z2=math.sqrt(3*a*a+z1*z1)
    r=3+z2-math.sqrt((3-z1)*(3+z1+2*z2))
    E=(r**1.5-2*r**0.5+a)/(r**0.75*math.sqrt(r**1.5-3*r**0.5+2*a))
    return 1-E
readme_eta={2.0:0.06950,3.0:0.11759,5.0:0.18790,6.0:0.21924,10.0:0.32221}
out=[]
for M in (2.0,3.0,5.0,6.0,10.0):
    a_eq=brentq(lambda a:kerr_eta(a)-readme_eta[M],0,0.999999)
    out.append(dict(M=M,a_max_horizon=amax(M),kerr_spin_with_readme_eta=a_eq)); print(out[-1])
json.dump(out,open("v67_regbh.json","w"),indent=1)
