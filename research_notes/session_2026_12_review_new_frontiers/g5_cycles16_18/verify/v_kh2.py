import numpy as np
from scipy.optimize import brentq
km=1.476625; l=2.2017/km
def dmin(M,a):
    r=np.geomspace(1e-3,10*M+5,400001); m=M*r**3/(r**3+2*M*l**2); return np.min(r*r-2*m*r+(a*M)**2)
def mcrit(a): return brentq(lambda M: dmin(M,a), 0.5, 500, xtol=1e-6)
for a in [0.92,0.97,0.975,0.98,0.985,0.99,0.995,0.9985]: print(a, round(mcrit(a),2))
# a_max for given M
for M,name in [(12.4,'GRS1915 (a>0.98)'),(21.2,'CygX-1 (a>0.9985)'),(10.9,'LMC X-1 (a~0.92)'),(6.3,'GRO J1655 (a~0.7)')]:
    amax=brentq(lambda a: dmin(M,a),0.0,0.99999); print(name,M,'a*_max=',round(amax,4))
