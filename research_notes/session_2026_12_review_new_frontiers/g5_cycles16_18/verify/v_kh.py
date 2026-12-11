import numpy as np
from scipy.optimize import brentq
km=1.476625 # GM_sun/c^2 km
l=2.2017/km  # in Msun units
def has_h(M,a):
    r=np.linspace(1e-4,10*M+5,200001); m=M*r**3/(r**3+2*M*l**2)
    return np.min(r*r-2*m*r+(a*M)**2)<0
def mcrit(a):
    return brentq(lambda M: (1 if has_h(M,a) else -1), 0.5, 30, xtol=1e-6)
print('Mcrit(0) analytic',3*np.sqrt(3)/4*l)
for a in [0,0.5,0.88,0.9]: print(a, mcrit(a))
# Bekenstein identity at extremal: r+ = sqrt3 l, M=3sqrt3 l/4 -> r+/(2M)
print('r+/2M extremal', np.sqrt(3)*l/(2*3*np.sqrt(3)/4*l))
# Page plateau check: horizon radius of Hayward at M=1.9379 vs Schwarzschild 5 Msun
M=1.9379; f=lambda r: r**3+2*M*l**2-2*M*r**2
rs=np.roots([1,-2*M,0,2*M*l**2]); rp=max(rs.real[abs(rs.imag)<1e-9]); print('r+',rp,'(r+/rs5)^2',(rp/10)**2,'(l/rs5)^2',(l/10)**2)
print('--- spin scan')
for a in [0.7,0.8,0.9,0.95,0.98,0.99,0.998]: print(a, round(mcrit(a),3))
