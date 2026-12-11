"""Horizonless Hayward (M<M_crit): light rings and round-trip (echo) delay, units ell=1, G=c=1."""
import numpy as np, math
from scipy.integrate import quad
from scipy.optimize import brentq
ELL_KM=2.201672755768569; MSUN_KM=1.4766250  # GM_sun/c^2 km
def f(r,M): return 1-2*M*r**2/(r**3+2*M)
Mc=3*math.sqrt(3)/4
def dh(r,M):
    D=r**3+2*M
    # h=f/r^2 = 1/r^2 - 2M/D ; dh/dr = -2/r^3 + 6 M r^2/D^2
    return -2/r**3+6*M*r**2/D**2
def lightrings(M):
    r=np.linspace(1e-2,20,400001); d=dh(r,M)
    idx=np.where(np.diff(np.sign(d))!=0)[0]
    return [brentq(dh,r[i],r[i+1],args=(M,)) for i in idx]
# find M_LR: smallest M with light rings
lo,hi=0.5,Mc*0.99999
for _ in range(60):
    mid=(lo+hi)/2
    if len(lightrings(mid))>=2: hi=mid
    else: lo=mid
print("M_LR/ell=",hi,"M_LR/M_crit=",hi/Mc,"M_LR Msun(ell=2.20km)=",hi*ELL_KM/MSUN_KM)
for frac in (0.95,0.99,0.999,0.9999):
    M=Mc*frac; lr=lightrings(M); rout=max(lr)
    T=2*quad(lambda r:1/f(r,M),0,rout,limit=500,points=[2/3*2*M])[0]   # ell units
    fmin=min(f(np.linspace(1e-3,rout,200001),M))
    t_s=T*ELL_KM*1e3/299792458.0
    print(f"M/Mc={frac}: M={M*ELL_KM/MSUN_KM:.4f} Msun, LRs={np.round(lr,3)}, f_min={fmin:.2e}, echo dt={T:.1f} ell = {t_s*1e3:.3f} ms, comb {1/t_s:.0f} Hz")
