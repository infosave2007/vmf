"""Independent checks of F82/F85 headline numbers (Hayward / Kerr-Hayward, ell = 2.2017 km)."""
import numpy as np, math
from scipy.optimize import brentq, fsolve
rg = 1.476625  # km per Msun
ell = 2.2017/rg
# Hayward a=0
Mc = 3*math.sqrt(3)/4*ell; print("M_crit(a=0) =", Mc)
rs5 = 2*5.0
print("S_rem/S0 at M_crit       =", (math.sqrt(3)*ell/rs5)**2, " (F82 plateau 0.0693 at final M=1.9379)")
# r+ at 1.9379
M=1.9378860831804787
f=lambda r: r**3-2*M*r*r+2*ell**2*M
rp=brentq(f,(4*ell**2*M)**(1/3),2.05*M); print("S_BH(1.9379)/S0 =", (rp/rs5)**2)
print("S_baby/S0 = (ell/r_s)^2 =", (ell/rs5)**2, " (F82: 0.0222)")
print("S_BH/S_Bek at M_crit = r+/(2M) =", math.sqrt(3)*ell/(2*Mc), "; S_dS(ell)/S_BH =", ell**2/(3*ell**2))
# Kerr-Hayward extremal mass at a*=0.9 : Delta = r^2 - 2 M r^4/(r^3+2 l^2 M) + a^2
def eqs(v,a_s):
    M,r=v; a=a_s*M
    D=r*r-2*M*r**4/(r**3+2*ell**2*M)+a*a
    h=1e-7*max(r,1); Dp=((r+h)**2-2*M*(r+h)**4/((r+h)**3+2*ell**2*M)-(r-h)**2+2*M*(r-h)**4/((r-h)**3+2*ell**2*M))/(2*h)
    return [D,Dp]
for a_s in (0.0001,0.5,0.9):
    sol=fsolve(eqs,[Mc*2 if a_s>0.5 else Mc, math.sqrt(3)*ell],args=(a_s,),full_output=True)
    print(f"a*={a_s}: M_crit={sol[0][0]:.4f} Msun, r_ext={sol[0][1]*rg:.3f} km, ok={sol[2]==1}")
