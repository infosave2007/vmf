"""Verifier 5.2: rho pole from own algebraic solve of the omega/rho mean-field equations
(thermal_response_bridge.py:509-510) at fixed baryon density. No thermal solver: W bracketed in [0.85,1.0] W0."""
import json, math
from scipy.optimize import brentq
p=dict(W0=859.0,m_rho=775.3,hbar_c=197.3269804,q_phi=0.911059371362049,g_omega=12.207573350244255,
       g_rho=9.965540120602624,zeta_g=88.64685752272753,Lambda_v=0.0360073772712234,n0=0.16)
cLV=2*p["Lambda_v"]*p["g_omega"]**2*p["g_rho"]**2
zA=p["zeta_g"]*p["q_phi"]**4
def pole(nr, wfrac, delta=0.20):
    B=nr*p["n0"]*p["hbar_c"]**3; D=delta*B
    def f(A0):
        rho0=-0.5*p["g_rho"]*D/(p["m_rho"]**2+cLV*A0*A0)
        return ((p["q_phi"]*wfrac*p["W0"])**2+zA*A0*A0+cLV*rho0*rho0)*A0-p["g_omega"]*B
    A0=brentq(f,0,1e4)
    return A0, math.sqrt(p["m_rho"]**2+cLV*A0*A0)
out={"c_LV":cLV,"sqrt_c_LV":math.sqrt(cLV),"rows":[]}
for nr in (0.35,0.5,1.0,1.5,2.0,2.5,2.8,3.0,4.0):
    lo=pole(nr,1.0); hi=pole(nr,0.85)
    out["rows"].append(dict(n_over_n0=nr,A0_W1=lo[0],m_rho_eff_W1=lo[1],A0_W085=hi[0],m_rho_eff_W085=hi[1]))
    print(nr, [round(x,1) for x in lo+hi])
# HADES trajectory steps
import numpy as np
t=np.linspace(1,11,16); fr=(t-1)/10
nr=2.8*np.power(0.35/2.8,np.power(fr,1.15))
m=[pole(float(x),1.0)[1] for x in nr]
out["traj_n_ratio"]=[float(x) for x in nr]; out["traj_m_rho_eff_W1"]=m
out["steps_above_950"]=int(sum(1 for x in m if x>950)); print("steps>950:",out["steps_above_950"],[round(x) for x in m])
json.dump(out,open("v52_rho_pole.json","w"),indent=1)
