import sys, math, numpy as np
sys.path.insert(0,'/home/user/vmf/verification'); sys.dont_write_bytecode=True
import nvg_frontier70_induced_gravity_g_eff_w_audit as m
from scipy.interpolate import CubicSpline
env=m.env; b2=m.b2; f40=m.f40
orig=env.FIXED_J_MEV; env.FIXED_J_MEV=31.5
p=env.calibrate_envelope_point(0.16,0.62,48.0,zeta_rmf=0.0165); env.FIXED_J_MEV=orig
xs=np.logspace(math.log10(0.1),math.log10(11.0),180)
rows=[b2.solve_beta_point(p,float(x*0.16)) for x in xs]
ns=np.array([r["n_fm3"] for r in rows]); eps=np.array([r["eps_MeV_fm3"] for r in rows]); P=np.array([r["P_MeV_fm3"] for r in rows])
Mo=np.array([r["M_eff_over_M_N"] for r in rows])
Pm=f40._match_sly_eps(P,eps,ns); eos=f40.MergedSLyEOS(P,eps,ns,Pm)
i=len(P)-1
while i>0 and P[i-1]<P[i] and P[i-1]>0: i-=1
spl=CubicSpline(np.log(P[i:]),Mo[i:])
print("p_max",eos.p_max, "grid top",min(eos.p_max*0.92,950))
for f in [0.0,0.1]:
  for pc in np.geomspace(300,min(eos.p_max*0.99,3000),10):
    M,R,g,r=m._solve_tov_field_g_eff(eos,spl,float(pc),f); print(f, round(pc,1), round(M,4), round(R,3))
