"""Verifier: C3/C6/C7 numbers recomputed in CGS from scratch (independent of builder constants)."""
import numpy as np, json
from scipy.integrate import solve_ivp, quad
G=6.67430e-8; c=2.99792458e10; hbarc_MeVfm=197.3269804; Msun=1.98892e33
lam=1.05; W0=859.0
rho_MeV4=lam*W0**4/4
MeV_per_fm3=rho_MeV4/hbarc_MeVfm**3
erg_cm3=MeV_per_fm3*1.602176634e-6*1e39
rho_g=erg_cm3/c**2
ell=np.sqrt(3*c**2/(8*np.pi*G*rho_g))/1e5
Kmax=1.5/ell
out={'rho_c_MeV4':rho_MeV4,'rho_c_g_cm3':rho_g,'ell_km':ell,'Kmax_per_km':Kmax}
rs=lambda M: 2*G*M*Msun/c**2/1e5
# s^2 along E=1 congruence: theta=(3/2)sqrt(rs/r^3) (check by finite differences of PG velocity v=-sqrt(rs/r)) 
r=7e5; h=1e-3; v=lambda r: -np.sqrt(rs(1)/r)
theta=(1/r**2)*((r+h)**2*v(r+h)-(r-h)**2*v(r-h))/(2*h)
out['theta_PG_check_ratio']=theta/(-1.5*np.sqrt(rs(1)/r**3))
s2=lambda r,M: (1.5*np.sqrt(rs(M)/r**3)/Kmax)**2
# halo mass from rho_f = rho_c/2 (s^2/2 - 1 + sqrt(1-s^2)) integrated outside r, as delta r_s / r_s
def drs(r,M):
    f=lambda rr: (3/ell**2)*0.5*(s2(rr,M)/2-1+np.sqrt(1-s2(rr,M)))*rr**2
    return abs(quad(f,r,np.inf,limit=200)[0])/rs(M)
Rsun=6.957e5; AU=1.496e8; Rmerc=5.79e7; Rearth=6371.0
out['s2_Rsun']=s2(Rsun,1); out['drs_over_rs_Rsun']=drs(Rsun,1)
out['Cassini_margin_on_s2']=2.3e-5/s2(Rsun,1)
out['s2_Mercury']=s2(Rmerc,1); out['s2_1AU_sun']=s2(AU,1); out['s2_Earth_surface']=s2(Rearth,3.003e-6)
for M in [10,100,4.3e6,6.5e9]:
    out[f'drs_over_rs_lightring_{M:g}']=drs(1.5*rs(M),M)
out['M_min_s<1_horizon_Msun']=ell**2/rs(1)**2*1.0  # s^2=ell^2/rs^2 at r=rs -> M=ell/rs(1)
out['M_min_s<1_horizon_Msun']=ell/rs(1)
# Sun centre: Lane-Emden n=3
def le(xi,y): return [y[1], -y[0]**3-2*y[1]/xi]
ev=lambda xi,y:y[0]; ev.terminal=True
x0=1e-6; sol=solve_ivp(le,[x0,20],[1-x0**2/6,-x0/3],events=ev,rtol=1e-12,atol=1e-14)
xi1=sol.t_events[0][0]; dth=-sol.y_events[0][0][1]
Phic=-(1+1/(xi1*dth))*0.5*rs(1)/Rsun
u=np.sqrt(np.exp(-2*Phic)-1)
out['Sun_Phi_c_over_c2']=Phic; out['Sun_r_limit_m']=2*u/Kmax*1e3
# energy in limiting ball at rho_f=-rho_c/4
for name,rl in [('Sun',2*u/Kmax),('NS_ePhi0.62',2*np.sqrt(1/0.62**2-1)/Kmax)]:
    m=4/3*np.pi*(rl*1e5)**3*rho_g/4
    out[f'{name}_ball_|mass|_Msun']=m/Msun; out[f'{name}_ball_GM/rc2']=G*m/(rl*1e5*c**2)
# BBN
rho1=np.pi**2/30*10.75
out['x_BBN']=rho1/rho_MeV4; out['dH_over_H_BBN']=rho1/rho_MeV4/2
# today: rho_crit = 3H0^2/(8piG), H0=67.4
H0=67.4e5/3.0857e24; rhocrit=3*H0**2/(8*np.pi*G)
x0=rhocrit/rho_g; out['x_today']=x0; out['cs2_today']=-2*x0/3
out['efold_time_k=1/fm_s']=1/(np.sqrt(2*x0/3)*c*1e13)
out['rate_over_H_cutoff_Kmax']=np.sqrt(1.5)
out['infall_growth_index']=np.sqrt(1.5)/2; out['efolds_1Mpc_to_Rsun']=np.sqrt(1.5)/2*np.log(3.0857e19/Rsun)
print(json.dumps(out,indent=1)); json.dump(out,open('v3_numbers.json','w'),indent=1)
