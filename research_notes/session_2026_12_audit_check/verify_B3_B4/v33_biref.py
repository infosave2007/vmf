"""Independent integration (DOP853, dense output) of the repo's Ricci-trigger KG equation; ratio vs z_reio; analytic matter-era check."""
import numpy as np, math, json
from scipy.integrate import solve_ivp
MNU=0.05868; OG=2.469e-5*((2.7255/2.725)**4); NEFF=3.044; FS=0.25; PHI0=2.62
def traj(H0,obh2,och2,v0_fac,xi=0.70):
    h=H0/100; om=(obh2+och2+MNU/93.14)/h**2; orad=OG*(1+0.2271073*NEFF)/h**2; ode=1-om-orad
    zeq=om/orad-1; rho_eq=om*(1+zeq)**3+orad*(1+zeq)**4; V0=v0_fac*rho_eq
    def rhs(N,y):
        phi,dp=y; a=math.exp(N); rm=om*a**-3; rr=orad*a**-4
        u=phi/FS; eu=math.exp(-min(u*u,50)); om1=1-eu
        V=V0*om1**3; dV=V0*3*om1**2*eu*2*u/FS
        e2=(rm+rr+ode+V)/max(0.05,1-dp*dp/6); rk=e2*dp*dp/6
        RoH2=3*(rm+4*ode)/e2; epe=-1.5*(rm+4/3*rr+2*rk)/e2
        return [dp,-(3+epe)*dp-3*dV/e2-xi*RoH2*phi]
    s=solve_ivp(rhs,(math.log(1e-6),0),[PHI0*FS,0],method='DOP853',rtol=1e-10,atol=1e-13,dense_output=True,max_step=0.05,first_step=1e-3)
    return lambda z: float(s.sol(-math.log(1+z))[0])
P={'c6_2pi':(72.14834432390533,0.022820718087832415,0.1338742377593975,0.3131300136257056),
   'free_V0':(71.99413358071854,0.02280647680454378,0.13306398410013456,0.2894976284330355)}
out={}
for k,p in P.items():
    f=traj(*p); p0=f(0); prec=f(1090)
    o={'phi_rec':prec,'phi_0':p0,'phi_8':f(8),'dphi_rec':prec-p0}
    o['ratio_by_zreio_pct']={str(z):100*abs((f(z)-p0)/(prec-p0)) for z in (5,6,7,7.67,8,9,10,12,15,20,30)}
    o['phi_through_recombination']={str(z):f(z) for z in (2000,1600,1400,1300,1200,1090,1000,900,800)}
    o['zero_crossings']=[]
    zz=np.geomspace(3000,0.01,6000); ff=np.array([f(z) for z in zz])
    o['zero_crossings']=[float(zz[i]) for i in range(len(zz)-1) if ff[i]*ff[i+1]<0]
    for xi in (0.3,0.5,1.2):
        g=traj(*p,xi=xi); o[f'ratio_z8_xi{xi}_pct']=100*abs((g(8)-g(0))/(g(1090)-g(0)))
    out[k]=o
# analytic: matter era, m^2=xi R=3 xi H^2 -> phi ~ a^{-3/4} cos(w ln a), w=sqrt(3 xi-9/16)
out['analytic']={'envelope_(9/1091)^0.75_pct':100*(9/1091)**0.75,'omega_lna_xi0.7':math.sqrt(3*0.7-9/16),'efolds_rec_to_reio':math.log(1091/9)}
# late quintessence (thawing, mass m, LCDM background): ratio (phi(8)-phi(0))/(phi(1090)-phi(0))
def quint(m_over_H0,om=0.31):
    orad=9e-5
    def rhs(N,y):
        a=math.exp(N); e2=om*a**-3+orad*a**-4+1-om-orad; epe=-0.5*(3*om*a**-3+4*orad*a**-4)/e2
        return [y[1],-(3+epe)*y[1]-m_over_H0**2/e2*y[0]]
    s=solve_ivp(rhs,(math.log(1e-5),0),[1,0],method='DOP853',rtol=1e-10,atol=1e-13,dense_output=True,max_step=0.02,first_step=1e-3)
    f=lambda z: float(s.sol(-math.log(1+z))[0])
    return 100*abs((f(8)-f(0))/(f(1090)-f(0)))
out['late_quintessence_ratio_pct']={str(m):quint(m) for m in (0.5,1,2,5,10,20,30,50)}
json.dump(out,open('v33_biref.json','w'),indent=1); print(json.dumps(out,indent=1))
