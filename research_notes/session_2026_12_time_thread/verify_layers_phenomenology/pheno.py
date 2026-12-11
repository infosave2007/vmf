import math, sympy as sp, numpy as np
C=299792458.0; G=6.67430e-11; HBAR=1.054571817e-34; EV=1.602176634e-19
HBAR_EVS=HBAR/EV; MEV_J=1.602176634e-13; HBARC=197.3269804e-15
EPL_EV=math.sqrt(HBAR*C**5/G)/EV; TP=math.sqrt(HBAR*G/C**5)
RHO_C=1.05*859.0**4/4/HBARC**3*MEV_J; ELL=math.sqrt(3*C**4/(8*math.pi*G*RHO_C))
print("rho_c J/m3",RHO_C,"kg/m3",RHO_C/C**2,"ell km",ELL/1e3)
# --- dispersion of time-discretised wave eq (continuous space) ---
w,k,tau,c=sp.symbols('omega k tau c',positive=True)
x=sp.symbols('x',positive=True)  # x = c k tau
schemes={
 'leapfrog (central, symmetric)': (2/tau)*sp.asin(x/2),
 'trapezoid-avg (symmetric implicit)': (2/tau)*sp.atan(x/2),
}
for n,om in schemes.items():
    s=sp.series(om*tau/x,x,0,5).removeO()             # omega/(ck)
    vg=sp.series(sp.diff(om*tau,x),x,0,5).removeO()     # v_g/c
    w2=sp.series((om*tau)**2/x**2,x,0,5).removeO()
    print(n,"| v_p/c=",s,"| v_g/c=",vg,"| w^2/(ck)^2=",w2)
# BDF-like asymmetric: (1-e^{i w tau})^2 = -(ck tau)^2  -> e^{i w tau} = 1 - i x
om_bdf=-sp.I*sp.log(1-sp.I*x)/tau
print("BDF asym omega*tau series:",sp.series(om_bdf*tau,x,0,5))
# lagged explicit: phi^{n+1}-2phi^n+phi^{n-1} = tau^2 c^2 lap phi^{n-1}: z^2-2z+1 = -x^2 z^{-1}? solve numerically
for xv in [1e-2]:
    r=np.roots([1,-2,1,xv**2])  # z^3-2z^2+z+x^2=0 with z=e^{-i w tau}
    print("lagged roots |z|:",np.abs(r))
# --- bounds ---
E_pl=EPL_EV
def tau_from_EQG2(EQG2, coef): return coef*HBAR_EVS/EQG2   # w^2=k^2(1 +- k^2/E_LV^2): E_LV=coef*hbar/tau
lh2_sub=6.0e-8*E_pl; lh2_sup=5.8e-8*E_pl
print("bridge tau (coef 6, phase vel)",6*HBAR_EVS/lh2_sub)
print("leapfrog (superluminal, E_LV=sqrt12 hbar/tau) TOF tau<",math.sqrt(12)*HBAR_EVS/lh2_sup, "=",math.sqrt(12)*HBAR_EVS/lh2_sup/TP,"t_P")
print("trapezoid (subluminal, E_LV=sqrt6 hbar/tau) TOF tau<",math.sqrt(6)*HBAR_EVS/lh2_sub,"=",math.sqrt(6)*HBAR_EVS/lh2_sub/TP,"t_P")
me=0.51099895e6
for E in (1.0e15,1.42e15):
    t_nonuni=math.sqrt(48)*me*HBAR_EVS/E**2
    t_uni=8*me*HBAR_EVS/E**2
    print(f"photon decay E={E:.2e}: tau< {t_nonuni:.3e} (e- unmodified) {t_uni:.3e} (universal lattice); /t_P {t_uni/TP:.2e}")
# numeric check universal threshold: minimise over z
tauv=1.0; m=1.0
def ok(kk):
    f=lambda W:(2/tauv)*np.arcsin(W*tauv/2)
    z=np.linspace(1e-3,0.5,2001)
    W1=np.sqrt((z*kk)**2+m**2); W2=np.sqrt(((1-z)*kk)**2+m**2)
    return np.any(f(kk)>=f(W1)+f(W2))
lo,hi=1e-3,1.9
for _ in range(60):
    mid=(lo+hi)/2
    if ok(mid): hi=mid
    else: lo=mid
print("numeric universal threshold k^2 tau/m =",hi**2*tauv/m," (analytic 8, valid for k tau<<1 only; here tau=m=1 => check small)")
tauv=1e-6
lo,hi=1e-2,1e4
for _ in range(80):
    mid=math.sqrt(lo*hi)
    if ok(mid): hi=mid
    else: lo=mid
print("numeric universal threshold (tau=1e-6) k^2 tau/m =",hi**2*tauv/m)
# linear order
for name,EQG1 in (("Fermi 090510 (1.19 E_Pl)",1.19*E_pl),("LHAASO 221009A (10 E_Pl)",10*E_pl)):
    t=HBAR_EVS/EQG1; print(name,"tau< ",t,"s =",t/TP,"t_P (xi=1)")
# dissipative asym scheme: amplitude damping Gamma = omega^2 tau/2 ; LHAASO 13 TeV, D_c ~ 645 Mpc
Eg=13e12; om=Eg/HBAR_EVS; T=645*3.0857e22/C
print("damping bound tau<",2/(om**2*T),"s =",2/(om**2*T)/TP,"t_P")
NVG_tick=HBARC/859/C; print("NVG tick",NVG_tick)
# --- cuscuton today ---
H0=67.4e3/3.085677581e22; rho_crit=3*H0**2/(8*math.pi*G)*C**2
rho_m=0.315*rho_crit; x0=rho_crit/RHO_C
print("rho_crit J/m3",rho_crit,"x0=rho_tot/rho_c",x0,"x0(matter)",rho_m/RHO_C)
P_cus=2*(rho_m/RHO_C)*rho_m   # mu^2 chidot = 2 x Q, Q=rho_m (dust)
V_cus=-rho_crit**2/RHO_C
print("cuscuton 'pressure' mu^2 chidot J/m3",P_cus,"(kg/m3",P_cus/C**2,") V",V_cus)
print("lambda_eff-1 ~ (4/3) x0 =",4/3*x0)
AU=1.495978707e11; Msun=1.98847e30
print("cuscuton mass-energy within 1 AU / Msun",4/3*math.pi*AU**3*P_cus/C**2/Msun)
print("x in Sun centre (150 g/cc), NS core (1e18 kg/m3):",1.5e5*C**2/RHO_C,1e18*C**2/RHO_C)
# --- bounce temperature and horizon frequency ---
for gs in (61.75,17.25):
    rho_c_MeV4=1.05*859.0**4/4
    Tb=(rho_c_MeV4/(math.pi**2/30*gs))**0.25
    T0=2.7255*8.617333e-5  # eV
    ab=(3.909/gs)**(1/3)*T0/(Tb*1e6)
    Hmax=C/(2*ELL)
    print(f"g*={gs}: T_bounce={Tb:.0f} MeV, a_b/a0={ab:.2e}, f_today(H_max)={Hmax*ab/(2*math.pi):.2e} Hz")
T=1.0; xb=(math.pi**2/30*10.75*T**4)/(1.05*859.0**4/4); print("x at T=1MeV (BBN)",xb)
