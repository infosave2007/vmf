"""Novelty/predictions lens scratch. Not an NVG artifact."""
import math, json, numpy as np, sympy as sp
from scipy.optimize import brentq, minimize_scalar
C=299792458.0; G=6.67430e-11; HBAR=1.054571817e-34; MSUN=1.98847e30
MEV_J=1.602176634e-13; HBARC=197.3269804e-15
RHO_C=1.05*859.0**4/4/HBARC**3*MEV_J; ELL=math.sqrt(3*C**4/(8*math.pi*G*RHO_C))
MCRIT=3*math.sqrt(3)*ELL*C**2/(4*G)/MSUN
out={"ell_km":ELL/1e3,"M_crit_Msun":MCRIT,"rho_c_J_m3":RHO_C}
f=lambda r,rs,l: 1-rs*r**2/(r**3+rs*l**2)

# (0) coarea: int sqrt(-g) sqrt(2X) d^4x = int dchi Vol3(Sigma_chi)  -- FLRW + lapse check
t=sp.symbols('t'); a=sp.Function('a',positive=True)(t); N=sp.Function('N',positive=True)(t); chi=sp.Function('chi')(t)
integrand=N*a**3*sp.sqrt(sp.diff(chi,t)**2/N**2)   # sqrt(-g) sqrt(2X), chi_dot>0
out["coarea_check"]=str(sp.simplify(integrand.subs(sp.sqrt(sp.diff(chi,t)**2/N**2),sp.diff(chi,t)/N) - a**3*sp.diff(chi,t)))  # = Vol3 * dchi/dt

# (1) Christodoulou-Rovelli late-time volume rate dV/dv = 4 pi max_{r-<r<r+} r^2 sqrt(-f)
def cr(M):
    rs=2*G*M*MSUN/C**2
    g=lambda r: -(r**2*math.sqrt(max(-f(r,rs,ELL),0)))
    rr=np.linspace(1e-3*rs,rs,200001); ff=f(rr,rs,ELL); neg=rr[ff<0]
    if len(neg)==0: return None
    res=minimize_scalar(g,bounds=(neg[0],neg[-1]),method='bounded',options={'xatol':1e-12*rs})
    rate=4*math.pi*(-res.fun)                 # m^2 per unit v (m)
    schw=3*math.sqrt(3)*math.pi*(G*M*MSUN/C**2)**2
    return dict(M=M,r_c_over_rs=res.x/rs,rate_over_schw=rate/schw,dVdt_m3_per_s=rate*C)
out["CR_volume"]=[cr(M) for M in (1.9375,1.94,1.95,1.97,2.0,2.2,2.5,3.0,5.0,10.0,4.3e6)]
# scaling near M_crit
eps=np.array([1e-5,1e-4,1e-3]); vals=[cr(MCRIT*(1+e))["rate_over_schw"] for e in eps]
out["CR_near_Mcrit_slope_loglog"]=float(np.polyfit(np.log(eps),np.log(vals),1)[0])
# Sgr A* CR volume over 1e10 yr
sg=cr(4.3e6); out["CR_SgrA_1e10yr_m3"]=sg["dVdt_m3_per_s"]*3.156e17
out["SgrA_naive_volume_m3"]=4/3*math.pi*(2*G*4.3e6*MSUN/C**2)**3

# (2) QNM: eikonal (photon sphere) and 3rd-order WKB (Iyer-Will) for test scalar l=2, n=0
def eik(M,l):
    rs=2*G*M*MSUN/C**2
    h=lambda r: f(r,rs,l)/r**2
    rr=np.linspace(1.0*rs,3*rs,200001); i=np.argmax(h(rr)); rc=rr[i]
    rc=minimize_scalar(lambda r:-h(r),bounds=(rr[max(i-5,0)],rr[min(i+5,len(rr)-1)]),method='bounded',options={'xatol':1e-13*rs}).x
    Om=math.sqrt(f(rc,rs,l))/rc*C
    # Lyapunov: lambda = sqrt(-r^2 f /2 * d2(f/r^2)/dr2) / ...  (Cardoso et al 2009): lambda = sqrt(f_c*(2f_c - rc^2 f''_c)/(2 rc^2))
    d=1e-5*rs; fp2=(f(rc+d,rs,l)-2*f(rc,rs,l)+f(rc-d,rs,l))/d**2; fc=f(rc,rs,l)
    lam=math.sqrt(fc*(2*fc-rc**2*fp2)/(2*rc**2))*C
    return Om,lam
def wkb3(M,l,L=2):
    rs=2*G*M*MSUN/C**2; Ms=G*M*MSUN/C**2
    # work in units of Ms; tortoise derivatives via d/dr* = f d/dr
    x=sp.symbols('x',positive=True); RS=2; LL=l/Ms
    F=1-RS*x**2/(x**3+RS*LL**2)
    Vx=F*(L*(L+1)/x**2+sp.diff(F,x)/x)
    Fn=sp.lambdify(x,F); Vn=sp.lambdify(x,Vx); dV=sp.lambdify(x,sp.diff(Vx,x))
    r0=brentq(dV,2.2,5.0) if l>0 else 3.0
    r0=brentq(dV,max(1.01*(sp.nsolve(F,x,2.0) if False else 1.0),2.05),6.0)
    ders=[Vx]
    for k in range(6): ders.append(F*sp.diff(ders[-1],x))
    V0,V1,V2,V3,V4,V5,V6=[float(dd.subs(x,r0)) for dd in ders]
    n=0; al=n+0.5
    Lam2=(1/(-2*V2))**0.5*(1/8*(V4/V2)*(0.25+al**2)-1/288*(V3/V2)**2*(7+60*al**2))
    Om3=(1/(-2*V2))*(5/6912*(V3/V2)**4*(77+188*al**2)-1/384*(V3**2*V4/V2**3)*(51+100*al**2)
        +1/2304*(V4/V2)**2*(67+68*al**2)+1/288*(V3*V5/V2**2)*(19+28*al**2)-1/288*(V6/V2)*(5+4*al**2))
    w2=(V0+(-2*V2)**0.5*Lam2)-1j*al*(-2*V2)**0.5*(1+Om3)
    w=np.sqrt(w2); w=w if w.real>0 else -w
    return w/Ms*C  # rad/s
q=[]
for M in (2.0,2.2,2.5,2.7,3.0,3.5,5.0,10.0,62.0):
    Om_h,lam_h=eik(M,ELL); Om_s,lam_s=eik(M,1e-9)
    w_h=wkb3(M,ELL); w_s=wkb3(M,1e-9)
    q.append(dict(M=M,ell_over_rs=ELL/(2*G*M*MSUN/C**2),
      eik_dOmega=Om_h/Om_s-1,eik_dlambda=lam_h/lam_s-1,
      wkb3_f_Schw_kHz=w_s.real/2/math.pi/1e3,wkb3_dRe=w_h.real/w_s.real-1,wkb3_dIm=w_h.imag/w_s.imag-1))
out["QNM_scalar_l2"]=q

# (3) cuscuton layer tension at the BH limit surface using sibling lapse floors
H0=67.4e3/3.085677581e22; rho_crit=3*H0**2*C**2/(8*math.pi*G); x0=rho_crit/RHO_C
T_inf=2*x0*0.315*rho_crit                       # mu2*chi_dot = 2 x Q  (audit Psidot)
out["x0"]=x0; out["mu2_chidot_today_J_m3"]=T_inf
for M,floor in ((10.0,1.8374e-44),(4.3e6,3.395e-33)):
    rs=2*G*M*MSUN/C**2
    rho_curv=3*C**4/(8*math.pi*G*rs**2)
    out[f"tension_at_limit_surface_M{M}"]=dict(J_m3=T_inf/floor,over_rho_curv=T_inf/floor/rho_curv,over_rho_c=T_inf/floor/RHO_C)

# (4) time-lattice: phase vs group velocity
w,tau,k=sp.symbols('omega tau k',positive=True)
kk=(2/tau)*sp.sin(w*tau/2)          # c=1: (2/tau)^2 sin^2(w tau/2) = k^2
vp=sp.series(w/kk,w,0,4).removeO(); vg=sp.series(1/sp.diff(kk,w),w,0,4).removeO()
out["lattice_vphase"]=str(vp); out["lattice_vgroup"]=str(vg)
EPL=math.sqrt(HBAR*C**5/G); EQ=6e-8*EPL
out["tau_max_group_s"]=math.sqrt(12)*HBAR/EQ; out["tau_max_phase_s"]=6*HBAR/EQ
# Hayward dS core rate vs cuscuton H_max
out["Hayward_core_H_over_Hmax"]=(C/ELL)/(C/(2*ELL))
print(json.dumps(out,indent=1,default=str))
json.dump(out,open(__file__.replace('.py','.json'),'w'),indent=1,default=str)
