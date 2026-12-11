"""V2 (verifier): qOS/KSWE exterior f=1-2M/r+4 ell^2 M^2/r^4 (ell=1, G=c=1).
Independent: sympy Kretschmann at R_b; analytic M_min; photon sphere via root of (r f'-2f)=0;
PPN by isotropic expansion; inner-horizon surface gravity (mass inflation rate);
RH shock lifetime with my own integral (full theta_out branch); ABBV covariant holonomy model PPN."""
import sympy as sp, math, json
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
ELL_KM=2.201672755768569; GMSUN=1.476625038050125; MS=GMSUN/ELL_KM; C_KMS=299792.458
r,M=sp.symbols('r M',positive=True)
f=1-2*M/r+4*M**2/r**4
K=sp.diff(f,r,2)**2+4*sp.diff(f,r)**2/r**2+4*(1-f)**2/r**4
Rb=(2*M)**sp.Rational(1,3)
out={"K_at_Rb":str(sp.simplify(K.subs(r,Rb)))}
# is K monotonic decreasing for r>Rb? check numerically
Kf=sp.lambdify((r,M),K)
mono=[]
for Mv in [0.3,1.54,5,100,1e4]:
    rb=(2*Mv)**(1/3); rr=np.geomspace(rb,1e3*rb,20001); kk=Kf(rr,Mv)
    mono.append([Mv,float(kk.max()/360), bool(np.all(np.diff(kk)<=1e-12*kk[:-1]))])
out["Kmax_over_360_and_monotone"]=mono
# M_min (double root)
x=sp.symbols('x',positive=True)
out["M_min_ell"]=float(8/(3*math.sqrt(3))); out["M_min_Msun"]=8/(3*math.sqrt(3))/MS
def fnum(rv,Mv): return 1-2*Mv/rv+4*Mv**2/rv**4
def fp(rv,Mv): return 2*Mv/rv**2-16*Mv**2/rv**5
rows=[]
for Ms in [3,10,62,4.3e6]:
    Mv=Ms*MS; rb=(2*Mv)**(1/3); rmin=(8*Mv)**(1/3)  # f' = 0
    rm=brentq(fnum,rb,rmin,args=(Mv,)); rp=brentq(fnum,rmin,3*Mv+5,args=(Mv,))
    kap_m=abs(fp(rm,Mv))/2; kap_p=fp(rp,Mv)/2
    # photon sphere r f' - 2 f = 0
    g=lambda rv: rv*fp(rv,Mv)-2*fnum(rv,Mv)
    rph=brentq(g,rp*1.0001,10*Mv+10)
    b=rph/math.sqrt(fnum(rph,Mv)); Om=math.sqrt(fnum(rph,Mv))/rph
    rows.append({"M_Msun":Ms,"Rb_lt_rminus":rb<rm,"rplus_over_2M_m1":rp/(2*Mv)-1,
      "shadow_rel":b/(3*math.sqrt(3)*Mv)-1,"ReOmega_rel":Om*3*math.sqrt(3)*Mv-1,
      "kappa_minus_ell":kap_m,"kappa_plus_ell":kap_p,
      "mass_inflation_efold_time_us":1/kap_m*ELL_KM/C_KMS*1e6})
out["rows"]=rows
# PPN: f = 1 - 2M/r + 4M^2/r^4 : expansion in M/r has no M^2/r^2 term; isotropic gamma=beta=1
AU=1.495978707e8/ELL_KM; rM=5.7909e7/ELL_KM; Me=4.435e-6/ELL_KM; rmoon=3.844e5/ELL_KM
out["rel_corr_1AU"]=(4*MS**2/AU**4)/(2*MS/AU); out["rel_corr_Mercury"]=(4*MS**2/rM**4)/(2*MS/rM)
out["rel_corr_LLR"]=(4*Me**2/rmoon**4)/(2*Me/rmoon)
# precession from perturbation dPhi = 2 M^2/r^4 (potential -(f-1)/2 extra term): for power law
# V = -k/r - eps/r^n, dw per orbit = pi*n(n-1)*eps/(k r^{n-2})... use standard  dw=  -pi * d/dL ... order estimate
out["Mercury_dw_rad_per_orbit_order"]= math.pi*4*3*(2*MS**2/rM**3)/MS*0 + 12*math.pi*(2*MS**2/rM**3)/(1) * (1/ (rM))*0
# simpler: dw ~ 6pi * (dPhi/Phi_N) * (relative) -> 
out["Mercury_dw_estimate"]= 6*math.pi*(4*MS**2/rM**4)/(2*MS/rM)
# RH lifetime: shock speed dx/dt=[F]/[B], F_in=0 (theta_in=-pi), F_out=M, theta_out=-asin(sqrt(2M/x^3)) branch near 0
def T_RH(Mv):
    x0=(2*Mv)**(1/3)*1.0000001
    rp=brentq(fnum,(8*Mv)**(1/3),3*Mv+5,args=(Mv,)) if fnum((8*Mv)**(1/3),Mv)<0 else None
    def integrand(xv):
        th=-math.asin(min(1.0,math.sqrt(2*Mv/xv**3)))
        return (th+math.pi)*xv**2/Mv
    return quad(integrand,x0,rp,limit=400)[0], rp
rh=[]
for Mv in [2,3,10,100,1e4]:
    T,rp=T_RH(Mv); rh.append([Mv,T/(8*math.pi*Mv**2/3)])
out["RH_T_over_8piM2_3_start_at_Rb"]=rh
for Ms in [10,62,4.3e6]:
    Mv=Ms*MS; out[f"T_shock_s_{Ms}"]=8*math.pi*Mv**2/3*ELL_KM/C_KMS
# ABBV covariant (anomaly-free) holonomy model: g_rr=(1-r0/r)^-1(1-2M/r)^-1, r0=2M lam^2/(1+lam^2)
# gamma_PPN = 1 + r0/(2M) = 1 + lam^2/(1+lam^2); Cassini: lam^2 < 2.3e-5/(1-2.3e-5)
out["ABBV_lambda2_Cassini_max"]=2.3e-5/(1-2.3e-5)
# if lam fixed by ell at the minimal surface r0 ~ ell (lam^2 = ell/(2M-ell)) for the Sun:
lam2=1/(2*MS-1) if 2*MS>1 else float('inf')
out["ABBV_Sun_if_r0_eq_ell_gamma_minus1"]= (1/(2*MS))
print(json.dumps(out,indent=1)); json.dump(out,open('v2_results.json','w'),indent=1)
