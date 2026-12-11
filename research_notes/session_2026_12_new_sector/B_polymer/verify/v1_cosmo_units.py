"""V1 (verifier): units, exact LQC solutions via closed form rho(t)=rho_c/(1+6piG rho_c (1+w)^2 t^2),
Kretschmann at bounce from sympy on the explicit a(t); BBN; deformed-algebra window."""
import sympy as sp, math, json
# units
hbar_c = 197.3269804  # MeV fm
MeV_J = 1.602176634e-13
rho_c_MeV4 = 1.05*859**4/4
rho_c_J_m3 = rho_c_MeV4/(hbar_c*1e-15)**3*MeV_J
G=6.67430e-11; c=299792458.0
ell = math.sqrt(3*c**4/(8*math.pi*G*rho_c_J_m3))
out = {"rho_c_MeV4": rho_c_MeV4, "ell_km": ell/1e3, "Kmax_per_km": 1.5/ (ell/1e3), "ell_over_c_us": ell/c*1e6}
# exact solutions
t, w, L = sp.symbols('t w ell', positive=True)
Gs = sp.Symbol('G', positive=True)
rc = 3/(8*sp.pi*Gs*L**2)
res = {}
for wv in [0, sp.Rational(1,3), 1]:
    rho = rc/(1+6*sp.pi*Gs*rc*(1+wv)**2*t**2)
    a = (rc/rho)**(sp.Rational(1,3)/(1+wv))
    H = sp.diff(a,t)/a
    resid = sp.simplify(H**2 - sp.Rational(8,3)*sp.pi*Gs*rho*(1-rho/rc))
    # continuity
    cont = sp.simplify(sp.diff(rho,t)+3*H*(1+wv)*rho)
    add = sp.diff(a,t,2)/a
    K = 12*(add**2 + H**4)  # flat FLRW Kretschmann
    K0 = sp.simplify(K.subs(t,0)*L**4)
    res[str(wv)] = {"friedmann_resid": str(resid), "continuity_resid": str(cont), "K_bounce_ell4": str(K0)}
out["exact"] = res
# BBN
g=10.75; T=1.0
rho_bbn = math.pi**2/30*g*T**4
out["BBN_rho_over_rhoc"]=rho_bbn/rho_c_MeV4; out["BBN_dH_over_H"]=0.5*rho_bbn/rho_c_MeV4
# deformed-algebra Euclidean window: rho>rho_c/2 for radiation: rho/rho_c = 1/(1+ (8/3)*... ) use t in ell/c units
# rho/rho_c = 1/(1+6piG rho_c(1+w)^2 t^2) = 1/(1+ (9/4)(1+w)^2 t^2/ell^2); >1/2 for |t|<2/(3(1+w)) ell
for wv in (0,1/3,1):
    out[f"euclid_window_total_ell_over_c_w{wv:.2f}"] = 2*2/(3*(1+wv))
print(json.dumps(out, indent=1))
json.dump(out, open('v1_results.json','w'), indent=1)
