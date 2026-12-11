"""CMC limit surfaces, lapse e-folding and drift floor in Hayward; geometric units c=G=1, lengths in km."""
import json, math
import numpy as np
from scipy.optimize import brentq, minimize_scalar
C = 299792458.0; G = 6.67430e-11; MSUN = 1.98847e30; MPC = 3.085677581e22
HBARC = 197.3269804e-15; MEV = 1.602176634e-13
RHO_C = 1.05*859.0**4/4.0/HBARC**3*MEV
ELL = math.sqrt(3*C**4/(8*math.pi*G*RHO_C))/1e3      # km
H0 = 67.4e3/MPC*1e3/C                                 # 1/km
KMAX = 3/(2*ELL); K0 = 3*H0
q0 = -0.53; dKdt = -3*H0**2*(1+q0)                    # dK/dt today, 1/km^2 (flat LCDM Om=0.315: q0~-0.53)

def mk(rs, ell):
    f = lambda r: 1 - rs*r**2/(r**3 + rs*ell**2)
    return f
def deriv(fn, r, h=1e-6):
    return (fn(r*(1+h)) - fn(r*(1-h)))/(2*h*r)
def horizons(f, rs, ell):
    rr = np.geomspace(1e-6*max(ell, 1e-12), 3*rs, 400001); ff = f(rr)
    i = np.where(np.diff(np.sign(ff)) != 0)[0]
    return brentq(f, rr[i[0]], rr[i[0]+1]), brentq(f, rr[i[-1]], rr[i[-1]+1])
CUR = {}
def theta_cyl(f, r):
    """mean curvature (expansion of future normal) of r=const cylinder in trapped region"""
    rs, ell = CUR['rs'], CUR['ell']
    D = r**3 + rs*ell**2
    fp = -rs*r*(2*rs*ell**2 - r**3)/D**2
    sf = math.sqrt(-f(r))
    return -2*sf/r + fp/(2*sf)

def limit(rs, ell, K):
    CUR.update(rs=rs, ell=ell)
    f = mk(rs, ell); rm, rp = horizons(f, rs, ell)
    lo, hi = rm + 1e-9*(rp-rm), rp - 1e-9*(rp-rm)
    rc = brentq(lambda r: theta_cyl(f, r) - K, lo, hi)
    fc = f(rc)
    Pc = rc**2*math.sqrt(-fc)                         # |K r^3/3 - C| at limit (n^r = -sqrt(-f))
    hfun = lambda r, P: r**4*f(r) + P**2
    # second r-derivative of h(r;C) at fixed C:  h = r^4 f + (K r^3/3 - C)^2
    Cc = K*rc**3/3 + Pc
    hr = lambda r: r**4*f(r) + (K*r**3/3 - Cc)**2
    eps = 1e-4*rc
    h2 = (hr(rc+eps) - 2*hr(rc) + hr(rc-eps))/eps**2
    tau_e = Pc*math.sqrt(2/h2)/abs(fc)
    dthdr = deriv(lambda r: theta_cyl(f, r), rc, 1e-5)
    floor = abs(dKdt)/(abs(dthdr)*math.sqrt(-fc))      # N at limit surface relative to cosmic lapse
    return dict(r_minus=rm, r_plus=rp, r_c=rc, r_c_over_rs=rc/rs, f_c=fc, tau_e_km=tau_e,
                tau_e_over_M=tau_e/(rs/2), dtheta_dr=dthdr, lapse_floor=floor)

def kstar(rs, ell):
    f = mk(rs, ell); rm, rp = horizons(f, rs, ell)
    res = minimize_scalar(lambda r: -math.sqrt(max(-f(r), 0))/r, bounds=(rm, rp), method='bounded')
    return -3*res.fun

out = {"ell_km": ELL, "K_max_per_km": KMAX, "K0_per_km": K0}
# Schwarzschild sanity (ell tiny)
out["schw_check_10Msun_K0"] = limit(2*G*10*MSUN/C**2/1e3, 1e-9, 0.0)
rows = []
for m in (1.95, 2.2, 3.0, 10.0, 4.3e6):
    rs = 2*G*m*MSUN/C**2/1e3
    row = {"M_Msun": m}
    for lab, K in (("K0", K0), ("Kmax", KMAX), ("minusKmax", -KMAX)):
        try:
            row[lab] = limit(rs, ELL, K)
        except Exception as e:
            row[lab] = str(e)
    ks = kstar(rs, ELL); row["K_star_regular_center_slice"] = ks; row["K_star_over_Kmax"] = ks/KMAX
    rows.append(row)
out["hayward"] = rows
out["M_crit_Msun"] = 3*math.sqrt(3)/2*ELL*1e3*C**2/(2*G)/MSUN
# e-folds accumulated by a 10 Msun BH in 1 Gyr, using tau_e
r10 = rows[3]["K0"]
out["efolds_10Msun_1Gyr"] = 3.156e16*C/1e3/r10["tau_e_km"]
out["efolds_to_floor_10Msun"] = math.log(1/r10["lapse_floor"])
print(json.dumps(out, indent=1))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
