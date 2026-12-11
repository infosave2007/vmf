#!/usr/bin/env python3
"""D3 (conditional on O2): inner horizon r_- of the static qOS exterior f = 1 - 2M/x + 4 ell^2 M^2/x^4,
surface gravities kappa_+-, and mass inflation in the Ori model with Price-law tails:
    m_CH(v) ~ eps M (v/M)^(-p) exp(kappa_- v)     (advanced time v, generalised Ori / Carballo-Rubio et al.)
v_* = advanced time after which m_CH exceeds M (back-reaction of order one), for eps = 1e-3 ... 1e-30
and p = 8 (l = 0 scalar), 12, 16 (l = 2 gravitational).  Units ell = 1.
"""
import json, math
from pathlib import Path
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ELL_KM = 2.2016728785467903
GM_SUN_KM = 1.476625038050125
ELL_C_S = ELL_KM/299792.458


def roots(M):
    f = lambda x: 1 - 2*M/x + 4*M**2/x**4
    fp = lambda x: 2*M/x**2 - 16*M**2/x**5
    xmin = (8*M)**(1/3)
    rp = brentq(f, xmin, 2*M + 2)
    rm = brentq(f, (2*M)**(1/3)*0.9999999, xmin) if f((2*M)**(1/3)*0.9999999) > 0 else brentq(f, 1e-6, xmin)
    return rp, rm, abs(fp(rp))/2, abs(fp(rm))/2


def main():
    out = {"M_min_ell": 8/(3*math.sqrt(3)), "M_min_Msun": 8/(3*math.sqrt(3))*ELL_KM/GM_SUN_KM, "rows": []}
    for Msun in (3, 10, 1e6):
        M = Msun*GM_SUN_KM/ELL_KM
        rp, rm, kp, km = roots(M)
        row = {"M_Msun": Msun, "M_ell": M, "r_plus_km": rp*ELL_KM, "r_minus_km": rm*ELL_KM,
               "R_bounce_km": (2*M)**(1/3)*ELL_KM,
               "kappa_plus_per_ell": kp, "kappa_minus_per_ell": km, "kappa_ratio": km/kp,
               "efold_time_us": 1/km*ELL_C_S*1e6, "kappa_plus_inverse_us": 1/kp*ELL_C_S*1e6}
        vs = {}
        for p in (8, 12, 16):
            for eps in (1e-3, 1e-10, 1e-30):
                g = lambda v: km*v - p*math.log(v/M) - math.log(1/eps)
                v0 = M
                a = max(v0, p/km*1.0001)
                vstar = a if g(a) >= 0 else brentq(g, a, 1e9*M + 1e6)
                vs[f"p{p}_eps{eps:g}"] = {"v_star_ell": vstar, "v_star_s": vstar*ELL_C_S if vstar else None}
        row["mass_inflation_v_star"] = vs
        row["verdict"] = "unstable (kappa_- > 0, power-law tails cannot compete with exp(kappa_- v))"
        out["rows"].append(row)
    (HERE/"d3_cauchy_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
