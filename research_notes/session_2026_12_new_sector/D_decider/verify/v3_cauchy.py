#!/usr/bin/env python3
"""Verifier V3: horizons of f = 1 - 2M/x + 4 M^2/x^4 (ell = 1) via polynomial roots (numpy.roots of
x^4 - 2M x^3 + 4M^2), surface gravities, M_min, and the advanced time v_* at which an Ori-type mass
function m(v) = eps M (v/M)^-p exp(kappa_- v) reaches M."""
import json, math
import numpy as np
from pathlib import Path
from scipy.optimize import brentq
ELL_KM = 2.2016728785467903; GM = 1.476625038050125; ELLC = ELL_KM/299792.458
out = {"M_min_ell": 8/(3*math.sqrt(3)), "M_min_Msun": 8/(3*math.sqrt(3))*ELL_KM/GM, "rows": []}
for Ms in (3, 10, 1e6, 4.3e6):
    M = Ms*GM/ELL_KM
    rts = np.roots([1, -2*M, 0, 0, 4*M**2])
    pos = sorted(r.real for r in rts if abs(r.imag) < 1e-9*abs(r) and r.real > 0)
    f = lambda x: 1 - 2*M/x + 4*M**2/x**4
    rm, rp = brentq(f, pos[0]*0.999, (8*M)**(1/3)), brentq(f, (8*M)**(1/3), pos[-1]*1.001)
    fp = lambda x: 2*M/x**2 - 16*M**2/x**5
    kp, km = abs(fp(rp))/2, abs(fp(rm))/2
    vs = {}
    for p in (8, 12, 16):
        for eps in (1e-3, 1e-30):
            g = lambda v: math.log(eps) - p*math.log(v/M) + km*v
            a = max(M, p/km)*1.0001
            v = a if g(a) >= 0 else brentq(g, a, 1e14)
            vs[f"p{p}_eps{eps:g}"] = {"v_star_ell": v, "v_star_ms": v*ELLC*1e3}
    out["rows"].append({"M_Msun": Ms, "r_plus_km": rp*ELL_KM, "r_minus_km": rm*ELL_KM, "kappa_plus": kp, "kappa_minus": km,
                        "ratio": km/kp, "efold_us": ELLC/km*1e6, "v_star": vs})
Path(__file__).with_name("v3_results.json").write_text(json.dumps(out, indent=1))
for r in out["rows"]:
    print(r["M_Msun"], "%.4g %.4g %.4g %.4g %.4g %.4g" % (r["r_plus_km"], r["r_minus_km"], r["kappa_plus"], r["kappa_minus"], r["ratio"], r["efold_us"]),
          {k: round(v["v_star_ms"], 4) for k, v in r["v_star"].items()})
print(out["M_min_Msun"])
