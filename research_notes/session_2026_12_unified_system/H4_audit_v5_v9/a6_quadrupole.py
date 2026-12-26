"""A6. CMB cost of the V7 source in CLASS: modulated reheating leaves u=dphi_f/dlnc * 4 zeta in the frozen field.

A copy of the patched CLASS gets one more line: the initial value of the field perturbation is CUSC_U times curvature_ini.
In CLASS z=-eta, so zeta=-curvature_ini and u=-(dphi_f/dlnc)*4*curvature_ini = +4.899 curvature_ini.
The opposite sign is run as a control. No refit of the parameters.
"""
import json, math, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
W = Path(os.environ["AUDIT_SCRATCH"]) / "work_audit"   # folder with data/ and work_audit/
sys.path.insert(0, str(W / "classy_mod"))
import a5_like as A
import numpy as np
from classy import Class
import classy
assert "classy_mod" in classy.__file__
PL = A.CC and (225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658)
A.init()
U = 4 * 1.2247448309228732
def cost(D, D0, fs=0.86):
    s = 0
    for l, (o, a, b) in enumerate(zip(PL, D, D0), 2):
        s += fs * (2 * l + 1) * (o * (1 / a - 1 / b) + math.log(a / b))
    return s
rows = []
cases = [(r["data"], A.pvec(r), r["model"]) for r in A.rec if r["delta0"] == 1.0]
b = cases[0][1].copy(); b[7], b[8] = 1.3, 1e-3
cases.insert(0, ("V4-like weak screening, c_de=1.3", b, "strong_screening"))
for name, p, model in cases:
    res = {}
    for tag, u in (("adiabatic", 0.0), ("modulated", U), ("wrong_sign", -U)):
        os.environ["CUSC_U"] = repr(u)
        v, d, o = A.m.exact(p, model, observables=True)
        res[tag] = (o["D_l_TT"][2:11], {k: float(v[k] @ v[k]) for k in ("plik", "low_TT", "lensing")})
    D0 = res["adiabatic"][0]
    row = {"case": name, "c_de": float(p[7]), "x_s_over_x0": float(p[8]), "D2_D3_D10": {t: [round(res[t][0][i], 1) for i in (0, 1, 8)] for t in res},
           "low_l_likelihood_cost_l2_10": cost(res["modulated"][0], D0), "wrong_sign_cost": cost(res["wrong_sign"][0], D0),
           "block_change": {k: res["modulated"][1][k] - res["adiabatic"][1][k] for k in res["adiabatic"][1]}}
    rows.append(row); print(json.dumps(row), flush=True)
json.dump({"u_over_zeta": -U, "rows": rows, "author_cost": "0.78 for V4, 3.4 to 5.4 at the strong points; quadrupole 2178-2990", "note": "Gaussian full-sky form with f_sky=0.86 for l=2-10, observed values as in V7; compare low_TT, the two-bin block of the fit"}, open("a6_quadrupole.json", "w"), indent=1)
