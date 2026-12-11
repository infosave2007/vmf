#!/usr/bin/env python3
"""H step 4: stability of the bounce in the only perturbation framework available: the 4D scalar-tensor (Horndeski)
realisation of the tower, branch phidot = H, for which round 3 verified ON FLAT FLRW ONLY:
    G_T = 2 h'(H^2),  F_T = 2 (h' + 2 Hdot h''),  G_S = 0 identically.
Here: c_T^2 = F_T/G_T evaluated along the closed-universe and ball solutions of h2/h3, only where the spatial-curvature term
is a small fraction of psi (the k != 0 form of G_T, F_T is NOT derived in this task).  The 'natural' k != 0 guess
G_T = 2 h'(psi), F_T = 2 (h' + 2 (Hdot - k/a^2) h'') is evaluated too and is labelled a guess."""
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad

OUT = Path(__file__).with_suffix(".json")
res = {}
h2 = json.loads(Path(__file__).with_name("h2_cosmology.json").read_text())
h3 = json.loads(Path(__file__).with_name("h3_ball.json").read_text())

# ---- formula in x (ell = 1), flat FLRW
x, w, ps = sp.symbols("x w psi", positive=True)
h = ps / (1 - ps)
psi_x = x / (1 + x)
hp, hpp = sp.diff(h, ps).subs(ps, psi_x), sp.diff(h, ps, 2).subs(ps, psi_x)
Hdot_flat = -sp.Rational(3, 2) * (1 + w) * x / hp                     # h' Hdot = -4 pi G (rho + p)
cT2 = sp.simplify(1 + 2 * Hdot_flat * hpp / hp)
res["cT2 (flat, GH)"] = {"formula": str(sp.factor(cT2)), "radiation": str(sp.factor(cT2.subs(w, sp.Rational(1, 3)))), "dust": str(sp.factor(cT2.subs(w, 0))),
                         "zero at x": str(sp.solve(sp.numer(sp.together(cT2)), x)), "limit x->inf": str(sp.limit(cT2, x, sp.oo)),
                         "G_T = 2 h' = 2 (1+x)^2 > 0": True, "status": "derived from the round-3 formulas (flat FLRW); reproduces (1-7x)/(1+x)"}
assert sp.simplify(cT2.subs(w, sp.Rational(1, 3)) - (1 - 7 * x) / (1 + x)) == 0
res["bounce_vs_window (derived)"] = ("a bounce needs x_b > (1+3w)/2 (>= 1/2); c_T^2 < 0 for x > 1/(5+6w) (<= 1/5). So in the variable x EVERY GH bounce "
                                     "(any k > 0, dust or radiation) lies inside the gradient-unstable window of the scalar-tensor realisation, "
                                     "provided the flat formula keeps its form in x for k != 0 (the natural guess does; not derived).")

# ---- our universe: window and accumulated growth exponent for S^3 harmonics, restricted to where the curvature term is small
c = 299792458.0
rho_c = h2["constants"]["rho_c_MeV4"]
T_onset = {g: (30 * rho_c / 7 / (math.pi ** 2 * g)) ** 0.25 for g in (61.75, 47.5)}
uni = {}
for OmK, d in h2["C_our_universe"].items():
    xb = d["x_bounce = rho_b/rho_c"]
    # y = a/a_b, x = xb y^-4, ell^2 H^2 = 1 - y^-2 - 1/(1+x) (+ negligible); curvature fraction of psi: y^-2 (1+x)/x
    # growth exponent of a mode with comoving wavenumber n/R_K: Gamma = Int sqrt(-cT2) (n/(a_b y)) dt, dt = ell dy/(y ell H), a_b = ell
    def gamma_per_n(y1, y2):
        f = lambda u: (lambda y, xx: math.sqrt(max(-(1 - 7 * xx) / (1 + xx), 0.0)) / (y * math.sqrt(max(1 - y ** -2 - 1 / (1 + xx), 1e-300))))(math.exp(u), xb * math.exp(-4 * u))
        return quad(f, math.log(y1), math.log(y2), limit=400)[0]
    y_end = (7 * xb) ** 0.25                                           # x = 1/7
    uni[OmK] = {"x_bounce": xb, "unstable window in x": [1 / 7, xb], "T at x = 1/7 (MeV), g = 61.75 / 47.5": [T_onset[61.75], T_onset[47.5]],
                "efolds of expansion inside the window after the bounce": math.log(y_end),
                "Gamma/n accumulated on one side, only where curvature term < 1% of psi (y > 10)": gamma_per_n(10.0, y_end),
                "Gamma/n, only where curvature term < 10% of psi (y > sqrt(10))": gamma_per_n(math.sqrt(10.0), y_end),
                "Gamma/n if the flat formula held down to y = 1.001 (guess)": gamma_per_n(1.001, y_end),
                "reading": "tensor harmonic n on S^3 grows by exp(Gamma) on each side of the bounce; Gamma is proportional to n with no cutoff: the problem is ill-posed "
                           "(Hadamard) in this realisation. sqrt(7)/10 = 0.2646 is the analytic value for y > 10."}
res["our_universe"] = uni
res["our_universe_status"] = "computed from the flat formula in the region where it is justified (curvature term below 1% / 10% of psi)"

# ---- balls: where c_T^2 changes sign (x = 1/5, dust) and how large the curvature term is there
rows = []
for r in h3["a_bound_ball_table"]:
    M = r["M_sun"] * 1.4766250382504018
    ell = h3["constants"]["ell_km"]
    R15 = (2 * M * ell ** 2 * 5) ** (1 / 3)                            # x = 1/5
    V15 = R15 ** 2 / ell ** 2 * (0.2 / 1.2)
    rows.append({"M_sun": r["M_sun"], "R0/M": r["R0/M"], "x_bounce": r["x_bounce = rho_b/rho_c"], "x_b > 1/5": bool(r["x_bounce = rho_b/rho_c"] > 0.2),
                 "R at x = 1/5 (km)": R15, "R(x=1/5) > r_plus (window opens outside the horizon)": bool(R15 > r["r_plus_km"]),
                 "curvature fraction -E/V at x = 1/5": -r["E"] / V15, "cT2 at bounce if the guess holds": (1 - 5 * r["x_bounce = rho_b/rho_c"]) / (1 + r["x_bounce = rho_b/rho_c"])})
res["balls"] = rows
res["balls_status"] = "computed; note: inside the ball only. The vacuum exterior has no scalar-tensor Hayward solution at all (round 3), so the ball problem is not even posed in this realisation."
res["verdict_part4"] = {
    "scalar_tensor_realisation": "FAIL for the bounce: G_S = 0 (strong coupling, round 3) and c_T^2 < 0 from x = 1/7 (radiation) or 1/5 (dust) up to the bounce; the growth exponent is "
                                 "proportional to the wavenumber. The quasi-de Sitter phase of ~26-27.5 e-folds that the closed bounce needs lies entirely inside the window.",
    "k_not_zero": "NOT derived: G_T, F_T, G_S for k != 0 were not computed. Only the part of the trajectory where the curvature term is < 1-10% of psi is used.",
    "metric_realisation": "UNKNOWN (OPEN): no perturbation theory of the non-polynomial 4D metric theory is available in the repo; task J.",
}
OUT.write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float)[:5000])
