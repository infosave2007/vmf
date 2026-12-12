#!/usr/bin/env python3
"""C8: which energy condition must fail at a bounce of a spatially CLOSED FLRW universe?

Part A (GR, perfect fluid, curvature k): symbolic derivation at H = 0.
Part B (this repo, Task K background): l^2 H^2 = x/(1+x) - k l^2/a^2 with radiation x ~ a^-4.
        Effective fluid of the modified Friedmann equation; where NEC/SEC hold.
Part C: explicit GR example, de Sitter in closed slicing a = l cosh(t/l): bounce with rho + p = 0.
Units: 8 pi G = 1 in part A is NOT used; G is kept explicit, c = 1.
"""
import json
from pathlib import Path

import sympy as sp

out = {}

# ---------------- Part A: GR ----------------
G, rho, p, a, k, H = sp.symbols("G rho p a k H", real=True)
# Friedmann: H^2 = 8 pi G rho/3 - k/a^2 ;  Raychaudhuri: addot/a = -4 pi G (rho + 3p)/3
addot_over_a = -sp.Rational(4, 3) * sp.pi * G * (rho + 3 * p)
H2 = sp.Rational(8, 3) * sp.pi * G * rho - k / a**2
Hdot = sp.simplify(addot_over_a - H2)                      # Hdot = addot/a - H^2
Hdot_standard = -4 * sp.pi * G * (rho + p) + k / a**2
out["A_Hdot_general"] = str(sp.simplify(Hdot))
out["A_Hdot_equals_-4piG(rho+p)+k/a^2"] = bool(sp.simplify(Hdot - Hdot_standard) == 0)
# at the bounce H = 0: rho_b = 3k/(8 pi G a^2)
rho_b = sp.solve(sp.Eq(H2, 0), rho)[0]
out["A_rho_at_bounce"] = str(rho_b)
Hdot_b = sp.simplify(Hdot_standard.subs(k, sp.Rational(8, 3) * sp.pi * G * rho * a**2))
out["A_Hdot_at_bounce_in_terms_of_fluid"] = str(sp.factor(Hdot_b))   # = -(4 pi G/3)(rho + 3p)
w = sp.symbols("w", real=True)
cond = sp.simplify(Hdot_b.subs(p, w * rho))
out["A_Hdot_at_bounce_p=w*rho"] = str(sp.factor(cond))
out["A_reading"] = {
    "k=0": "H=0 forces rho=0; Hdot = -4 pi G (rho+p) > 0 needs rho + p < 0 : NEC violation is required",
    "k=+1": "rho_b = 3/(8 pi G a_b^2) > 0; Hdot_b = -(4 pi G/3)(rho+3p) > 0 needs rho + 3p < 0 : only SEC violation; "
            "any -1 <= w < -1/3 satisfies NEC (rho+p >= 0) and bounces",
    "k=-1": "rho_b < 0 at H=0 : needs negative energy density (WEC violation)",
}

# ---------------- Part C: explicit GR example ----------------
t, l = sp.symbols("t l", positive=True)
a_dS = l * sp.cosh(t / l)
H_dS = sp.simplify(sp.diff(a_dS, t) / a_dS)
Hdot_dS = sp.simplify(sp.diff(H_dS, t))
rho_dS = sp.simplify((H_dS**2 + 1 / a_dS**2) * 3 / (8 * sp.pi * G))            # from Friedmann with k=+1
rho_plus_p_dS = sp.simplify(-(Hdot_dS - 1 / a_dS**2) / (4 * sp.pi * G))        # from Hdot equation
out["C_closed_de_Sitter"] = {
    "a(t)": str(a_dS), "H": str(H_dS), "Hdot": str(Hdot_dS),
    "Hdot_at_t=0": str(Hdot_dS.subs(t, 0)),
    "rho": str(rho_dS), "rho_plus_p": str(rho_plus_p_dS),
    "reading": "H goes from <0 to >0 with Hdot > 0 while rho + p = 0 exactly: NEC saturated, not violated; GR, no ghost (cosmological constant)",
}

# ---------------- Part B: Task K background of this repo ----------------
x, kk, ell, aa, x1 = sp.symbols("x k l a x_1", positive=True)
# effective density defined by H^2 = (8 pi G/3) rho_eff - k/a^2 with (8 pi G/3) rho_eff = x/((1+x) l^2)
F = x / (1 + x)                                    # l^2 * (8 pi G / 3) * rho_eff
# radiation: x = x_1 * a^-4  ->  dF/dln a = -4 x F'(x)
dF_dlna = sp.simplify(-4 * x * sp.diff(F, x))
# continuity of the effective fluid: d rho_eff/d ln a = -3 (rho_eff + p_eff)
rho_plus_p_eff = sp.simplify(-dF_dlna / 3)          # in units 3/(8 pi G l^2)
w_eff = sp.simplify(rho_plus_p_eff / F - 1)
rho_plus_3p_eff = sp.simplify(F * (1 + 3 * w_eff))
out["B_repo_K_background"] = {
    "rho_eff_units_3/(8piG l^2)": str(F),
    "rho_eff+p_eff": str(sp.factor(rho_plus_p_eff)),
    "w_eff": str(sp.factor(w_eff)),
    "rho_eff+3p_eff": str(sp.factor(rho_plus_3p_eff)),
    "NEC_eff_sign": "(4/3) x/(1+x)^2 > 0 for all x > 0 : effective NEC holds everywhere",
    "SEC_eff_violated_when": str(sp.solve(sp.factor(rho_plus_3p_eff) < 0, x)),
    "w_eff_limit_x_to_inf": str(sp.limit(w_eff, x, sp.oo)),
    "w_eff_limit_x_to_0": str(sp.limit(w_eff, x, 0)),
    "w_eff_at_x=1": str(w_eff.subs(x, 1)),
}
# bounce radius: x/(1+x) = k l^2/a^2 ; for x_b >> 1 -> a_b -> l (closed de Sitter throat)
ab = sp.symbols("a_b", positive=True)
xb = sp.symbols("x_b", positive=True)
a_b = sp.solve(sp.Eq(xb / (1 + xb), ell**2 / ab**2), ab)[0]
out["B_repo_K_background"]["bounce_radius"] = str(a_b)
out["B_repo_K_background"]["bounce_radius_numeric_km_l=2.2017"] = {
    str(v): float(a_b.subs({ell: 2.2017, xb: v})) for v in (10, 100, 1000, 10**4, 10**8)}
out["B_repo_K_background"]["repo_table_K_report_km"] = {"10": 2.309162, "100": 2.212681, "1000": 2.202801, "10000": 2.201810, "100000000": 2.201700}
# Hdot at the bounce in the repo model: l^2 H^2 = F(x) - k l^2/a^2 ; d/dt: 2 H Hdot l^2 = (dF/dlna + 2 k l^2/a^2) H
Hdot_l2 = sp.simplify(dF_dlna / 2 + ell**2 / aa**2)                 # l^2 Hdot, k = +1
Hdot_b_repo = sp.simplify(Hdot_l2.subs(ell**2 / aa**2, F))           # at bounce k l^2/a^2 = F
out["B_repo_K_background"]["l^2*Hdot_at_bounce"] = str(sp.factor(Hdot_b_repo))
out["B_repo_K_background"]["Hdot_at_bounce_positive_when"] = str(sp.solve(sp.factor(Hdot_b_repo) > 0, x))
out["B_repo_K_background"]["matter"] = "radiation p = rho/3: satisfies NEC, WEC, SEC and DEC; no NEC-violating matter anywhere in Task K"
out["B_reading"] = ("In Task K the bounce is the closed-slicing de Sitter throat of a limiting-curvature (Hayward tower) "
                    "Friedmann equation. Matter obeys all energy conditions; the effective fluid obeys NEC and violates "
                    "only SEC for x > 1. The bounce exists iff x_b > 1 (Hdot_b > 0), matching the repo condition x_b > 1.")

Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
