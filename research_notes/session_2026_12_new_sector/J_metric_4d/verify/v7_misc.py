#!/usr/bin/env python3
"""Verifier: remaining numbers. (1) zero of F_T = h' + 2 Hdot h'' for action A's tower on its own radiation background;
(2) c_T - 1 at BBN and today (conditional, action A); (3) cone failure of Z_3 on a single tensor mode (x = 1/3, exact);
(4) scales M, r_plus."""
from __future__ import annotations

import json
import math
from fractions import Fraction as Fr

import mpmath as mp

import v_engine as V
import v4_tensor_A_Z3 as T3

out = {"script": "v7_misc.py"}
# (1) h = psi/(1-psi) - psi^2 (ell = 1); radiation: x = h(psi), Hdot = -2x/h'
h = lambda p: p / (1 - p) - p * p
hp = lambda p: 1 / (1 - p) ** 2 - 2 * p
hpp = lambda p: 2 / (1 - p) ** 3 - 2
FT = lambda p: hp(p) - 4 * h(p) * hpp(p) / hp(p)
p0 = mp.findroot(FT, 0.19)
out["1_F_T_zero"] = {"psi = ell^2 H^2": float(p0), "x = rho/rho_c": float(h(p0)), "builder": 0.1914}
tab = {}
for x in (1e-4, 0.01, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.99):
    p = mp.findroot(lambda q: h(q) - x, x / (1 + x))
    GT, Hd = hp(p), -2 * x / hp(p)
    F = GT + 2 * Hd * hpp(p)
    # closed forms of v4/v4b for n = 3, 4 only (alpha_3 = -1, alpha_4 = -1/2): leading terms of g2, f4
    g2_34 = -12 * Hd - (48 * p * Hd + 84 * Hd ** 2) / 2
    f4_34 = -12 * Hd - 48 * p * Hd / 2
    tab[str(x)] = {"ell^2 H^2": float(p), "G_T": float(GT), "F_T": float(F), "c_T^2": float(F / GT), "g2 (n=3,4 terms only)": float(g2_34), "f4 (n=3,4 terms only)": float(f4_34)}
out["1_table_from_formula (compare with builder table)"] = tab
rho_c = 1.4292e11
for gs in (61.75, 47.5):
    out[f"1_T_at_F_T_zero_MeV_gstar={gs}"] = (30 * float(h(p0)) * rho_c / (math.pi ** 2 * gs)) ** 0.25
# (2)
x_bbn = math.pi ** 2 / 30 * 10.75 * 1.0 / rho_c
out["2_BBN"] = {"x": x_bbn, "c_T - 1 = -12 x^2": -12 * x_bbn ** 2}
H0 = 67.4 / 3.0856775814913673e19           # 1/s
lH0 = 2.2017 * H0 / 299792.458
Om = 0.315
Hd_over_H0sq = -1.5 * Om
out["2_today"] = {"ell H0/c": lH0, "(c_T^2-1)/(ell H0)^4 = 12 Hdot H^2/H0^4": 12 * Hd_over_H0sq, "c_T - 1": 6 * Hd_over_H0sq * lH0 ** 4,
                  "GW170817 |c_T-1| < 1e-15": abs(6 * Hd_over_H0sq * lH0 ** 4) < 1e-15}
# (3) cone failure of action A on a single tensor mode
V.CAP = 7
H, Hd = Fr(1, 2), Fr(-3, 8)
J = (Fr(41, 100), Fr(-63, 100), Fr(27, 100), Fr(85, 100), Fr(-52, 100), Fr(36, 100))
h1 = T3.build(J, 1, -1, H, Hd)
inv = V.invariants(T3.bg_jet(H, Hd), h1)
pol, rat = V.Z3_density(inv)
true2 = (pol + rat).coef(2)
gen2 = pol.coef(2) + Fr(-9, 4) * Hd * inv["C2"].coef(2)
out["3_Z3_on_single_tensor_mode_x=1/3"] = {"valuation of C3": inv["C3"].v, "eps^0 of Z3 minus spherical value": str((pol + rat).coef(0) - pol.coef(0)),
                                           "true eps^2 coefficient": float(true2), "generic quadratic form on the same jet": float(gen2),
                                           "equal": true2 == gen2}
# (4)
M = 10 * 1.476625 / 2.2017
rp = mp.findroot(lambda r: r ** 3 - 2 * M * r ** 2 + 2 * M, 2 * M)
out["4_scales"] = {"M/ell": M, "M_km": 14.76625, "r_plus/ell": float(rp), "r_plus_km": float(rp) * 2.2017}
print(json.dumps(out, indent=1))
with open("v7_misc.json", "w") as fh:
    json.dump(out, fh, indent=1)
