#!/usr/bin/env python3
"""Claim 3.5: own check of the growth ODE printed in NVG_S8_Tension_Resolution.tex.

Tex eq. (growth), line 61:  D'' + (2/a + Gamma/(aH)) D' - 1.5 Om(a)/a^2 D = 0  (prime = d/da)
Tex eq. line 53:            Gamma/H = A (1 - a),  A = 0.045
Correct GR form (prime = d/da): D'' + (3/a + dlnH/da + Gamma/(aH)) D' - 1.5 Om(a)/a^2 D = 0
"""
import json, math
import numpy as np
from scipy.integrate import solve_ivp

OM = 0.315
A = 0.045

def E2(a): return OM * a**-3 + 1 - OM
def dlnH_da(a): return 0.5 * (-3 * OM * a**-4) / E2(a)
def Om_a(a): return OM * a**-3 / E2(a)

def growth(fric_base, drag, a_ini):
    def rhs(a, y):
        return [y[1], -(fric_base(a) + drag(a) / a) * y[1] + 1.5 * Om_a(a) / a**2 * y[0]]
    s = solve_ivp(rhs, (a_ini, 1.0), [a_ini, 1.0], rtol=1e-10, atol=1e-14, dense_output=True)
    return s

correct = lambda a: 3.0 / a + dlnH_da(a)
printed = lambda a: 2.0 / a
no_drag = lambda a: 0.0
drag_1ma = lambda a: A * (1 - a)       # as printed: maximal at a->0, zero today
drag_a = lambda a: A * a               # what the text describes: zero early, maximal today

out = {"Omega_m": OM, "A": A}

# 1. matter-era growth index of the printed equation (analytic + numeric)
p_printed = (-1 + math.sqrt(1 + 6)) / 2      # p^2 + p - 3/2 = 0
p_correct = 1.0                               # p^2 + p/2 - 3/2 = 0
s = growth(printed, no_drag, 1e-4)
num_index = math.log(s.sol(1e-2)[0] / s.sol(1e-3)[0]) / math.log(10)
s2 = growth(correct, no_drag, 1e-4)
num_index_c = math.log(s2.sol(1e-2)[0] / s2.sol(1e-3)[0]) / math.log(10)
out["matter_era_growth_index"] = {
    "printed_eq_analytic": p_printed, "printed_eq_numeric": num_index,
    "correct_eq_analytic": p_correct, "correct_eq_numeric": num_index_c}

# 2. ratio D_drag/D_nodrag at a=1 for both friction forms, both drag signs, several a_ini
rows = []
for a_ini in (0.005, 1e-3, 1e-4):
    row = {"a_ini": a_ini}
    for fname, f in (("correct", correct), ("printed_2_over_a", printed)):
        d0 = growth(f, no_drag, a_ini).y[0, -1]
        for dname, d in (("A(1-a)", drag_1ma), ("A*a", drag_a)):
            row[f"{fname}|{dname}"] = growth(f, d, a_ini).y[0, -1] / d0
    rows.append(row)
out["ratio_D_drag_over_D_nodrag_at_a1"] = rows

# 3. reproduce the repo figure script arithmetic (explicit Euler, a in [0.005,1], n=2000)
n = 2000
a = np.linspace(0.005, 1.0, n)
dl = np.gradient(np.log(E2(a)), a)
def euler(with_drag):
    D = np.zeros(n); Dp = np.zeros(n); D[0], Dp[0] = a[0], 1.0
    for i in range(n - 1):
        h = a[i + 1] - a[i]
        fr = 3.0 / a[i] + 0.5 * dl[i] + (A * (1 - a[i]) / a[i] if with_drag else 0.0)
        Dpp = -fr * Dp[i] + 1.5 * Om_a(a[i]) / a[i] ** 2 * D[i]
        Dp[i + 1] = Dp[i] + h * Dpp
        D[i + 1] = D[i] + h * Dp[i]
    return D, Dp
D0, Dp0 = euler(False); D1, Dp1 = euler(True)
out["repo_fig_script_euler"] = {
    "ratio_at_a1": D1[-1] / D0[-1],
    "ratio_at_z2": float(np.interp(1/3, a, D1) / np.interp(1/3, a, D0)),
    "ratio_at_z10": float(np.interp(1/11, a, D1) / np.interp(1/11, a, D0)),
    "S8_from_0.836": 0.836 * D1[-1] / D0[-1],
}
# where does the suppression accumulate (correct friction, A(1-a), a_ini=0.005)?
sA = growth(correct, drag_1ma, 0.005); s0 = growth(correct, no_drag, 0.005)
out["suppression_vs_redshift_correct_A(1-a)_aini0.005"] = {
    f"z={z}": float(sA.sol(1/(1+z))[0] / s0.sol(1/(1+z))[0]) for z in (50, 10, 2, 1, 0)}
out["drag_rate_Gamma_over_H"] = {"a=0.005": A * (1 - 0.005), "a=0.5": A * 0.5, "a=1": 0.0}
out["tex_claims"] = {"ratio": 0.93, "S8": 0.777, "0.836*0.93": 0.836 * 0.93}
json.dump(out, open("c35_s8_growth_own.json", "w"), indent=1)
print(json.dumps(out, indent=1))
