#!/usr/bin/env python3
"""Task J (a): Minkowski background.  g = eta + eps*h, h = arbitrary smooth perturbation (random 2-jet).
Action B: GR part, n = 2 term (order ell^2) and resummed Hayward functions.  Action A: Z_(3), Z_(4), Z_(5).
Tests D1-D4 of declared.json.  Units ell = 1."""
from __future__ import annotations

import json
import random
import time

import mpmath as mp

import j_engine as E
import j_tests as T
from j_tests import f

t0 = time.time()
out = {"script": "j1_minkowski.py", "dps": mp.mp.dps, "units": "ell = 1"}
bg = T.jet_minkowski()
rng = random.Random(1001)
hA = E.random_jet(rng, T.conv)
hB = E.random_jet(rng, T.conv)
dirs = {"A": hA, "B": hB, "A+B": E.add_jets(hA, hB, 1, 1), "A-B": E.add_jets(hA, hB, 1, -1)}
eps_list = ["1e-3", "1e-5", "1e-7", "1e-9", "1e-11"]
keys = ["B_GR", "B_P", "B_n2", "B_n2_logcoef", "B_n2_nolog", "B_liftedGB", "B_hayward_minus_R", "A_Z3", "A_Z4", "A_Z5"]

sc = {}
invs = {}
for name, h in dirs.items():
    sc[name] = T.scan(bg, h, keys, eps_list)
    invs[name] = {e: T.eval_dir(bg, h, mp.mpf(e))["inv"] for e in eps_list}
    print("scanned", name, round(time.time() - t0, 1), flush=True)

E_ = [mp.mpf(e) for e in eps_list]

# 1. GR part of action B is identically the Ricci scalar
gr = max(abs(sc[n]["B_GR"][e][0] - invs[n][str_e]["R"]) / abs(invs[n][str_e]["R"]) for n in dirs for e, str_e in zip(E_, eps_list))
out["B_GR_part_minus_R_max_rel"] = f(gr, 3)

# 2. action B, n = 2 term: L/eps^2 as a function of eps
tab = {}
for n in dirs:
    rows = []
    for e in E_:
        p, m = sc[n]["B_n2"][e]
        rows.append({"eps": f(e, 3), "L_n2/eps^2 (+eps)": f(p / e ** 2), "L_n2/eps^2 (-eps)": f(m / e ** 2),
                     "logcoef/eps^2": f(sc[n]["B_n2_logcoef"][e][0] / e ** 2), "nolog/eps^2": f(sc[n]["B_n2_nolog"][e][0] / e ** 2),
                     "P/eps": f(sc[n]["B_P"][e][0] / e), "GB/eps^2": f(invs[n][f(e, 3) if False else eps_list[E_.index(e)]]["GB"] / e ** 2)})
    tab[n] = rows
out["B_n2_scan"] = tab
e_s = E_[-1]
e_b = E_[-3]
Q = {n: sc[n]["B_n2"][e_s][0] / e_s ** 2 for n in dirs}
Qb = {n: sc[n]["B_n2"][e_b][0] / e_b ** 2 for n in dirs}
C = {n: sc[n]["B_n2_logcoef"][e_s][0] / e_s ** 2 for n in dirs}
NL = {n: sc[n]["B_n2_nolog"][e_s][0] / e_s ** 2 for n in dirs}
P1 = {n: sc[n]["B_P"][e_s][0] / e_s for n in dirs}
GB2 = {n: invs[n][eps_list[-1]]["GB"] / e_s ** 2 for n in dirs}
LG = {n: sc[n]["B_liftedGB"][e_s][0] / e_s ** 2 for n in dirs}
out["B_n2_D3"] = {
    "growth_of_L/eps^2_per_decade_of_eps": {n: f((Q[n] - Qb[n]) / 4, 10) for n in dirs},
    "expected_if_log: -logcoef*ln(10)": {n: f(-C[n] * mp.log(10), 10) for n in dirs},
    "relative_change_between_eps=1e-7_and_1e-11": {n: f(T.rel(Q[n], Qb[n]), 4) for n in dirs},
    "limit_exists": False if max(T.rel(Q[n], Qb[n]) for n in dirs) > mp.mpf("1e-4") else True,
}
par = lambda X: abs(X["A+B"] + X["A-B"] - 2 * X["A"] - 2 * X["B"]) / max(abs(v) for v in X.values())
out["B_n2_structure"] = {
    "P/eps (lifted psi, first order)": {n: f(P1[n]) for n in dirs},
    "P_additivity_defect |P1(A+B)-P1(A)-P1(B)|/max": f(abs(P1["A+B"] - P1["A"] - P1["B"]) / max(abs(v) for v in P1.values()), 6),
    "logcoef/eps^2": {n: f(C[n]) for n in dirs},
    "-GB/(2 eps^2)  (value of the log coefficient in the spherical sector)": {n: f(-GB2[n] / 2) for n in dirs},
    "logcoef/(-GB/2)": {n: f(C[n] / (-GB2[n] / 2)) for n in dirs},
    "liftedGB/(GB/4)  (1 would mean the Lambda' term is topological off-sphere)": {n: f(LG[n] / (GB2[n] / 4)) for n in dirs},
    "parallelogram_defect_logcoef": f(par(C), 6),
    "parallelogram_defect_nolog_part": f(par(NL), 6),
    "parallelogram_defect_GB (control, must be ~0)": f(par(GB2), 6),
}
# sign of lifted psi on random directions (ln P is complex if P < 0)
rng2 = random.Random(77)
neg = 0
ntry = 40
for i in range(ntry):
    h = E.random_jet(rng2, T.conv)
    if T.eval_dir(bg, h, mp.mpf("1e-6"))["B_P"] < 0:
        neg += 1
out["B_sign_of_lifted_psi"] = {"random_directions": ntry, "with_P<0 (ln P complex; ln|P| used in the scans)": neg}

# 3. resummed Hayward action B minus R
out["B_hayward_minus_R_over_eps^2"] = {n: {eps_list[i]: f(sc[n]["B_hayward_minus_R"][E_[i]][0] / E_[i] ** 2) for i in range(len(E_))} for n in dirs}

# 4. action A: orders
out["A_scaling"] = {n: {eps_list[i]: {"Z3/eps^3": f(sc[n]["A_Z3"][E_[i]][0] / E_[i] ** 3), "Z4/eps^4": f(sc[n]["A_Z4"][E_[i]][0] / E_[i] ** 4),
                                       "Z5/eps^5": f(sc[n]["A_Z5"][E_[i]][0] / E_[i] ** 5)} for i in range(len(E_))} for n in dirs}
Z33 = {n: sc[n]["A_Z3"][e_s][0] / e_s ** 3 for n in dirs}
out["A_Z3_cubic_is_not_a_cubic_form"] = {
    "note": "a cubic form satisfies C(A+B) - C(A-B) - 2C(B) = 6 C(A,A,B) and the 4-point identity C(A+2B) - 3C(A+B) + 3C(A) - C(A-B) = 6C(B); tested below",
}
hA2B = E.add_jets(hA, hB, 1, 2)
zA2B = T.eval_dir(bg, hA2B, e_s)["A_Z3"] / e_s ** 3
lhs = zA2B - 3 * Z33["A+B"] + 3 * Z33["A"] - Z33["A-B"]
out["A_Z3_cubic_is_not_a_cubic_form"]["third_difference"] = f(lhs)
out["A_Z3_cubic_is_not_a_cubic_form"]["6*C(B)"] = f(6 * Z33["B"])
out["A_Z3_cubic_is_not_a_cubic_form"]["relative_defect"] = f(abs(lhs - 6 * Z33["B"]) / max(abs(lhs), abs(6 * Z33["B"])), 6)
out["A_quadratic_action_on_Minkowski"] = "Z_(n>=3) = O(eps^3): the quadratic action of action A on Minkowski is exactly the Einstein-Hilbert one (Z_(2) is Gauss-Bonnet)."

# 5. D4: single plane wave h_xx = -h_yy = F(t - z) (exact Rosen-form plane wave), jets with random F, F', F''
def plane_wave_jet(F0, F1, F2):
    g0, g1, g2 = E.empty_jet(4, zero=mp.mpf(0))
    for i, s in ((1, 1), (2, -1)):
        g0[i][i] = s * F0
        g1[i][i][0] = s * F1
        g1[i][i][3] = -s * F1
        g2[i][i][0][0] = s * F2
        g2[i][i][3][3] = s * F2
        g2[i][i][0][3] = g2[i][i][3][0] = -s * F2
    return g0, g1, g2


pw = plane_wave_jet(mp.mpf("0.37"), mp.mpf("-0.81"), mp.mpf("0.59"))
res = {}
for e in ("1e-3", "1e-6"):
    inv = T.eval_dir(bg, pw, mp.mpf(e))["inv"]
    Wn = max(abs(x) for row in E.curvature_pieces(*E.add_jets(bg, pw, 1, mp.mpf(e)), T.HALF, T.ONE)["Wd"] for r2 in row for r3 in r2 for x in r3)
    res[e] = {"max|W_abcd|": f(Wn, 6), "W2/max|W|^2": f(inv["W2"] / Wn ** 2, 3), "W3/max|W|^3": f(inv["W3"] / Wn ** 3, 3),
              "Z2/max|W|^2": f(inv["Z2"] / Wn ** 2, 3), "D_actionA/max|W|^5": f((inv["WZZ"] * inv["W2"] - 2 * inv["W3"] * inv["Z2"]) / Wn ** 5, 3)}
out["D4_single_plane_wave_invariants"] = res
out["D4_single_plane_wave_comment"] = ("W2 and W3 vanish to working precision (type N): I_C3/I_C2 is 0/0 exactly on a single plane wave; "
                                        "the lifted psi, eta, tau, R2d of action B and the rational terms of action A are undefined there.")
# approach the plane wave from two different generic sides
app = {}
for tag, hgen in (("via A", hA), ("via B", hB)):
    rows = {}
    for dl in ("1e-2", "1e-4", "1e-6"):
        h = E.add_jets(pw, hgen, 1, mp.mpf(dl))
        p = T.eval_dir(bg, h, mp.mpf("1e-6"))
        rows[dl] = {"P/eps": f(p["B_P"] / mp.mpf("1e-6")), "B_n2_logcoef/eps^2": f(p["B_n2_logcoef"] / mp.mpf("1e-12")),
                    "A_Z3/eps^3": f(p["A_Z3"] / mp.mpf("1e-18"))}
    app[tag] = rows
out["D4_approach_to_plane_wave (h = wave + delta*generic, eps = 1e-6)"] = app

out["grades"] = {
    "B_n2_term": "UNDEFINED_STRONG" if not out["B_n2_D3"]["limit_exists"] else "see numbers",
    "A": "quadratic action = GR (defined); cubic order non-analytic",
}
out["seconds"] = round(time.time() - t0, 1)
with open("j1_minkowski.json", "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
