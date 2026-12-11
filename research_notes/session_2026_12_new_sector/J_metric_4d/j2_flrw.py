#!/usr/bin/env python3
"""Task J (b): radiation FLRW (k = 0) background of the GH tower, x = rho/rho_c:  ell^2 H^2 = x/(1+x),
ell^2 Hdot = -2x/(1+x)^2.  g = gbar + eps*h (+ eps^2*h2), h arbitrary smooth perturbation (random 2-jet).
Tests D1-D4 of declared.json for action B (lifted blocks, n = 2 term, resummed Hayward) and action A (Z_3, Z_4, Z_5).
Units ell = 1."""
from __future__ import annotations

import json
import random
import time

import mpmath as mp

import j_engine as E
import j_tests as T
from j_tests import f

t0 = time.time()
out = {"script": "j2_flrw.py", "dps": mp.mp.dps, "units": "ell = 1"}
rng = random.Random(2002)
hA = E.random_jet(rng, T.conv)
hB = E.random_jet(rng, T.conv)
dirs = {"A": hA, "B": hB, "A+B": E.add_jets(hA, hB, 1, 1), "A-B": E.add_jets(hA, hB, 1, -1)}
eps_list = ["1e-4", "1e-6", "1e-8", "1e-10", "1e-12"]
E_ = [mp.mpf(e) for e in eps_list]
keysB = ["B_P", "B_Hc", "B_T", "B_K", "B_GR", "B_n2", "B_n3", "B_hayward"]
keysA = ["A_Z3", "A_Z4", "A_Z5"]
keys = keysB + keysA + ["A_Z3_rat", "A_Z4_rat", "A_Z5_rat"]
par = lambda X: abs(X["A+B"] + X["A-B"] - 2 * X["A"] - 2 * X["B"]) / max(abs(v) for v in X.values())
addd = lambda X: abs(X["A+B"] - X["A"] - X["B"]) / max(abs(v) for v in X.values())


def background(x):
    x = mp.mpf(x)
    H2 = x / (1 + x)
    return mp.sqrt(H2), -2 * x / (1 + x) ** 2


def analyse(x, detailed=False):
    H, Hd = background(x)
    bg = T.jet_flrw(H, Hd)
    exact = T.L_B_exact_2d(*T.flrw_2d_values(H, Hd))
    exact["B_GR"] = 6 * (Hd + 2 * H * H)
    # the expansion parameter must be small compared with the background curvature (~x): scale eps for tiny x
    s_ = min(mp.mpf(1), 100 * mp.mpf(x))
    eps_here = [mp.mpf(e) * s_ for e in eps_list]
    sc = {n: T.scan(bg, h, keys, eps_here) for n, h in dirs.items()}
    res = {"x": f(x, 6), "ell*H": f(H), "ell^2*Hdot": f(Hd), "eps_scale": f(s_, 3)}
    for k in keysB + keysA:
        L0 = exact[k]
        co = {n: T.coefficients(sc[n][k], L0) for n in dirs}  # ordered from large eps to small eps
        last = {n: co[n][-1] for n in dirs}
        prev = {n: co[n][-3] for n in dirs}
        # D1
        d1 = max(abs(last[n]["even_mean"] - L0) / max(abs(L0), mp.mpf("1e-30")) for n in dirs)
        # D2
        L1 = {n: last[n]["L1"] for n in dirs}
        d2_conv = max(T.rel(last[n]["L1"], prev[n]["L1"]) for n in dirs)
        d2_add = addd(L1)
        # D3 (only meaningful if D1 passes)
        Q = {n: last[n]["Q"] for n in dirs}
        d3_conv = max(T.rel(last[n]["Q"], prev[n]["Q"]) for n in dirs)
        d3_par = par(Q)
        entry = {"exact_spherical_value_L0": f(L0),
                 "D1_max_rel_dev_of_limit_from_L0": f(d1, 4), "D1_pass": bool(d1 < mp.mpf("1e-6")),
                 "D2_L1": {n: f(L1[n]) for n in dirs}, "D2_L1_change_between_3rd_and_5th_eps": f(d2_conv, 4),
                 "D2_additivity_defect": f(d2_add, 4), "D2_pass": bool(d2_add < mp.mpf("1e-6") and d2_conv < mp.mpf("1e-4")),
                 "D3_Q": {n: f(Q[n]) for n in dirs}, "D3_Q_change_between_3rd_and_5th_eps": f(d3_conv, 4),
                 "D3_parallelogram_defect": f(d3_par, 4),
                 "D3_pass": bool(d3_par < mp.mpf("1e-6") and d3_conv < mp.mpf("1e-4"))}
        entry["generic_grade"] = "DEFINED_generic" if (entry["D1_pass"] and entry["D2_pass"] and entry["D3_pass"]) else "UNDEFINED_STRONG"
        if detailed:
            entry["scan_direction_A"] = [{"eps": f(c["eps"], 3), "even_mean": f(c["even_mean"], 15), "L1": f(c["L1"], 15), "Q": f(c["Q"], 15)}
                                         for c in co["A"]]
        res[k] = entry
    # predicted generic limits of the rational terms of action A
    e = eps_here[-2]
    pr = {}
    for n in dirs:
        inv = T.eval_dir(bg, dirs[n], e)["inv"]
        Rb = 6 * (Hd + 2 * H * H)
        pr[n] = {"Z3_rat/eps^2": f(sc[n]["A_Z3_rat"][e][0] / e ** 2), "predicted -(9/4) Hdot W2/eps^2": f(-mp.mpf(9) / 4 * Hd * inv["W2"] / e ** 2),
                 "Z4_rat/eps^2": f(sc[n]["A_Z4_rat"][e][0] / e ** 2),
                 "predicted -(3/2) Hdot (4 WZZ + Rbar W2/2)/eps^2": f(-mp.mpf(3) / 2 * Hd * (4 * inv["WZZ"] + Rb * inv["W2"] / 2) / e ** 2),
                 "W3/eps^3": f(inv["W3"] / e ** 3), "WZZ/eps^2": f(inv["WZZ"] / e ** 2), "W2/eps^2": f(inv["W2"] / e ** 2)}
    res["A_rational_terms_generic_limit"] = pr
    return res, sc, bg


main, sc_main, bg_main = analyse("0.3", detailed=True)
out["x=0.3_detailed"] = main
print(json.dumps(main, indent=1), flush=True)

summary = {}
for x in ("1e-6", "1e-3", "0.1", "0.3", "0.5", "0.7", "0.9", "0.99"):
    r, _, _ = analyse(x)
    summary[x] = {k: {"grade": r[k]["generic_grade"], "D1": r[k]["D1_pass"], "D2": r[k]["D2_pass"], "D3": r[k]["D3_pass"],
                      "D1_dev": r[k]["D1_max_rel_dev_of_limit_from_L0"], "D2_add": r[k]["D2_additivity_defect"],
                      "D3_par": r[k]["D3_parallelogram_defect"]} for k in keysB + keysA}
    print(x, {k: summary[x][k]["grade"] for k in summary[x]}, round(time.time() - t0, 1), flush=True)
out["summary_over_x"] = summary

# ------------------------------------------------------------------------------------------------ D4: single tensor mode
H, Hd = background("0.3")


def tensor_jet(A0, At, Az, Att, Atz, Azz):
    """h_xx = -h_yy = a(t)^2 A(t,z) at a(t0) = 1 (transverse traceless '+' mode travelling along z, off shell)."""
    g0, g1, g2 = E.empty_jet(4, zero=mp.mpf(0))
    for i, s in ((1, 1), (2, -1)):
        g0[i][i] = s * A0
        g1[i][i][0] = s * (2 * H * A0 + At)
        g1[i][i][3] = s * Az
        g2[i][i][0][0] = s * ((2 * Hd + 4 * H * H) * A0 + 4 * H * At + Att)
        g2[i][i][0][3] = g2[i][i][3][0] = s * (2 * H * Az + Atz)
        g2[i][i][3][3] = s * Azz
    return g0, g1, g2


hT = tensor_jet(*[mp.mpf(v) for v in ("0.41", "-0.63", "0.27", "0.85", "-0.52", "0.36")])
rng3 = random.Random(3003)
h2a = E.random_jet(rng3, T.conv)
h2b = E.random_jet(rng3, T.conv)
exact = T.L_B_exact_2d(*T.flrw_2d_values(H, Hd))
d4 = {}
keysD4 = ["A_Z3", "A_Z4", "A_Z5", "B_P", "B_n2", "B_hayward"]
for tag, h2 in (("no_h2", None), ("h2a", h2a), ("h2b", h2b)):
    rows = {}
    for e in ("1e-6", "1e-9", "1e-12"):
        em = mp.mpf(e)
        p = T.eval_dir(bg_main, hT, em, h2)
        m = T.eval_dir(bg_main, hT, -em, h2)
        rows[e] = {k: {"even_mean": f((p[k] + m[k]) / 2, 15), "Q": f(((p[k] + m[k]) / 2 - exact[k]) / em ** 2), "L1": f((p[k] - m[k]) / (2 * em))} for k in keysD4}
        rows[e]["W3/eps^3"] = f(p["inv"]["W3"] / em ** 3, 6)
        rows[e]["W3/eps^4"] = f(p["inv"]["W3"] / em ** 4, 6)
        rows[e]["W2/eps^2"] = f(p["inv"]["W2"] / em ** 2, 6)
    d4[tag] = rows
out["D4_single_tensor_mode_x=0.3"] = d4
# generic-direction quadratic form evaluated at the tensor jet by polarisation: Q(hT) = [Q(g+hT) + Q(g-hT) - 2Q(g)]/2
pol = {}
e = mp.mpf("1e-10")
for k in ("A_Z3", "A_Z4"):
    def Qgen(h):
        p = T.eval_dir(bg_main, h, e)
        m = T.eval_dir(bg_main, h, -e)
        return ((p[k] + m[k]) / 2 - exact[k]) / e ** 2
    vals = []
    for g_ in (hA, hB):
        vals.append((Qgen(E.add_jets(g_, hT, 1, 1)) + Qgen(E.add_jets(g_, hT, 1, -1)) - 2 * Qgen(g_)) / 2)
    pol[k] = {"Q_generic(hT) via A": f(vals[0]), "Q_generic(hT) via B": f(vals[1]),
              "direct eps^2 coefficient on the tensor ray (no h2)": d4["no_h2"]["1e-9"][k]["Q"],
              "with h2a": d4["h2a"]["1e-9"][k]["Q"], "with h2b": d4["h2b"]["1e-9"][k]["Q"]}
# the linear response to h2 in an analytic theory would be L1[h2]: compare
out["D4_polarisation_vs_direct"] = pol
l1 = {}
for k in ("A_Z3", "A_Z4"):
    l1[k] = {}
    for tag, h2 in (("h2a", h2a), ("h2b", h2b)):
        p = T.eval_dir(bg_main, h2, e)
        m = T.eval_dir(bg_main, h2, -e)
        l1[k][tag] = f((p[k] - m[k]) / (2 * e))
out["D4_L1_of_h2 (what an analytic theory would add to the eps^2 coefficient)"] = l1

out["seconds"] = round(time.time() - t0, 1)
with open("j2_flrw.json", "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps({k: out[k] for k in ("D4_single_tensor_mode_x=0.3", "D4_polarisation_vs_direct", "D4_L1_of_h2 (what an analytic theory would add to the eps^2 coefficient)")}, indent=1))
print("seconds", out["seconds"])
