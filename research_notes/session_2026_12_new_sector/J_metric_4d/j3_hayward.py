#!/usr/bin/env python3
"""Task J (c): Hayward exterior, M = 10 Msun, ell = 2.2017 km (units ell = 1, G = c = 1).
g = gbar + eps*h; h = generic smooth perturbation (random 2-jet) or axial axisymmetric perturbation
(h_t_phi, h_r_phi depending on t, r, theta).  Tests D1-D3 for action B (n = 2 term, resummed Hayward) and
action A (Z_3, Z_4, Z_5).  Schwarzschild with the same mass is included for comparison."""
from __future__ import annotations

import json
import random
import time

import mpmath as mp

import j_engine as E
import j_tests as T
from j_tests import f

t0 = time.time()
ELL_KM = mp.mpf("2.2017")
GMSUN_KM = mp.mpf("1.476625")
M = 10 * GMSUN_KM / ELL_KM
out = {"script": "j3_hayward.py", "dps": mp.mp.dps, "units": "ell = 1", "M/ell": f(M), "M_km": f(10 * GMSUN_KM)}
rp = mp.findroot(lambda r: r ** 3 - 2 * M * r ** 2 + 2 * M, 2 * M)
out["r_plus/ell"] = f(rp)
out["r_plus_km"] = f(rp * ELL_KM)

rng = random.Random(4004)
gA = E.random_jet(rng, T.conv)
gB = E.random_jet(rng, T.conv)
ax_mask = lambda a, b: (a, b) in ((0, 3), (1, 3))
aA = E.random_jet(rng, T.conv, mask=ax_mask, coords=[0, 1, 2])
aB = E.random_jet(rng, T.conv, mask=ax_mask, coords=[0, 1, 2])
families = {"generic": {"A": gA, "B": gB, "A+B": E.add_jets(gA, gB, 1, 1), "A-B": E.add_jets(gA, gB, 1, -1)},
            "axial": {"A": aA, "B": aB, "A+B": E.add_jets(aA, aB, 1, 1), "A-B": E.add_jets(aA, aB, 1, -1)}}
base_eps = ["1e-4", "1e-6", "1e-8", "1e-10", "1e-12"]
keys = ["B_P", "B_K", "B_T", "B_Hc", "B_n2", "B_hayward", "A_Z3", "A_Z4", "A_Z5"]
_mx = lambda X: max(max(abs(v) for v in X.values()), mp.mpf("1e-60"))
par = lambda X: abs(X["A+B"] + X["A-B"] - 2 * X["A"] - 2 * X["B"]) / _mx(X)
addd = lambda X: abs(X["A+B"] - X["A"] - X["B"]) / _mx(X)


def run(label, fvals, r):
    fv, f1, f2 = fvals
    bg = T.jet_static(fv, f1, f2, r)
    exact = T.L_B_exact_2d(*T.static_2d_values(fv, f1, f2, r))
    curv = M / r ** 3
    # perturbation components are in coordinate basis; scale eps so that the induced curvature << background curvature
    eps = [mp.mpf(e) * curv for e in base_eps]
    res = {"r/ell": f(r), "r_km": f(r * ELL_KM), "f": f(fv), "ell^2*psi": f((1 - fv) / r ** 2), "background_curvature_M/r^3": f(curv, 6)}
    for fam, dirs in families.items():
        sc = {n: T.scan(bg, h, keys, eps) for n, h in dirs.items()}
        fres = {}
        for k in keys:
            L0 = exact[k]
            co = {n: T.coefficients(sc[n][k], L0) for n in dirs}
            lim = {n: co[n][-1]["even_mean"] for n in dirs}
            limprev = {n: co[n][-3]["even_mean"] for n in dirs}
            d1 = max(abs(lim[n] - L0) / abs(L0) for n in dirs)
            d1_conv = max(T.rel(lim[n], limprev[n]) for n in dirs)
            L1 = {n: co[n][-1]["L1"] for n in dirs}
            L1p = {n: co[n][-3]["L1"] for n in dirs}
            # second order around the direction's own limit value (only meaningful if D1 passes)
            Q = {n: co[n][-1]["Q"] for n in dirs}
            Qp = {n: co[n][-3]["Q"] for n in dirs}
            e = {"spherical_value_L0": f(L0), "limit_eps_to_0_per_direction": {n: f(lim[n]) for n in dirs},
                 "limit_converged_rel": f(d1_conv, 3), "D1_max_rel_dev_from_L0": f(d1, 4), "D1_pass": bool(d1 < mp.mpf("1e-6")),
                 "L1_per_direction": {n: f(L1[n]) for n in dirs}, "L1_converged_rel": f(max(T.rel(L1[n], L1p[n]) for n in dirs), 3),
                 "D2_additivity_defect": f(addd(L1), 4)}
            e["D2_pass"] = bool(e["D1_pass"] and addd(L1) < mp.mpf("1e-6") and max(T.rel(L1[n], L1p[n]) for n in dirs) < mp.mpf("1e-4"))
            if e["D1_pass"]:
                e["Q_per_direction"] = {n: f(Q[n]) for n in dirs}
                e["Q_converged_rel"] = f(max(T.rel(Q[n], Qp[n]) for n in dirs), 3)
                e["D3_parallelogram_defect"] = f(par(Q), 4)
                e["D3_pass"] = bool(par(Q) < mp.mpf("1e-6") and max(T.rel(Q[n], Qp[n]) for n in dirs) < mp.mpf("1e-4"))
            else:
                e["D3_pass"] = False
            e["grade"] = "DEFINED" if (e["D1_pass"] and e["D2_pass"] and e["D3_pass"]) else "UNDEFINED_STRONG"
            e["first_failed_test"] = "none" if e["grade"] == "DEFINED" else ("D1" if not e["D1_pass"] else ("D2" if not e["D2_pass"] else "D3"))
            fres[k] = e
        res[fam] = fres
    return res


points = {"1.05 r_plus": mp.mpf("1.05") * rp, "3 GM": 3 * M, "10 GM": 10 * M}
hay = {}
for name, r in points.items():
    hay[name] = run("hayward", T.hayward(M, r), r)
    print(name, {fam: {k: (hay[name][fam][k]["grade"], hay[name][fam][k]["first_failed_test"]) for k in keys} for fam in families}, round(time.time() - t0, 1), flush=True)
out["hayward"] = hay
r = 3 * M
fS = (1 - 2 * M / r, 2 * M / r ** 2, -4 * M / r ** 3)
out["schwarzschild_r=3GM"] = run("schwarzschild", fS, r)
print("schw", {fam: {k: (out["schwarzschild_r=3GM"][fam][k]["grade"], out["schwarzschild_r=3GM"][fam][k]["first_failed_test"]) for k in keys} for fam in families}, flush=True)

out["seconds"] = round(time.time() - t0, 1)
with open("j3_hayward.json", "w") as fh:
    json.dump(out, fh, indent=1)
show = out["hayward"]["3 GM"]
for fam in families:
    for k in ("B_P", "B_n2", "B_hayward", "A_Z3"):
        print(fam, k, json.dumps(show[fam][k], indent=0))
for fam in families:
    for k in ("B_P", "B_hayward", "A_Z3"):
        print("SCHW", fam, k, json.dumps(out["schwarzschild_r=3GM"][fam][k], indent=0))
