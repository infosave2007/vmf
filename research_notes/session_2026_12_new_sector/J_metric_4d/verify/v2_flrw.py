#!/usr/bin/env python3
"""Verifier (b): radiation FLRW background of the GH tower.  Exact series in eps over the rationals.
 (i)  x = 0.3 exactly, in a rescaled time coordinate tau = H t (so that all jets are rational: g_tautau = -1/H^2 = -13/3);
      fresh directions.  D1, D2, D3 for the lifted psi, the n = 2 term and the resummed Hayward Lagrangian (action B),
      and for Z_3 of action A (with the formula for its rational part).
 (ii) x = 1/3 (H = 1/2, Hdot = -3/8, rational in cosmic time): the builder's directions (seed 2002) through BOTH engines.
 (iii) single tensor mode A(t, z) at x = 0.3: limit value of the Lagrangian with and without a second-order term.
"""
from __future__ import annotations

import json
import math
import random
import sys
from fractions import Fraction as Fr

import v_engine as V

out = {"script": "v2_flrw.py", "CAP": V.CAP}
par = lambda X: float(abs(X["A+B"] + X["A-B"] - 2 * X["A"] - 2 * X["B"]) / max(abs(v) for v in X.values()))
addd = lambda X: float(abs(X["A+B"] - X["A"] - X["B"]) / max(abs(v) for v in X.values()))


def flrw_jet(gtt, adot, a2ddot_half):
    """-|gtt| dtau^2 + a^2 dx^2 at a = 1: d_tau g_ii = 2 adot, d_tau^2 g_ii = 2 (adot^2 + a addot) =: 2*a2ddot_half."""
    bg = V.zero_jet()
    bg[0][0][0] = Fr(gtt)
    for i in (1, 2, 3):
        bg[0][i][i] = Fr(1)
        bg[1][i][i][0] = 2 * Fr(adot)
        bg[2][i][i][0][0] = 2 * Fr(a2ddot_half)
    return bg


def sph_values(H2, Hd):
    """(R2d, eta, tau, psi) of flat FLRW (from v0_reduction.json, B_flrw_blocks_at_N=1, k = 0)."""
    return 2 * (Hd + H2), -(Hd + 2 * H2), (Hd + H2) ** 2 + H2 ** 2, H2


def L_hayward_sph(R2, eta, tau, psi):
    P = float(psi)
    lg = math.log(abs((1 - P) / P))
    H2f = 2 * P * (1 - 3 * P) / (1 - P) ** 2
    H3f = 4 / (1 - P) ** 2
    H4 = 1 - P / (1 - P) + 2 * P * lg
    H4p = -1 / (1 - P) ** 2 + 2 * lg - 2 / (1 - P)
    return H2f - H3f * float(eta) + H4 * float(R2) + 2 * H4p * float(eta ** 2 - tau)


def L_n2_sph(R2, eta, tau, psi):
    P, Hc, T, K = float(psi), float(eta), float(tau), float(R2)
    return -2 * P * P - 8 * P * Hc - P * K - 6 * (Hc ** 2 - T) - (2 * P * K + 4 * (Hc ** 2 - T)) * math.log(P)


def analyse(bg, h, h2=None):
    inv = V.invariants(bg, h, h2)
    bl = V.blocks(inv)
    P = bl["P"]
    res = {"inv": inv, "bl": bl, "P": P}
    if P.v == 0:
        La, Lb, P0 = V.hayward_parts(bl)
        lam = math.log(abs(float((1 - P0) / P0)))
        res["hay"] = [float(La.coef(k)) + lam * float(Lb.coef(k)) for k in range(3)]
        nolog, logcoef = V.n2_parts(bl)
        n2 = nolog + logcoef * P.log1p_rel()
        lp = math.log(abs(float(P0)))
        res["n2"] = [float(n2.coef(k)) + lp * float(logcoef.coef(k)) for k in range(3)]
        res["Pc"] = [P.coef(k) for k in range(3)]
    return res


def generic_block(bg, dirs, H2, Hd, tag):
    sph = sph_values(H2, Hd)
    L0h = L_hayward_sph(*sph)
    L0n = L_n2_sph(*sph)
    A = {n: analyse(bg, h) for n, h in dirs.items()}
    d = {"spherical values": {"psi": float(H2), "L_hayward": L0h, "L_n2": L0n}}
    for key, L0 in (("hay", L0h), ("n2", L0n)):
        d[key] = {
            "limit (eps^0) per direction": {n: a[key][0] for n, a in A.items()},
            "D1 max rel dev from spherical value": max(abs(a[key][0] - L0) / abs(L0) for a in A.values()),
            "first order per direction": {n: a[key][1] for n, a in A.items()},
            "D2 additivity defect": addd({n: a[key][1] for n, a in A.items()}),
            "second order Q per direction": {n: a[key][2] for n, a in A.items()},
            "D3 parallelogram defect": par({n: a[key][2] for n, a in A.items()}),
        }
    d["lifted psi"] = {
        "P0 - H^2 (exact)": {n: str(a["Pc"][0] - H2) for n, a in A.items()},
        "P1 per direction": {n: float(a["Pc"][1]) for n, a in A.items()},
        "D2 additivity defect": addd({n: a["Pc"][1] for n, a in A.items()}),
        "D3 parallelogram defect": par({n: a["Pc"][2] for n, a in A.items()}),
    }
    # action A: Z_3
    z = {}
    for n, a in A.items():
        pol, rat = V.Z3_density(a["inv"])
        inv = a["inv"]
        z[n] = {"Z3": pol + rat, "rat": rat, "pred": Fr(-9, 4) * Hd * inv["C2"].coef(2),
                "Z3bar/Z2bar - Hdot": inv["Z3"].coef(0) / inv["Z2"].coef(0) - Hd}
    R2, eta, tau, psi = sph
    Z3sph = 6 * psi ** 3 + 12 * psi ** 2 * eta + 3 * psi ** 2 * R2 - 12 * psi * (tau - eta ** 2)
    d["action A Z_3"] = {
        "Z3 eps^0 - 2D formula (exact)": {n: str(v["Z3"].coef(0) - Z3sph) for n, v in z.items()},
        "D2 additivity defect of first order": addd({n: v["Z3"].coef(1) for n, v in z.items()}),
        "D3 parallelogram defect of second order": par({n: v["Z3"].coef(2) for n, v in z.items()}),
        "rational part: orders 0, 1 (exact)": {n: [str(v["rat"].coef(0)), str(v["rat"].coef(1))] for n, v in z.items()},
        "rational part eps^2 minus -(9/4) Hdot C2_2 (exact)": {n: str(v["rat"].coef(2) - v["pred"]) for n, v in z.items()},
        "Z3bar/Z2bar - Hdot (exact)": {n: str(v["Z3bar/Z2bar - Hdot"]) for n, v in z.items()},
        "Q per direction": {n: float(v["Z3"].coef(2)) for n, v in z.items()},
    }
    out[tag] = d
    print(tag, json.dumps(d, indent=1), flush=True)
    return A


# ---------------------------------------------------------------- (i) x = 0.3, tau = H t
x = Fr(3, 10)
H2 = x / (1 + x)                  # 3/13
Hd = -2 * x / (1 + x) ** 2        # -60/169
gtt = -1 / H2
bg03 = flrw_jet(gtt, 1, 1 + (Hd + H2) / H2)    # (a'^2 + a a'') in tau: 1 + (Hdot + H^2)/H^2
rng = random.Random(777)
hA = V.rand_jet(rng)
hB = V.rand_jet(rng)
dirs = {"A": hA, "B": hB, "A+B": V.comb(hA, hB), "A-B": V.comb(hA, hB, 1, -1)}
generic_block(bg03, dirs, H2, Hd, "i_x=0.3_verifier_directions")

# ---------------------------------------------------------------- (ii) x = 1/3, builder's directions, both engines
sys.path.insert(0, "..")
import mpmath as mp  # noqa: E402
import j_engine as BE  # noqa: E402
import j_tests as BT  # noqa: E402

x = Fr(1, 3)
H2 = x / (1 + x)                  # 1/4
Hd = -2 * x / (1 + x) ** 2        # -3/8
bg13 = flrw_jet(-1, Fr(1, 2), 2 * H2 + Hd)     # cosmic time: d_t^2 g_ii = 2(2H^2 + Hdot)
rngb = random.Random(2002)
bA = BE.random_jet(rngb, lambda v: Fr(v))
bB = BE.random_jet(rngb, lambda v: Fr(v))
dirsb = {"A": bA, "B": bB, "A+B": V.comb(bA, bB), "A-B": V.comb(bA, bB, 1, -1)}
Aser = generic_block(bg13, dirsb, H2, Hd, "ii_x=1/3_builder_directions_verifier_engine")
# builder engine, numerical limits, same input
Hm, Hdm = mp.mpf(1) / 2, -mp.mpf(3) / 8
bgB = BT.jet_flrw(Hm, Hdm)
exact = BT.L_B_exact_2d(*BT.flrw_2d_values(Hm, Hdm))
cmpd = {}
e = mp.mpf("1e-12")
for n, h in dirsb.items():
    hm = BT.mpjet(tuple([[x_ for x_ in row] for row in part] for part in h)) if False else None
    conv = lambda part: part
    hj = ([[mp.mpf(v.numerator) / v.denominator for v in row] for row in h[0]],
          [[[mp.mpf(v.numerator) / v.denominator for v in r2] for r2 in r1] for r1 in h[1]],
          [[[[mp.mpf(v.numerator) / v.denominator for v in r3] for r3 in r2] for r2 in r1] for r1 in h[2]])
    p = BT.eval_dir(bgB, hj, e)
    m = BT.eval_dir(bgB, hj, -e)
    row = {}
    for kb, kv in (("B_hayward", "hay"), ("B_n2", "n2")):
        Qb = ((p[kb] + m[kb]) / 2 - exact[kb]) / e ** 2
        L1b = (p[kb] - m[kb]) / (2 * e)
        row[kb] = {"builder Q": float(Qb), "verifier Q": Aser[n][kv][2], "builder L1": float(L1b), "verifier L1": Aser[n][kv][1]}
    row["B_P first order"] = {"builder": float((p["B_P"] - m["B_P"]) / (2 * e)), "verifier": float(Aser[n]["Pc"][1])}
    cmpd[n] = row
out["ii_cross_engine_comparison"] = cmpd
out["ii_max_rel_diff"] = max(abs(v2["builder Q"] - v2["verifier Q"]) / abs(v2["verifier Q"]) for v in cmpd.values() for k2, v2 in v.items() if "builder Q" in v2)
print(json.dumps(cmpd, indent=1), out["ii_max_rel_diff"], flush=True)

# ---------------------------------------------------------------- (iii) single tensor mode at x = 0.3
x = Fr(3, 10)
H2 = x / (1 + x)
Hd = -2 * x / (1 + x) ** 2
a2dd = 1 + (Hd + H2) / H2          # (a^2)''/2 in tau


def tensor_jet(A0, At, Az, Att, Atz, Azz):
    g0, g1, g2 = V.zero_jet()
    for i, s in ((1, 1), (2, -1)):
        g0[i][i] = s * A0
        g1[i][i][0] = s * (2 * A0 + At)
        g1[i][i][3] = s * Az
        g2[i][i][0][0] = s * (2 * a2dd * A0 + 4 * At + Att)
        g2[i][i][0][3] = g2[i][i][3][0] = s * (2 * Az + Atz)
        g2[i][i][3][3] = s * Azz
    return g0, g1, g2


sph = sph_values(H2, Hd)
tm = {"spherical": {"psi": float(H2), "L_hayward": L_hayward_sph(*sph), "L_n2": L_n2_sph(*sph)}}
rng3 = random.Random(11)
h2a = V.rand_jet(rng3)
h2b = V.rand_jet(rng3)
jets = {"T1": tensor_jet(Fr(41, 100), Fr(-63, 100), Fr(27, 100), Fr(85, 100), Fr(-52, 100), Fr(36, 100)),
        "T2": tensor_jet(Fr(-1, 5), Fr(3, 4), Fr(1, 2), Fr(-2, 3), Fr(1, 7), Fr(5, 9))}
for jn, hT in jets.items():
    for tag, hh2 in (("no eps^2 term", None), ("h2a", h2a), ("h2b", h2b)):
        try:
            a = analyse(bg03, hT, hh2)
            inv = a["inv"]
            tm[f"{jn} {tag}"] = {"valuation C2, C3, Dn": [inv["C2"].v, inv["C3"].v, a["bl"]["Dn"].v],
                                 "limit of lifted psi": float(a["Pc"][0]), "limit of L_hayward": a["hay"][0], "limit of L_n2": a["n2"][0]}
        except ZeroDivisionError as ex:
            tm[f"{jn} {tag}"] = "0/0: " + str(ex)
out["iii_single_tensor_mode_x=0.3"] = tm
print(json.dumps(tm, indent=1))

with open("v2_flrw.json", "w") as fh:
    json.dump(out, fh, indent=1)
