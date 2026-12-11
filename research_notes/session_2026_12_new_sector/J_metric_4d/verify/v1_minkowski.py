#!/usr/bin/env python3
"""Verifier (a): Minkowski.  Exact series in eps (rationals).  Three checks:
 1. the builder's own directions (seed 1001, same rational jets) through the verifier engine -> exact coefficients to be
    compared with the builder's numerical limits;
 2. fresh directions of the verifier;
 3. ON-SHELL directions (superposition of exact linearised TT plane waves, Ricci = O(eps^2)): analytic prediction derived
    by the verifier  L_(n=2) = -omega^2 (15 + 6 ln omega) + O(eps^3 ln eps),  omega = I_C3/I_C2.
"""
from __future__ import annotations

import json
import math
import random
import sys
from fractions import Fraction as Fr

import v_engine as V

sys.path.insert(0, "..")
import j_engine as BE  # builder's module: used ONLY to regenerate the builder's random directions (random_jet)

out = {"script": "v1_minkowski.py", "CAP": V.CAP}
bg = V.zero_jet()
bg[0][0][0] = Fr(-1)
for i in (1, 2, 3):
    bg[0][i][i] = Fr(1)


def analyse(h, h2=None):
    inv = V.invariants(bg, h, h2)
    bl = V.blocks(inv)
    nolog, logcoef = V.n2_parts(bl)
    P = bl["P"]
    res = {"inv": inv, "bl": bl, "nolog": nolog, "logcoef": logcoef, "P": P}
    res["p1"] = P.coef(1)
    res["nolog2"] = nolog.coef(2)
    res["log2"] = logcoef.coef(2)
    res["GB2"] = inv["GB"].coef(2)
    res["liftedGB2"] = -logcoef.coef(2) / 2
    pol, rat = V.Z3_density(inv)
    z3 = pol + rat
    res["Z3_3"] = z3.coef(3)
    res["Z3_low"] = [z3.coef(k) for k in range(0, 3)]
    res["R1"] = inv["R"].coef(1)
    res["GRpart_minus_R"] = (2 * P - 4 * bl["Hc"] + bl["K"] - inv["R"])
    return res


def par(X):
    return abs(X["A+B"] + X["A-B"] - 2 * X["A"] - 2 * X["B"]) / max(abs(v) for v in X.values())


def block(dirs, tag):
    A = {n: analyse(h) for n, h in dirs.items()}
    d = {}
    d["P1 = P/eps (exact, as float)"] = {n: float(a["p1"]) for n, a in A.items()}
    d["P1 additivity defect"] = float(abs(A["A+B"]["p1"] - A["A"]["p1"] - A["B"]["p1"]) / max(abs(a["p1"]) for a in A.values()))
    d["valuations (P, nolog, logcoef)"] = {n: [a["P"].v, a["nolog"].v, a["logcoef"].v] for n, a in A.items()}
    d["logcoef2 (coefficient of eps^2 ln P)"] = {n: float(a["log2"]) for n, a in A.items()}
    d["growth of L2/eps^2 per decade of eps = -logcoef2*ln10"] = {n: -float(a["log2"]) * math.log(10) for n, a in A.items()}
    for e in (1e-7, 1e-11):
        d[f"L2/eps^2 at eps={e:g} (leading order, ln|P1 eps|)"] = {
            n: float(a["nolog2"]) + float(a["log2"]) * math.log(abs(float(a["p1"])) * e) for n, a in A.items()}
    d["parallelogram defect of logcoef2"] = float(par({n: a["log2"] for n, a in A.items()}))
    d["parallelogram defect of nolog2"] = float(par({n: a["nolog2"] for n, a in A.items()}))
    d["parallelogram defect of GB2 (control, exact)"] = str(par({n: a["GB2"] for n, a in A.items()}))
    d["liftedGB2/(GB2/4)"] = {n: float(a["liftedGB2"] / (a["GB2"] / 4)) for n, a in A.items()}
    d["sign of P1"] = {n: (1 if a["p1"] > 0 else -1) for n, a in A.items()}
    d["action A: Z3 coefficients of eps^0..2 (must be 0)"] = {n: [str(x) for x in a["Z3_low"]] for n, a in A.items()}
    d["action A: Z3/eps^3"] = {n: float(a["Z3_3"]) for n, a in A.items()}
    d["GR part of action B minus R (series)"] = {n: repr(a["GRpart_minus_R"]) for n, a in A.items()}
    out[tag] = d
    print(tag, json.dumps(d, indent=1), flush=True)
    return A


# 1. builder's directions
rng = random.Random(1001)
cv = lambda x: Fr(x)
hA = BE.random_jet(rng, cv)
hB = BE.random_jet(rng, cv)
dirsB = {"A": hA, "B": hB, "A+B": V.comb(hA, hB, 1, 1), "A-B": V.comb(hA, hB, 1, -1)}
block(dirsB, "1_builder_directions_seed1001")
out["1_builder_numbers_for_comparison"] = {
    "growth per decade": {"A": 12.0895, "B": -957.28, "A+B": 243.90, "A-B": 37.258},
    "L2/eps^2 at 1e-7 / 1e-11": {"A": [85.46, 133.81], "B": [-6045.1, -9874.2], "A+B": [1293.8, 2269.4], "A-B": [227.1, 376.2]},
    "P/eps": {"A": -0.269, "B": 14.41, "A+B": 4.349}, "par defects (logcoef, nolog)": [2.27, 1.42],
    "liftedGB/(GB/4)": [-1.52, 143.0, -8.55, -50.2], "Z3/eps^3": [6.60, -570.5, -162.4, 46.0]}

# 2. fresh directions
rng = random.Random(90210)
h1 = V.rand_jet(rng)
h2_ = V.rand_jet(rng)
dirsV = {"A": h1, "B": h2_, "A+B": V.comb(h1, h2_, 1, 1), "A-B": V.comb(h1, h2_, 1, -1)}
block(dirsV, "2_verifier_directions")

# sign statistics of P1 and of logcoef2 on fresh directions
rng = random.Random(5)
neg = 0
nt = 24
for i in range(nt):
    a = analyse(V.rand_jet(rng))
    neg += a["p1"] < 0
out["2_sign_of_P1"] = {"directions": nt, "negative": int(neg), "note": "P1 is odd under h -> -h, so exactly one of +h, -h has P < 0 (ln P complex)"}


# 3. on-shell: superposition of linearised TT plane waves  h_ab = sum_w e_ab F_w(k.x)
def wave(kvec, e1, e2, amp_plus, amp_cross, F0, F1, F2):
    """k null (lower-index components k_c = d_c phase), e1, e2 unit spatial vectors orthogonal to k and each other."""
    g0, g1, g2 = V.zero_jet()
    for a in range(4):
        for b in range(4):
            pol = amp_plus * (e1[a] * e1[b] - e2[a] * e2[b]) + amp_cross * (e1[a] * e2[b] + e2[a] * e1[b])
            g0[a][b] = pol * F0
            for c in range(4):
                g1[a][b][c] = pol * F1 * kvec[c]
                for d in range(4):
                    g2[a][b][c][d] = pol * F2 * kvec[c] * kvec[d]
    return g0, g1, g2


F = Fr
# wave 1 along z: phase = z - t -> k_c = (-1, 0, 0, 1); e = x, y
w1 = wave([F(-1), F(0), F(0), F(1)], [0, 1, 0, 0], [0, 0, 1, 0], F(1), F(1, 3), F(2, 7), F(-3, 5), F(4, 9))
# wave 2 along x: k_c = (-1, 1, 0, 0); e = y, z
w2 = wave([F(-1), F(1), F(0), F(0)], [0, 0, 1, 0], [0, 0, 0, 1], F(1, 2), F(-1), F(1, 5), F(2, 3), F(-5, 8))
# wave 3 along (3/5, 4/5, 0): k_c = (-1, 3/5, 4/5, 0); e = z, (-4/5, 3/5, 0)
w3 = wave([F(-1), F(3, 5), F(4, 5), F(0)], [0, 0, 0, 1], [0, F(-4, 5), F(3, 5), 0], F(2, 3), F(1, 4), F(-1, 6), F(1, 2), F(7, 10))
# wave 4 along (0, 5/13, 12/13)
w4 = wave([F(-1), F(0), F(5, 13), F(12, 13)], [0, 1, 0, 0], [0, 0, F(-12, 13), F(5, 13)], F(-3, 4), F(1, 2), F(1, 3), F(-2, 5), F(3, 7))
SA = V.comb(V.comb(w1, w2), w3)
SB = V.comb(V.comb(w2, w4, 1, 2), w3, 1, -1)
dirsW = {"A": SA, "B": SB, "A+B": V.comb(SA, SB, 1, 1), "A-B": V.comb(SA, SB, 1, -1)}
rngh = random.Random(31)
h2gen = V.rand_jet(rngh)
ons = {}
for n, h in dirsW.items():
    row = {}
    for tag, hh2 in (("no eps^2 term", None), ("with generic eps^2 h2", h2gen)):
        a = analyse(h, hh2)
        inv = a["inv"]
        om1 = (inv["C3"] / inv["C2"]).coef(1)
        pred_log = -6 * om1 * om1
        pred_nolog = -15 * om1 * om1
        row[tag] = {"valuation of R, Z2, C2, C3": [inv["R"].v, inv["Z2"].v, inv["C2"].v, inv["C3"].v],
                    "omega1 = (C3/C2)/eps": float(om1), "P1 - omega1": str(a["p1"] - om1),
                    "logcoef2": float(a["log2"]), "prediction -6 omega1^2": float(pred_log), "residual_log": str(a["log2"] - pred_log),
                    "nolog2": float(a["nolog2"]), "prediction -15 omega1^2": float(pred_nolog), "residual_nolog": str(a["nolog2"] - pred_nolog)}
    ons[n] = row
om = {n: Fr(ons[n]["no eps^2 term"]["omega1 = (C3/C2)/eps"]).limit_denominator(10 ** 12) for n in dirsW}
out["3_onshell_TT_wave_superpositions"] = ons
out["3_onshell_parallelogram_defect_of_omega1^2"] = float(par({n: om[n] ** 2 for n in om}))
out["3_comment"] = ("On linearised vacuum perturbations of Minkowski the n = 2 Lagrangian is -omega^2 (15 + 6 ln omega) with "
                    "omega = I_C3/I_C2 (first order, odd, not linear). The eps^2 ln(eps) coefficient -6 omega1^2 is <= 0 pointwise, "
                    "so its integral cannot vanish: the logarithm is not a total derivative.")
# single plane wave: exact 0/0
try:
    a = analyse(w1)
    out["3_single_plane_wave"] = "no exception: " + repr(a["P"])
except ZeroDivisionError as ex:
    inv = V.invariants(bg, w1)
    out["3_single_plane_wave"] = {"result": "ZeroDivisionError (0/0 to all computed orders)", "C2": repr(inv["C2"]), "C3": repr(inv["C3"])}
print(json.dumps({k: out[k] for k in out if k.startswith("3")}, indent=1))

with open("v1_minkowski.json", "w") as fh:
    json.dump(out, fh, indent=1)
