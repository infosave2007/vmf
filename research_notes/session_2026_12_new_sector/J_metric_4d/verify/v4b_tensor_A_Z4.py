#!/usr/bin/env python3
"""Verifier, CONDITIONAL part, n = 4: (1) Z_4 on generic spherical functions equals the paper's 2D formula; on FLRW with
generic directions the rational part at eps^2 equals -(3/2) Hdot (4 WZZ_2 + Rbar W2_2/2) and D1-D3 hold;
(2) tensor sector of the generic quadratic form of Z_4: claim c44 = 0, G_T = -8 H^6, F_T = -8 H^6 - 48 Hdot H^4
(contribution -2 psi^4 to h: G_T = h', F_T = h' + 2 Hdot h'')."""
from __future__ import annotations

import json
import random
from fractions import Fraction as Fr

import sympy as sp

import v_engine as V
import v4_tensor_A_Z3 as T3   # reuses bg_jet, build, monomials, canonical (re-runs the n = 3 fit on import)

V.CAP = 5
out = {"script": "v4b_tensor_A_Z4.py"}
# (1) generic directions on FLRW, H = 1/2, Hdot = -3/8
H, Hd = Fr(1, 2), Fr(-3, 8)
bg = T3.bg_jet(H, Hd)
rng = random.Random(404)
hA, hB = V.rand_jet(rng), V.rand_jet(rng)
dirs = {"A": hA, "B": hB, "A+B": V.comb(hA, hB), "A-B": V.comb(hA, hB, 1, -1)}
res = {}
Rbar = 6 * (Hd + 2 * H * H)
psi, eta, tau, R2 = H * H, -(Hd + 2 * H * H), (Hd + H * H) ** 2 + H ** 4, 2 * (Hd + H * H)
n = 4
Z4sph = ((2 * n - 4) * (2 * n - 3) * psi ** n + 2 * n * (2 * n - 4) * psi ** (n - 1) * eta + n * psi ** (n - 1) * R2
         - 2 * n * (n - 1) * psi ** (n - 2) * (tau - eta ** 2))
vals = {}
for nm, h in dirs.items():
    inv = V.invariants(bg, h)
    pol, rat = V.Z4_density(inv)
    z = pol + rat
    pred = Fr(-3, 2) * Hd * (4 * inv["WZZ"].coef(2) + Rbar * inv["C2"].coef(2) / 2)
    vals[nm] = z
    res[nm] = {"Z4 eps^0 - 2D formula": str(z.coef(0) - Z4sph), "rat orders 0,1": [str(rat.coef(0)), str(rat.coef(1))],
               "rat eps^2 - prediction": str(rat.coef(2) - pred)}
res["D2 additivity defect"] = str(abs(vals["A+B"].coef(1) - vals["A"].coef(1) - vals["B"].coef(1)))
res["D3 parallelogram defect"] = str(abs(vals["A+B"].coef(2) + vals["A-B"].coef(2) - 2 * vals["A"].coef(2) - 2 * vals["B"].coef(2)))
out["1_generic_FLRW"] = res
print(json.dumps(res, indent=1), flush=True)


# (2) tensor sector
def QT4(J, H, Hd):
    A0, At, Az, Att, Atz, Azz = J
    h1 = T3.build(J, 1, -1, H, Hd)
    F2 = (A0 * A0 / 2, A0 * At, A0 * Az, At * At + A0 * Att, At * Az + A0 * Atz, Az * Az + A0 * Azz)
    h2 = T3.build(F2, 1, 1, H, Hd)
    inv = V.invariants(T3.bg_jet(H, Hd), h1, h2)
    R, W2, W3, Z2, Z3, Z4, WZZ, XX = (inv[k] for k in ("R", "C2", "C3", "Z2", "Z3", "Z4", "WZZ", "XX"))
    pol = (R ** 4 / 1728 + R * R * W2 / 48 - R * R * Z2 / 24 + R * W3 * Fr(5, 6) + R * WZZ + R * Z3 / 3
           - Fr(9, 4) * W2 * Z2 + 21 * XX + W2 * W2 / 2 - 3 * Z4 + Fr(3, 2) * Z2 * Z2)
    Rb = 6 * (Hd + 2 * H * H)
    assert pol.coef(1) == 0
    return pol.coef(2) + Fr(-3, 2) * Hd * (4 * WZZ.coef(2) + Rb * W2.coef(2) / 2)


pts = [(Fr(1, 2), Fr(-3, 8)), (Fr(1, 3), Fr(1, 5)), (Fr(2, 3), Fr(-1, 4)), (Fr(-1, 2), Fr(1, 7)), (Fr(3, 4), Fr(2, 5)), (Fr(1, 5), Fr(-2, 3))]
unit = lambda i: [Fr(int(k == i)) for k in range(6)]
data = []
for H, Hd in pts:
    d = [QT4(unit(i), H, Hd) for i in range(6)]
    c = {}
    for i in range(6):
        c[(i, i)] = d[i]
        for k in range(i + 1, 6):
            c[(i, k)] = (QT4([a + b for a, b in zip(unit(i), unit(k))], H, Hd) - d[i] - d[k]) / 2
    data.append((H, Hd, c))
Hs, Hds = T3.Hs, T3.Hds
wJ = T3.wJ
cf = {}
for i in range(6):
    for k in range(i, 6):
        w = 8 - wJ[i] - wJ[k]
        mons = T3.monomials(w)
        Mx = sp.Matrix([[m.subs({Hs: sp.Rational(H.numerator, H.denominator), Hds: sp.Rational(Hd.numerator, Hd.denominator)}) for m in mons] for H, Hd, _ in data])
        b = sp.Matrix([sp.Rational(c[(i, k)].numerator, c[(i, k)].denominator) for _, _, c in data])
        nn = len(mons)
        sol = Mx[:nn, :].LUsolve(b[:nn, :])
        assert (Mx * sol - b) == sp.zeros(len(data), 1), ("fit not exact", i, k)
        cf[(i, k)] = sp.expand(sum(s * m for s, m in zip(sol, mons)))
can = T3.canonical(cf)
out["2_tensor_Z4"] = {"canonical": {k: str(v) for k, v in can.items()},
                      "undifferentiated A couplings zero": all(cf[(0, k)] == 0 for k in range(6)),
                      "claims": {"c44 == 0": can["c44"] == 0, "G_T == -8 H^6": sp.expand(can["G_T"] + 8 * Hs ** 6) == 0,
                                 "F_T == -8 H^6 - 48 Hdot H^4": sp.expand(can["F_T"] + 8 * Hs ** 6 + 48 * Hds * Hs ** 4) == 0}}
print(json.dumps(out["2_tensor_Z4"], indent=1, default=str))
with open("v4b_tensor_A_Z4.json", "w") as fh:
    json.dump(out, fh, indent=1, default=str)
