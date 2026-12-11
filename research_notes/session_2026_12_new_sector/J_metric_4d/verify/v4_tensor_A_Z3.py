#!/usr/bin/env python3
"""Verifier, CONDITIONAL part: tensor sector of the generic quadratic form of Z_(3) (action A) on flat FLRW.
Different route from the builder (who used 80-digit numerical polarisation for the whole tower):
  * the generic quadratic form of Z_3 is  [polynomial part]_2 - (9/4) Hdot [W2]_2  (exact identity checked in v2_flrw.py);
  * metric  -dt^2 + a^2 (e^{eps A} dx^2 + e^{-eps A} dy^2 + dz^2),  A(t,z); exact series in eps at rational (H, Hdot);
  * the coefficients c_IJ (J = A, At, Az, Att, Atz, Azz) are obtained EXACTLY at several rational backgrounds and fitted
    by weighted-homogeneous polynomials in (H, Hdot) (exact linear algebra, over-determined, residual must be 0);
  * the canonical reduction (integration by parts, p = k/a) is done symbolically.
Claim to test (for the density Z_3 alone, i.e. contribution -psi^3 to h):
  c44 = 0,  G_T = -3 H^4,  F_T = -3 H^4 - 12 Hdot H^2,  g2 = f4 = 12 Hdot.
Also GR (L = R): G_T = F_T = 1, g2 = f4 = c44 = 0 as a control."""
from __future__ import annotations

import json
from fractions import Fraction as Fr

import sympy as sp

import v_engine as V

V.CAP = 4
out = {"script": "v4_tensor_A_Z3.py"}


def bg_jet(H, Hd):
    bg = V.zero_jet()
    bg[0][0][0] = Fr(-1)
    for i in (1, 2, 3):
        bg[0][i][i] = Fr(1)
        bg[1][i][i][0] = 2 * H
        bg[2][i][i][0][0] = 2 * (2 * H * H + Hd)
    return bg


def build(F, sx, sy, H, Hd):
    """jet of a(t)^2 F(t,z) on the xx (sign sx) and yy (sign sy) components, at a = 1."""
    F0, Ft, Fz, Ftt, Ftz, Fzz = F
    g0, g1, g2 = V.zero_jet()
    for i, s in ((1, sx), (2, sy)):
        g0[i][i] = s * F0
        g1[i][i][0] = s * (2 * H * F0 + Ft)
        g1[i][i][3] = s * Fz
        g2[i][i][0][0] = s * ((2 * Hd + 4 * H * H) * F0 + 4 * H * Ft + Ftt)
        g2[i][i][0][3] = g2[i][i][3][0] = s * (2 * H * Fz + Ftz)
        g2[i][i][3][3] = s * Fzz
    return g0, g1, g2


def QT(J, H, Hd):
    """eps^2 coefficient of (R, generic form of Z_3) for the unimodular tensor mode with jet J."""
    A0, At, Az, Att, Atz, Azz = J
    h1 = build(J, 1, -1, H, Hd)
    F2 = (A0 * A0 / 2, A0 * At, A0 * Az, At * At + A0 * Att, At * Az + A0 * Atz, Az * Az + A0 * Azz)
    h2 = build(F2, 1, 1, H, Hd)
    inv = V.invariants(bg_jet(H, Hd), h1, h2)
    R, W2, W3, Z2, Z3, WZZ = (inv[k] for k in ("R", "C2", "C3", "Z2", "Z3", "WZZ"))
    pol = R ** 3 / 144 + R * W2 / 8 - R * Z2 / 4 + W3 * Fr(5, 2) + 3 * WZZ + Z3
    assert pol.coef(1) == 0 and R.coef(1) == 0
    return R.coef(2), pol.coef(2) + Fr(-9, 4) * Hd * W2.coef(2)


def cmatrix(H, Hd):
    unit = lambda i: [Fr(int(k == i)) for k in range(6)]
    d = [QT(unit(i), H, Hd) for i in range(6)]
    cR, cZ = {}, {}
    for i in range(6):
        cR[(i, i)], cZ[(i, i)] = d[i]
        for k in range(i + 1, 6):
            q = QT([a + b for a, b in zip(unit(i), unit(k))], H, Hd)
            cR[(i, k)] = (q[0] - d[i][0] - d[k][0]) / 2
            cZ[(i, k)] = (q[1] - d[i][1] - d[k][1]) / 2
    return cR, cZ


pts = [(Fr(1, 2), Fr(-3, 8)), (Fr(1, 3), Fr(1, 5)), (Fr(2, 3), Fr(-1, 4)), (Fr(-1, 2), Fr(1, 7)), (Fr(3, 4), Fr(2, 5)), (Fr(1, 5), Fr(-2, 3))]
data = [(H, Hd) + cmatrix(H, Hd) for H, Hd in pts]
print("coefficient matrices done", flush=True)

Hs, Hds, Hdd = sp.symbols("H Hdot Hddot")
# weights of the jet entries: A 0, At 1, Az 1, Att 2, Atz 2, Azz 2 ; density weight wL -> c_IJ has weight wL - w_I - w_J
wJ = [0, 1, 1, 2, 2, 2]


def monomials(w):
    return [Hs ** (w - 2 * j) * Hds ** j for j in range(0, w // 2 + 1)] if w >= 0 else []


def fit(which, wL):
    res = {}
    for i in range(6):
        for k in range(i, 6):
            w = wL - wJ[i] - wJ[k]
            mons = monomials(w)
            vals = [(H, Hd, (cR if which == "R" else cZ)[(i, k)]) for H, Hd, cR, cZ in data]
            if not mons:
                assert all(v == 0 for _, _, v in vals), (which, i, k)
                res[(i, k)] = sp.Integer(0)
                continue
            Mx = sp.Matrix([[m.subs({Hs: sp.Rational(H.numerator, H.denominator), Hds: sp.Rational(Hd.numerator, Hd.denominator)}) for m in mons]
                            for H, Hd, _ in vals])
            b = sp.Matrix([sp.Rational(v.numerator, v.denominator) for _, _, v in vals])
            n = len(mons)
            sol = Mx[:n, :].LUsolve(b[:n, :])
            assert (Mx * sol - b) == sp.zeros(len(vals), 1), ("fit not exact", which, i, k)   # over-determined check
            res[(i, k)] = sp.expand(sum(s * m for s, m in zip(sol, mons)))
    return res


def canonical(c):
    dt = lambda e: sp.diff(e, Hs) * Hds + sp.diff(e, Hds) * Hdd
    c22, c24, c44, c33, c35, c26, c46, c55, c66 = (c[(1, 1)], c[(1, 3)], c[(3, 3)], c[(2, 2)], c[(2, 4)], c[(1, 5)], c[(3, 5)], c[(4, 4)], c[(5, 5)])
    GT = 2 * (c22 - dt(c24) - 3 * Hs * c24)
    g2 = 2 * (c55 + 2 * c46)
    f4 = -2 * c66
    FT = -2 * (c33 - dt(c35 - c26) - Hs * (c35 - c26) - (dt(dt(c46)) + 2 * Hs * dt(c46) + (Hds + Hs ** 2) * c46))
    return {"c44": sp.expand(c44), "G_T": sp.expand(GT), "F_T": sp.expand(FT), "g2": sp.expand(g2), "f4": sp.expand(f4)}


labels = ["A", "At", "Az", "Att", "Atz", "Azz"]
for which, wL in (("R", 2), ("Z3", 6)):
    c = fit(which, wL)
    nz = {f"{labels[i]}*{labels[k]}": str(v) for (i, k), v in c.items() if v != 0}
    can = canonical(c)
    out[which] = {"nonzero c_IJ (exact polynomials in H, Hdot)": nz, "canonical": {k: str(v) for k, v in can.items()}}
    # other couplings that the reduction assumes absent: anything with undifferentiated A, and At*Az, At*Atz, Az*Att, Az*Azz, Atz*Azz, Att*Atz
    out[which]["couplings with undifferentiated A all zero"] = all(c[(0, k)] == 0 for k in range(6))
    print(which, json.dumps(out[which], indent=1), flush=True)

can = out["Z3"]["canonical"]
out["claims_for_Z3"] = {
    "c44 == 0": can["c44"] == "0",
    "G_T == -3 H^4": sp.expand(sp.sympify(can["G_T"]) + 3 * Hs ** 4) == 0,
    "F_T == -3 H^4 - 12 Hdot H^2": sp.expand(sp.sympify(can["F_T"]) + 3 * Hs ** 4 + 12 * Hds * Hs ** 2) == 0,
    "g2 == 12 Hdot": sp.expand(sp.sympify(can["g2"]) - 12 * Hds) == 0,
    "f4 == 12 Hdot": sp.expand(sp.sympify(can["f4"]) - 12 * Hds) == 0,
}
print(out["claims_for_Z3"])
with open("v4_tensor_A_Z3.json", "w") as fh:
    json.dump(out, fh, indent=1, default=str)
