#!/usr/bin/env python3
"""Task J engine: 4D curvature invariants from the 2-jet of a metric at a point, in a number-type-agnostic way
(Fraction, mpmath.mpf, sympy expressions), and the two 4D Lagrangians of the literature.

Conventions: R^a_{bcd} = d_c Gamma^a_{db} - ..., R_{bd} = R^a_{bad} (unit 2-sphere has R = +2).
  R_abcd = (1/2)(g_ad,bc + g_bc,ad - g_ac,bd - g_bd,ac) + g_ef (Gamma^e_bc Gamma^f_ad - Gamma^e_bd Gamma^f_ac).

A metric 2-jet is (g0[a][b], g1[a][b][c] = d_c g_ab, g2[a][b][c][d] = d_c d_d g_ab).  The Lagrangian density of
L(g, Riemann) at a point depends on the metric only through this jet; the jet of a smooth perturbation is arbitrary.

Action B (arXiv:2602.16773, eq. SLift = (66) in the L report's numbering):
  L = H2(P) - H3(P) Hc + H4(P) K + 2 H4'(P) (Hc^2 - T),
  Hc = -I_R/6 + I_C3/I_C2
  T  = I_R^2/72 + I_Zh2/6 - I_R I_C3/(6 I_C2) + I_C3^2/(2 I_C2^2) + I_C2 I_R2C/(12 I_C3)
  P  = I_R/12 + I_C3/I_C2 - I_Zh3 I_C3/(I_C2 I_R2C + 2 I_Zh2 I_C3)
  K  = [I_R I_C2 I_R2C/6 + I_R I_Zh2 I_C3/3 + 4 I_Zh2 I_C3^2/I_C2 + 2 I_Zh3 I_C3 + 2 I_C3 I_R2C]/(I_C2 I_R2C + 2 I_Zh2 I_C3)
  I_R2C = R^{mu nu} R^{rho sigma} C_{rho mu nu sigma}.
Action A (arXiv:2509.19016, eqs. z1..z5): densities Z_(n) with the single denominator D = WZZ*W2 - 2*W3*Z2.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product

N4 = 4
R4 = range(4)


def zeros(*shape, zero=0):
    if len(shape) == 1:
        return [zero for _ in range(shape[0])]
    return [zeros(*shape[1:], zero=zero) for _ in range(shape[0])]


def mat_inv(M, one=1):
    """Gauss-Jordan inverse, generic field elements (Fraction, mpf, sympy)."""
    n = len(M)
    A = [[M[i][j] for j in range(n)] + [(one if i == j else one * 0) for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = None
        for r in range(c, n):
            if A[r][c] != 0:
                piv = r
                break
        if piv is None:
            raise ZeroDivisionError("singular metric")
        A[c], A[piv] = A[piv], A[c]
        p = A[c][c]
        A[c] = [x / p for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                fct = A[r][c]
                A[r] = [x - fct * y for x, y in zip(A[r], A[c])]
    return [row[n:] for row in A]


def riemann_down(g0, g1, g2, half, one=1):
    """R_abcd from the 2-jet. `half` is 1/2 in the number type."""
    n = len(g0)
    rn = range(n)
    gi = mat_inv(g0, one)
    # Christoffel with first index lowered: G_e,bc = (1/2)(g_eb,c + g_ec,b - g_bc,e)
    Gl = [[[half * (g1[e][b][c] + g1[e][c][b] - g1[b][c][e]) for c in rn] for b in rn] for e in rn]
    Gu = [[[sum(gi[a][e] * Gl[e][b][c] for e in rn) for c in rn] for b in rn] for a in rn]
    Rm = zeros(n, n, n, n, zero=one * 0)
    for a, b, c, d in product(rn, rn, rn, rn):
        if a < b and c < d:
            v = half * (g2[a][d][b][c] + g2[b][c][a][d] - g2[a][c][b][d] - g2[b][d][a][c])
            v = v + sum(Gl[f][b][c] * Gu[f][a][d] - Gl[f][b][d] * Gu[f][a][c] for f in rn)
            Rm[a][b][c][d] = v
            Rm[b][a][c][d] = -v
            Rm[a][b][d][c] = -v
            Rm[b][a][d][c] = v
    return Rm, gi


def curvature_pieces(g0, g1, g2, half, one=1):
    """Returns dict with Ricci scalar, mixed traceless Ricci Z^a_b, mixed Weyl as 16x16 pair matrix W_{ab}^{cd}."""
    n = len(g0)
    rn = range(n)
    Rm, gi = riemann_down(g0, g1, g2, half, one)
    Ric = [[sum(gi[c][d] * Rm[c][a][d][b] for c in rn for d in rn) for b in rn] for a in rn]
    Rs = sum(gi[a][b] * Ric[a][b] for a in rn for b in rn)
    quarter = half * half
    Zd = [[Ric[a][b] - quarter * Rs * g0[a][b] for b in rn] for a in rn]
    sixth = one / (one * 6)
    Wd = zeros(n, n, n, n, zero=one * 0)
    for a, b, c, d in product(rn, rn, rn, rn):
        Wd[a][b][c][d] = (Rm[a][b][c][d]
                          - half * (g0[a][c] * Ric[b][d] - g0[a][d] * Ric[b][c] - g0[b][c] * Ric[a][d] + g0[b][d] * Ric[a][c])
                          + sixth * Rs * (g0[a][c] * g0[b][d] - g0[a][d] * g0[b][c]))
    # mixed: W_ab^cd = W_abef g^ec g^fd ; Z^a_b = g^ac Z_cb
    Wm_ = zeros(n, n, n, n, zero=one * 0)
    tmp = zeros(n, n, n, n, zero=one * 0)
    for a, b, e, d in product(rn, rn, rn, rn):
        tmp[a][b][e][d] = sum(Wd[a][b][e][f] * gi[f][d] for f in rn)
    for a, b, c, d in product(rn, rn, rn, rn):
        Wm_[a][b][c][d] = sum(tmp[a][b][e][d] * gi[e][c] for e in rn)
    Zm = [[sum(gi[a][c] * Zd[c][b] for c in rn) for b in rn] for a in rn]  # Z^a_b
    Rim = [[sum(gi[a][c] * Ric[c][b] for c in rn) for b in rn] for a in rn]
    return {"Rs": Rs, "Zm": Zm, "Wm": Wm_, "Wd": Wd, "Ric": Ric, "Rim": Rim, "gi": gi, "Rm": Rm}


def _matmul(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def _trace(A):
    return sum(A[i][i] for i in range(len(A)))


def invariants(g0, g1, g2, half, one=1):
    """Scalar invariants used by both actions."""
    cp = curvature_pieces(g0, g1, g2, half, one)
    n = len(g0)
    rn = range(n)
    Wm, Zm, Rs = cp["Wm"], cp["Zm"], cp["Rs"]
    pairs = [(a, b) for a in rn for b in rn]
    M = [[Wm[a][b][c][d] for (c, d) in pairs] for (a, b) in pairs]  # W_{ab}^{cd}
    M2 = _matmul(M, M)
    W2 = _trace(M2)
    W3 = sum(M2[i][j] * M[j][i] for i in range(len(pairs)) for j in range(len(pairs)))
    Z2m = _matmul(Zm, Zm)
    Z2 = _trace(Z2m)
    Z3 = sum(Z2m[i][j] * Zm[j][i] for i in rn for j in rn)
    Z4 = sum(Z2m[i][j] * Z2m[j][i] for i in rn for j in rn)
    # WZZ = W_ab^cd Z^a_c Z^b_d
    X = [[sum(Wm[a][b][c][d] * Zm[a][c] for a in rn for c in rn) for d in rn] for b in rn]  # X_b^d
    WZZ = sum(X[b][d] * Zm[b][d] for b in rn for d in rn)
    XX = sum(X[b][d] * X[d][b] for b in rn for d in rn)  # X_b^d X_d^b = X_bd X^bd (X symmetric with indices down)
    # Gauss-Bonnet for reference: GB = W2 - 2 Z2 + R^2/6
    GB = W2 - 2 * Z2 + Rs * Rs / (one * 6)
    return {"R": Rs, "W2": W2, "W3": W3, "Z2": Z2, "Z3": Z3, "Z4": Z4, "WZZ": WZZ, "XX": XX, "GB": GB}


# ----------------------------------------------------------------------------------------------------------------
# Action B building blocks
# ----------------------------------------------------------------------------------------------------------------

def blocks_B(inv, one=1):
    """Lifted (P, Hc, T, K) of 2602.16773. I_R2C = R^{mu nu}R^{rho sigma}C_{rho mu nu sigma} = -WZZ."""
    IR, IC2, IC3, IZ2, IZ3 = inv["R"], inv["W2"], inv["W3"], inv["Z2"], inv["Z3"]
    IR2C = -inv["WZZ"]
    om = IC3 / IC2
    Dn = IC2 * IR2C + 2 * IZ2 * IC3
    Hc = -IR / (one * 6) + om
    T = IR * IR / (one * 72) + IZ2 / (one * 6) - IR * om / (one * 6) + om * om / (one * 2) + IC2 * IR2C / (12 * IC3)
    P = IR / (one * 12) + om - IZ3 * IC3 / Dn
    K = (IR * IC2 * IR2C / (one * 6) + IR * IZ2 * IC3 / (one * 3) + 4 * IZ2 * IC3 * IC3 / IC2 + 2 * IZ3 * IC3 + 2 * IC3 * IR2C) / Dn
    return {"P": P, "Hc": Hc, "T": T, "K": K, "Dn": Dn, "om": om}


def L_B_from_blocks(bl, H2, H3, H4, H4p):
    P = bl["P"]
    return H2(P) - H3(P) * bl["Hc"] + H4(P) * bl["K"] + 2 * H4p(P) * (bl["Hc"] ** 2 - bl["T"])


# ----------------------------------------------------------------------------------------------------------------
# Action A densities
# ----------------------------------------------------------------------------------------------------------------

def Z_densities(inv, one=1, parts=False):
    """Z_(1..5) of 2509.19016 (eqs. z1-z5). Returns dict n -> value; if parts, also polynomial and rational parts."""
    R, W2, W3, Z2, Z3, Z4, WZZ, XX = (inv[k] for k in ("R", "W2", "W3", "Z2", "Z3", "Z4", "WZZ", "XX"))
    D = WZZ * W2 - 2 * W3 * Z2
    q = lambda a, b: one * a / b
    pol = {}
    rat = {}
    pol[1] = R
    rat[1] = one * 0
    pol[2] = R * R * q(1, 12) + W2 * q(1, 2) - Z2
    rat[2] = one * 0
    pol[3] = R ** 3 * q(1, 144) + R * W2 * q(1, 8) - R * Z2 * q(1, 4) + W3 * q(5, 2) + 3 * WZZ + Z3
    rat[3] = q(9, 2) * W3 * Z3 * W2 / D
    pol[4] = (R ** 4 * q(1, 1728) + R * R * W2 * q(1, 48) - R * R * Z2 * q(1, 24) + R * W3 * q(5, 6) + R * WZZ + R * Z3 * q(1, 3)
              - q(9, 4) * W2 * Z2 + 21 * XX + W2 * W2 * q(1, 2) - 3 * Z4 + q(3, 2) * Z2 * Z2)
    rat[4] = 3 * W3 * Z3 / D * (4 * WZZ + R * W2 * q(1, 2) + 6 * W3)
    pol[5] = (R ** 5 * q(1, 20736) + q(5, 1728) * R ** 3 * W2 - q(5, 864) * R ** 3 * Z2 + q(25, 144) * R * R * W3
              + q(5, 24) * R * R * WZZ + q(5, 72) * R * R * Z3 + q(5, 24) * R * W2 * W2 - q(5, 4) * R * Z4
              + q(5, 8) * R * Z2 * Z2 - q(15, 16) * R * W2 * Z2 + q(35, 4) * R * XX + q(25, 4) * WZZ * W2
              + q(65, 12) * Z2 * W3 + q(5, 6) * Z3 * W2 + q(11, 12) * W2 * W3)
    rat[5] = (5 * R * W3 * Z3 / D * (R * W2 * q(1, 16) + q(3, 2) * W3 + WZZ)
              + W3 * Z3 / D * (q(19, 6) * Z2 * Z2 + q(15, 4) * W2 * W2 - 6 * Z4)
              + W3 / D * (q(55, 12) * Z3 * Z2 * W2 - 5 * WZZ * Z2 * Z2)
              + W2 * WZZ / D * (q(25, 7) * WZZ * Z2 + Z3 * q(1, 6) * (q(55, 2) * W2 + Z2))
              + 5 * W2 * W2 / D * (Z3 * Z3 * q(1, 2) - q(2, 7) * Z2 * Z4))
    out = {n: pol[n] + rat[n] for n in pol}
    if parts:
        return out, pol, rat, D
    return out


def Z_tower(inv, nmax, one=1):
    """Z_(n) for n up to nmax using the recursion (recformula) for n > 5."""
    Z = Z_densities(inv, one)
    for m in range(6, nmax + 1):
        n = m - 5
        Z[m] = (one * (n + 3) * Z[1] * Z[n + 4] / (4 * (n + 1)) - one * (n + 4) * Z[2] * Z[n + 3] / (4 * n)
                + one * (n + 3) * (n + 4) * Z[3] * Z[n + 2] / (12 * n * (n + 1)))
    return Z


# ----------------------------------------------------------------------------------------------------------------
# jets
# ----------------------------------------------------------------------------------------------------------------

def empty_jet(n=4, zero=0):
    return zeros(n, n, zero=zero), zeros(n, n, n, zero=zero), zeros(n, n, n, n, zero=zero)


def add_jets(j1, j2, c1=1, c2=1):
    g0a, g1a, g2a = j1
    g0b, g1b, g2b = j2
    n = len(g0a)
    rn = range(n)
    g0 = [[c1 * g0a[a][b] + c2 * g0b[a][b] for b in rn] for a in rn]
    g1 = [[[c1 * g1a[a][b][c] + c2 * g1b[a][b][c] for c in rn] for b in rn] for a in rn]
    g2 = [[[[c1 * g2a[a][b][c][d] + c2 * g2b[a][b][c][d] for d in rn] for c in rn] for b in rn] for a in rn]
    return g0, g1, g2


def random_jet(rng, conv, n=4, scale=1, mask=None, coords=None):
    """Random symmetric 2-jet. rng: random.Random; conv: converts a float/int pair to the number type.
    mask(a,b) -> bool selects which metric components are perturbed; coords: list of coordinates the perturbation
    depends on (others have zero derivatives)."""
    rn = range(n)
    coords = list(rn) if coords is None else coords
    g0, g1, g2 = empty_jet(n, zero=conv(0))
    for a in rn:
        for b in range(a, n):
            if mask is not None and not mask(a, b):
                continue
            v = conv(rng.randint(-1000, 1000)) / conv(1000) * scale
            g0[a][b] = g0[b][a] = v
            for c in coords:
                v = conv(rng.randint(-1000, 1000)) / conv(1000) * scale
                g1[a][b][c] = g1[b][a][c] = v
            for i, c in enumerate(coords):
                for d in coords[i:]:
                    v = conv(rng.randint(-1000, 1000)) / conv(1000) * scale
                    g2[a][b][c][d] = g2[a][b][d][c] = g2[b][a][c][d] = g2[b][a][d][c] = v
    return g0, g1, g2


def jet_from_sympy(gmat, coords, subs=None):
    """2-jet of a sympy metric (expressions in coords), optionally with substitutions applied after differentiation."""
    import sympy as sp
    n = len(coords)
    rn = range(n)
    S = (lambda e: e.subs(subs)) if subs else (lambda e: e)
    g0 = [[S(gmat[a, b]) for b in rn] for a in rn]
    g1 = [[[S(sp.diff(gmat[a, b], coords[c])) for c in rn] for b in rn] for a in rn]
    g2 = [[[[S(sp.diff(gmat[a, b], coords[c], coords[d])) for d in rn] for c in rn] for b in rn] for a in rn]
    return g0, g1, g2


if __name__ == "__main__":
    # self-test with exact rationals: unit-radius 2-sphere x flat (R = 2/r^2), de Sitter static patch, Schwarzschild
    import sympy as sp
    t, r, th, ph, H, M = sp.symbols("t r theta phi H M", positive=True)
    half = sp.Rational(1, 2)
    # Schwarzschild: R = 0, Ricci = 0, W2 = Kretschmann = 48 M^2/r^6, W3 = ...
    f = 1 - 2 * M / r
    g = sp.diag(-f, 1 / f, r ** 2, r ** 2 * sp.sin(th) ** 2)
    j = jet_from_sympy(g, [t, r, th, ph])
    inv = invariants(*j, half, sp.Integer(1))
    print({k: sp.simplify(v) for k, v in inv.items()})
    # de Sitter flat slicing: R = 12 H^2, W = 0, Z = 0
    g = sp.diag(-1, sp.exp(2 * H * t), sp.exp(2 * H * t), sp.exp(2 * H * t))
    j = jet_from_sympy(g, [t, r, th, ph])
    inv = invariants(*j, half, sp.Integer(1))
    print({k: sp.simplify(v) for k, v in inv.items()})
