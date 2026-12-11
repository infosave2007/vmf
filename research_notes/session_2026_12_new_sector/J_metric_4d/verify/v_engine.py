#!/usr/bin/env python3
"""Verifier engine for task J (independent of j_engine.py).

Method: EXACT truncated Laurent series in the expansion parameter eps over the rationals (no numerical limits, no
floating point).  A metric 2-jet  g = gbar + eps*h + eps^2*h2  is given with rational entries; every curvature invariant
is obtained as an exact series  sum_k c_k eps^k  with c_k in Q.  Curvature is computed from the definitional formula
  R^a_{bcd} = d_c Gamma^a_{db} - d_d Gamma^a_{cb} + Gamma^a_{ce} Gamma^e_{db} - Gamma^a_{de} Gamma^e_{cb}
(mixed components, derivative of the inverse metric explicit), the inverse metric by a Neumann series.

Lifted blocks of arXiv:2602.16773 (TeX labels eq:ILift, eq:JLift, eq:PsiLift, eq:RLift), re-read from the TeX by the
verifier:
  Hc = -I_R/6 + I_C3/I_C2
  T  = I_R^2/72 + I_Rh2/6 - I_R I_C3/(6 I_C2) + I_C3^2/(2 I_C2^2) + I_C2 I_R2C/(12 I_C3)
  P  = I_R/12 + I_C3/I_C2 - I_Rh3 I_C3/(I_C2 I_R2C + 2 I_Rh2 I_C3)
  K  = [I_R I_C2 I_R2C/6 + I_R I_Rh2 I_C3/3 + 4 I_Rh2 I_C3^2/I_C2 + 2 I_Rh3 I_C3 + 2 I_C3 I_R2C]/(I_C2 I_R2C + 2 I_Rh2 I_C3)
  I_R2C = R^{mu nu} R^{rho sigma} C_{rho mu nu sigma}  (computed here with the full Ricci tensor, as in the paper).
"""
from __future__ import annotations

from fractions import Fraction as Fr

import numpy as np

CAP = 8  # absolute truncation: every input is known modulo eps^CAP


class Ser:
    """Laurent series  eps^v * (c[0] + c[1] eps + ...),  error O(eps^(v+len(c))).  c[0] != 0 unless c is empty."""
    __slots__ = ("v", "c")

    def __init__(self, v, c):
        i = 0
        n = len(c)
        while i < n and c[i] == 0:
            i += 1
        self.v = v + i
        self.c = list(c[i:])

    @staticmethod
    def const(x):
        return Ser(0, [Fr(x)] + [Fr(0)] * (CAP - 1))

    @staticmethod
    def poly(coeffs):
        c = [Fr(x) for x in coeffs]
        c = c + [Fr(0)] * (CAP - len(c))
        return Ser(0, c[:CAP])

    @property
    def end(self):
        return self.v + len(self.c)

    def coef(self, k):
        """coefficient of eps^k (raises if beyond precision)."""
        if k < self.v:
            return Fr(0)
        if k >= self.end:
            raise ValueError(f"coefficient eps^{k} beyond precision (end={self.end})")
        return self.c[k - self.v]

    @staticmethod
    def _lift(o):
        return o if isinstance(o, Ser) else Ser.const(o)

    def __add__(self, o):
        o = Ser._lift(o)
        e = min(self.end, o.end)
        v = min(self.v, o.v)
        if e <= v:
            return Ser(e, [])
        out = [Fr(0)] * (e - v)
        for i, x in enumerate(self.c):
            k = self.v + i
            if k < e:
                out[k - v] += x
        for i, x in enumerate(o.c):
            k = o.v + i
            if k < e:
                out[k - v] += x
        return Ser(v, out)

    __radd__ = __add__

    def __neg__(self):
        return Ser(self.v, [-x for x in self.c])

    def __sub__(self, o):
        return self + (-Ser._lift(o))

    def __rsub__(self, o):
        return Ser._lift(o) + (-self)

    def __mul__(self, o):
        if not isinstance(o, Ser):
            o = Fr(o)
            if o == 0:
                return Ser(self.end + CAP, [])  # exact zero
            return Ser(self.v, [x * o for x in self.c])
        if not self.c or not o.c:
            return Ser(min(self.end + o.v, o.end + self.v), [])
        n = min(len(self.c), len(o.c))
        a, b = self.c, o.c
        out = [Fr(0)] * n
        for i in range(n):
            ai = a[i]
            if ai == 0:
                continue
            for j in range(n - i):
                out[i + j] += ai * b[j]
        return Ser(self.v + o.v, out)

    __rmul__ = __mul__

    def inv(self):
        if not self.c:
            raise ZeroDivisionError("series vanishes to working precision: 0/0")
        n = len(self.c)
        a = self.c
        b = [Fr(0)] * n
        b[0] = 1 / a[0]
        for k in range(1, n):
            s = Fr(0)
            for i in range(1, k + 1):
                s += a[i] * b[k - i]
            b[k] = -s * b[0]
        return Ser(-self.v, b)

    def __truediv__(self, o):
        if not isinstance(o, Ser):
            return self * (1 / Fr(o))
        return self * o.inv()

    def __rtruediv__(self, o):
        return Ser._lift(o) * self.inv()

    def __pow__(self, n):
        out = Ser.const(1)
        for _ in range(n):
            out = out * self
        return out

    def log1p_rel(self):
        """For s = c0 eps^v (1 + u): returns the series ln(1 + u) (valuation >= 1)."""
        u = Ser(0, [x / self.c[0] for x in self.c]) - 1
        out = Ser(len(self.c), [])
        term = Ser.const(1)
        for k in range(1, CAP + 1):
            term = term * u
            out = out + term * Fr((-1) ** (k + 1), k)
        return out

    def lead(self):
        return (self.v, self.c[0]) if self.c else (self.v, None)

    def __repr__(self):
        return "Ser(v=%d, [%s], O(eps^%d))" % (self.v, ", ".join("%.6g" % float(x) for x in self.c[:4]), self.end)


def to_ser_array(bg, h=None, h2=None):
    """bg, h, h2: nested lists / arrays of rationals of equal shape -> object ndarray of Ser (bg + eps h + eps^2 h2)."""
    bg = np.array(bg, dtype=object)
    out = np.empty(bg.shape, dtype=object)
    hh = np.array(h, dtype=object) if h is not None else None
    hh2 = np.array(h2, dtype=object) if h2 is not None else None
    for idx in np.ndindex(bg.shape):
        co = [bg[idx], hh[idx] if hh is not None else 0, hh2[idx] if hh2 is not None else 0]
        out[idx] = Ser.poly(co)
    return out


def frac_inv(M):
    n = len(M)
    A = [[Fr(M[i][j]) for j in range(n)] + [Fr(int(i == j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        pv = A[c][c]
        A[c] = [x / pv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                fct = A[r][c]
                A[r] = [x - fct * y for x, y in zip(A[r], A[c])]
    return [row[n:] for row in A]


def td(A, B, axes):
    return np.tensordot(A, B, axes=axes)


def invariants(bg, h=None, h2=None):
    """bg/h/h2 = (g0, g1, g2) jets with g1[a][b][c] = d_c g_ab, g2[a][b][c][d] = d_c d_d g_ab. Returns dict of Ser."""
    n = 4
    g = to_ser_array(bg[0], None if h is None else h[0], None if h2 is None else h2[0])
    dg = to_ser_array(bg[1], None if h is None else h[1], None if h2 is None else h2[1])
    ddg = to_ser_array(bg[2], None if h is None else h[2], None if h2 is None else h2[2])
    # inverse metric: Neumann series around the exact background inverse
    gbi = np.array(frac_inv(bg[0]), dtype=object)
    delta = np.empty((n, n), dtype=object)
    for a in range(n):
        for b in range(n):
            delta[a, b] = g[a, b] - Fr(bg[0][a][b])
    X = -td(gbi, delta, 1)  # -(gbar^-1 delta)
    acc = np.empty((n, n), dtype=object)
    for a in range(n):
        for b in range(n):
            acc[a, b] = Ser.const(int(a == b))
    term = acc.copy()
    if h is not None:
        for _ in range(CAP):
            term = td(term, X, 1)
            acc = acc + term
    gi = td(acc, gbi, 1)
    # Christoffel
    Gl = np.empty((n, n, n), dtype=object)       # Gl[e,b,c]
    dGl = np.empty((n, n, n, n), dtype=object)   # dGl[e,b,c,d] = d_d Gamma_{e,bc}
    half = Fr(1, 2)
    for e in range(n):
        for b in range(n):
            for c in range(n):
                Gl[e, b, c] = (dg[e, b, c] + dg[e, c, b] - dg[b, c, e]) * half
                for d in range(n):
                    dGl[e, b, c, d] = (ddg[e, b, c, d] + ddg[e, c, b, d] - ddg[b, c, e, d]) * half
    Gu = td(gi, Gl, 1)                           # Gu[a,b,c]
    # d_d g^{ae} = - g^{am} g^{en} g_{mn,d}
    dgi = -np.einsum("am,mnd,ne->aed", gi, dg, gi)
    dGu = np.einsum("aed,ebc->abcd", dgi, Gl) + np.einsum("ae,ebcd->abcd", gi, dGl)   # dGu[a,b,c,d] = d_d Gamma^a_bc
    GG = np.einsum("ace,edb->abcd", Gu, Gu)      # Gamma^a_ce Gamma^e_db
    Rm = np.empty((n, n, n, n), dtype=object)    # R^a_{bcd}
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(n):
                    Rm[a, b, c, d] = dGu[a, d, b, c] - dGu[a, c, b, d] + GG[a, b, c, d] - GG[a, b, d, c]
    Ric = np.empty((n, n), dtype=object)
    for b in range(n):
        for d in range(n):
            s = Rm[0, b, 0, d]
            for a in range(1, n):
                s = s + Rm[a, b, a, d]
            Ric[b, d] = s
    Rs = np.einsum("bd,bd->", gi, Ric)
    Rd = td(g, Rm, 1)                            # R_abcd
    C = np.empty((n, n, n, n), dtype=object)
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(n):
                    C[a, b, c, d] = (Rd[a, b, c, d]
                                     - (g[a, c] * Ric[b, d] - g[a, d] * Ric[b, c] - g[b, c] * Ric[a, d] + g[b, d] * Ric[a, c]) * half
                                     + Rs * (g[a, c] * g[b, d] - g[a, d] * g[b, c]) * Fr(1, 6))
    Cm = np.einsum("ae,bf,efcd->abcd", gi, gi, C)  # C^{ab}_{cd}
    M = Cm.reshape(16, 16)
    M2 = M.dot(M)
    C2 = sum(M2[i, i] for i in range(16))
    C3 = np.einsum("ij,ji->", M2, M)
    Zd = np.empty((n, n), dtype=object)
    for a in range(n):
        for b in range(n):
            Zd[a, b] = Ric[a, b] - Rs * g[a, b] * Fr(1, 4)
    Zm = td(gi, Zd, 1)
    Zm2 = Zm.dot(Zm)
    Z2 = sum(Zm2[i, i] for i in range(n))
    Z3 = np.einsum("ij,ji->", Zm2, Zm)
    Z4 = np.einsum("ij,ji->", Zm2, Zm2)
    Ricu = np.einsum("am,bn,mn->ab", gi, gi, Ric)
    R2C = np.einsum("mn,rs,rmns->", Ricu, Ricu, C)          # R^{mu nu} R^{rho sigma} C_{rho mu nu sigma}
    Zu = np.einsum("am,bn,mn->ab", gi, gi, Zd)
    WZZ = np.einsum("abcd,ac,bd->", C, Zu, Zu)               # W_abcd Z^ac Z^bd  (action A convention)
    Xbd = np.einsum("abcd,ac->bd", C, Zu)                     # X_bd = W_abcd Z^ac
    XX = np.einsum("bd,be,df,ef->", Xbd, gi, gi, Xbd)
    Riem2 = np.einsum("abcd,abcd->", np.einsum("ae,bf,efcd->abcd", gi, gi, Rd), np.einsum("abef,ec,fd->abcd", Rd, gi, gi))
    Ric2 = np.einsum("ab,ab->", Ricu, Ric)
    GB = Rs * Rs - 4 * Ric2 + Riem2
    return {"R": Rs, "C2": C2, "C3": C3, "Z2": Z2, "Z3": Z3, "Z4": Z4, "R2C": R2C, "WZZ": WZZ, "GB": GB, "XX": XX}


def blocks(inv):
    IR, IC2, IC3, IZ2, IZ3, IR2C = (inv[k] for k in ("R", "C2", "C3", "Z2", "Z3", "R2C"))
    om = IC3 / IC2
    Dn = IC2 * IR2C + 2 * IZ2 * IC3
    Hc = om - IR / 6
    T = IR * IR / 72 + IZ2 / 6 - IR * om / 6 + om * om / 2 + IC2 * IR2C / (12 * IC3)
    P = IR / 12 + om - IZ3 * IC3 / Dn
    K = (IR * IC2 * IR2C / 6 + IR * IZ2 * IC3 / 3 + 4 * IZ2 * IC3 * IC3 / IC2 + 2 * IZ3 * IC3 + 2 * IC3 * IR2C) / Dn
    return {"P": P, "Hc": Hc, "T": T, "K": K, "om": om, "Dn": Dn}


def n2_parts(bl):
    """order-ell^2 term of the Hayward action B: L2 = nolog + logcoef * ln(P)."""
    P, Hc, T, K = bl["P"], bl["Hc"], bl["T"], bl["K"]
    X = Hc * Hc - T
    nolog = -2 * P * P - 8 * P * Hc - P * K - 6 * X
    logcoef = -(2 * P * K + 4 * X)
    return nolog, logcoef


def hayward_parts(bl):
    """Resummed Hayward Lagrangian (ell = 1), valid when P has valuation 0 with P0 not in {0, 1}:
       L = La + lam * Lb,  lam = ln|(1 - P0)/P0|  (transcendental constant kept separate)."""
    P, Hc, T, K = bl["P"], bl["Hc"], bl["T"], bl["K"]
    assert P.v == 0
    X = Hc * Hc - T
    omP = 1 - P
    H2 = 2 * P * (1 - 3 * P) / (omP * omP)
    H3 = 4 / (omP * omP)
    lg_ser = omP.log1p_rel() - P.log1p_rel()          # ln[(1-P)/P] - lam
    H4a = 1 - P / omP + 2 * P * lg_ser
    H4pa = -1 / (omP * omP) + 2 * lg_ser - 2 / omP
    La = H2 - H3 * Hc + H4a * K + 2 * H4pa * X
    Lb = 2 * P * K + 4 * X
    P0 = P.c[0]
    return La, Lb, P0


def Z3_density(inv):
    """Z_(3) of arXiv:2509.19016 (polynomial part, rational part)."""
    R, W2, W3, Z2, Z3, WZZ = (inv[k] for k in ("R", "C2", "C3", "Z2", "Z3", "WZZ"))
    pol = R ** 3 / 144 + R * W2 / 8 - R * Z2 / 4 + W3 * Fr(5, 2) + 3 * WZZ + Z3
    D = WZZ * W2 - 2 * W3 * Z2
    rat = Fr(9, 2) * W3 * Z3 * W2 / D
    return pol, rat


def Z4_density(inv):
    """Z_(4) of arXiv:2509.19016 (polynomial part, rational part)."""
    R, W2, W3, Z2, Z3, Z4, WZZ, XX = (inv[k] for k in ("R", "C2", "C3", "Z2", "Z3", "Z4", "WZZ", "XX"))
    pol = (R ** 4 / 1728 + R * R * W2 / 48 - R * R * Z2 / 24 + R * W3 * Fr(5, 6) + R * WZZ + R * Z3 / 3
           - Fr(9, 4) * W2 * Z2 + 21 * XX + W2 * W2 / 2 - 3 * Z4 + Fr(3, 2) * Z2 * Z2)
    D = WZZ * W2 - 2 * W3 * Z2
    rat = 3 * W3 * Z3 / D * (4 * WZZ + R * W2 / 2 + 6 * W3)
    return pol, rat


# ------------------------------------------------------------------------------------------------ jets
def zero_jet():
    z = Fr(0)
    return ([[z] * 4 for _ in range(4)], [[[z] * 4 for _ in range(4)] for _ in range(4)],
            [[[[z] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)])


def rand_jet(rng, mask=None, coords=(0, 1, 2, 3), den=16):
    g0, g1, g2 = zero_jet()
    r = lambda: Fr(rng.randint(-den, den), den)
    for a in range(4):
        for b in range(a, 4):
            if mask is not None and not mask(a, b):
                continue
            g0[a][b] = g0[b][a] = r()
            for c in coords:
                g1[a][b][c] = g1[b][a][c] = r()
            for i, c in enumerate(coords):
                for d in coords[i:]:
                    v = r()
                    g2[a][b][c][d] = g2[a][b][d][c] = g2[b][a][c][d] = g2[b][a][d][c] = v
    return g0, g1, g2


def comb(j1, j2, c1=1, c2=1):
    f = lambda A, B: (np.array(A, dtype=object) * Fr(c1) + np.array(B, dtype=object) * Fr(c2)).tolist()
    return f(j1[0], j2[0]), f(j1[1], j2[1]), f(j1[2], j2[2])


def jet_from_functions(gfun, point):
    """gfun: sympy Matrix in symbols; point: dict symbol->Rational, ordered coords = list(point.keys()).
    Exact rational 2-jet by symbolic differentiation (functions, not random jets)."""
    import sympy as sp
    X = list(point.keys())
    ev = lambda e: Fr(int(sp.numer(sp.nsimplify(e.subs(point)))), int(sp.denom(sp.nsimplify(e.subs(point)))))
    g0 = [[ev(gfun[a, b]) for b in range(4)] for a in range(4)]
    g1 = [[[ev(sp.diff(gfun[a, b], X[c])) for c in range(4)] for b in range(4)] for a in range(4)]
    g2 = [[[[ev(sp.diff(gfun[a, b], X[c], X[d])) for d in range(4)] for c in range(4)] for b in range(4)] for a in range(4)]
    return g0, g1, g2


if __name__ == "__main__":
    # self-test: Schwarzschild, M = 1, r = 3, theta = pi/2 : C2 = 48 M^2/r^6, omega = C3/C2 = 2M/r^3, R = 0
    import sympy as sp
    t, r, th, ph = sp.symbols("t r theta phi")
    M = sp.Integer(1)
    f = 1 - 2 * M / r
    # use cos-free chart: theta -> pi/2 + u, sin^2 = cos^2 u ~ exact at u = 0 after differentiation
    g = sp.diag(-f, 1 / f, r ** 2, r ** 2 * sp.cos(th) ** 2)
    j = jet_from_functions(g, {t: sp.Integer(0), r: sp.Integer(3), th: sp.Integer(0), ph: sp.Integer(0)})
    inv = invariants(j)
    print({k: v for k, v in inv.items()})
    print("C2 expected", Fr(48, 3 ** 6), "omega expected", Fr(2, 27), "got", (inv["C3"] / inv["C2"]))
