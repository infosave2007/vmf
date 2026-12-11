#!/usr/bin/env python3
"""Candidate G: common engine.

Lovelock densities for metrics whose curvature operator is diagonal in an orthonormal frame
(R^{ab}_{cd} = K_ab (delta^a_c delta^b_d - delta^a_d delta^b_c), no sum).  Then

    L_n = (1/2^n) delta^{a1 b1 ... an bn}_{c1 d1 ... cn dn} R^{c1 d1}_{a1 b1} ... R^{cn dn}_{an bn}
        = 2^n n! * sum over sets of n disjoint index pairs of prod K_pair            (L_1 = R, L_2 = Gauss-Bonnet).

Index set = 4 'external' indices (individually labelled) + p 'internal' indices that are all equivalent
(K_ey[a] for an external-internal pair, K_yy for an internal-internal pair).  The number of ways to pick the
internal partners is a polynomial in p (falling factorial), so p can be kept symbolic and the D -> 4 limit
(coefficient of p^1) taken exactly: falling(p, m) -> p (-1)^(m-1) (m-1)!  for m >= 1.
"""
from __future__ import annotations

import itertools
import math

import sympy as sp


def partial_matchings(items):
    """All sets of disjoint pairs (including the empty set) of a list of items."""
    items = list(items)
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    # first unused
    for m in partial_matchings(rest):
        yield m
    for i, other in enumerate(rest):
        rem = rest[:i] + rest[i + 1:]
        for m in partial_matchings(rem):
            yield [(first, other)] + m


def lovelock_terms(n, ext, Kee, Key, Kyy):
    """Yield (m, q, product) for every configuration: m = number of internal indices used, q = number of
    internal-internal pairs.  The multiplicity for p internal dimensions is falling(p, m)/(2^q q!)."""
    ext = list(ext)
    for pm in partial_matchings(ext):
        used = {a for pr in pm for a in pr}
        rest = [a for a in ext if a not in used]
        j = len(pm)
        if j > n:
            continue
        base = sp.Integer(1)
        for (a, b) in pm:
            base *= Kee[frozenset((a, b))]
        for k in range(len(rest) + 1):
            if j + k > n:
                break
            q = n - j - k
            for S in itertools.combinations(rest, k):
                prod = base
                for a in S:
                    prod *= Key[a]
                prod *= Kyy ** q
                yield (k + 2 * q, q, prod)


def lovelock_general_p(n, ext, Kee, Key, Kyy, p):
    """Exact L_n in 4 + p dimensions (p symbolic or integer)."""
    tot = 0
    for m, q, prod in lovelock_terms(n, ext, Kee, Key, Kyy):
        tot += sp.ff(p, m) / (2 ** q * sp.factorial(q)) * prod
    return 2 ** n * sp.factorial(n) * tot


def lovelock_order_p(n, ext, Kee, Key, Kyy):
    """Return (L_n^{(0)}, L_n^{(1)}): the p^0 and p^1 coefficients of L_n in 4 + p dimensions."""
    L0, L1 = 0, 0
    for m, q, prod in lovelock_terms(n, ext, Kee, Key, Kyy):
        if m == 0:
            L0 += prod
        else:
            L1 += sp.Integer((-1) ** (m - 1) * math.factorial(m - 1)) / (2 ** q * math.factorial(q)) * prod
    c = 2 ** n * math.factorial(n)
    return c * L0, c * L1


# ---------------------------------------------------------------- sectional curvatures
def static_curvatures(N, f, phi, r, lam):
    """ds^2 = -N^2 f dt^2 + dr^2/f + r^2 dOmega_2 + e^{2 phi(r)} dSigma_p(lam)   (functions of r)."""
    A = N * sp.sqrt(f)
    d = lambda X: sp.diff(X, r)
    Ktr = -sp.sqrt(f) * d(sp.sqrt(f) * d(A)) / A
    Kt_th = -f * d(A) / A / r
    Kr_th = -d(f) / (2 * r)
    K_thph = (1 - f) / r ** 2
    Kt_y = -f * d(A) / A * d(phi)
    Kr_y = -(f * (d(phi, ) ** 2 + d(d(phi))) + d(f) * d(phi) / 2)
    Kth_y = -f * d(phi) / r
    Kyy = lam * sp.exp(-2 * phi) - f * d(phi) ** 2
    ext = ['t', 'r', 'th', 'ph']
    Kee = {frozenset(('t', 'r')): Ktr, frozenset(('t', 'th')): Kt_th, frozenset(('t', 'ph')): Kt_th,
           frozenset(('r', 'th')): Kr_th, frozenset(('r', 'ph')): Kr_th, frozenset(('th', 'ph')): K_thph}
    Key = {'t': Kt_y, 'r': Kr_y, 'th': Kth_y, 'ph': Kth_y}
    return ext, Kee, Key, Kyy


def flrw_curvatures(Nl, a, phi, t, lam, k=0):
    """ds^2 = -N(t)^2 dt^2 + a(t)^2 dSigma_3(k) + e^{2 phi(t)} dSigma_p(lam)."""
    D = lambda X: sp.diff(X, t) / Nl
    H = D(a) / a
    h = D(phi)
    Ktx = D(D(a)) / a
    Kxx = H ** 2 + k / a ** 2
    Kty = D(h) + h ** 2
    Kxy = H * h
    Kyy = h ** 2 + lam * sp.exp(-2 * phi)
    ext = ['t', 'x1', 'x2', 'x3']
    Kee = {}
    for (i, j) in itertools.combinations(ext, 2):
        Kee[frozenset((i, j))] = Ktx if 't' in (i, j) else Kxx
    Key = {'t': Kty, 'x1': Kxy, 'x2': Kxy, 'x3': Kxy}
    return ext, Kee, Key, Kyy


def euler_lagrange(L, q, x):
    """E_q = dL/dq - d/dx dL/dq' + d^2/dx^2 dL/dq''   (q a sympy Function of x)."""
    q1, q2 = sp.diff(q, x), sp.diff(q, x, 2)
    return sp.diff(L, q) - sp.diff(sp.diff(L, q1), x) + sp.diff(sp.diff(L, q2), x, 2)
