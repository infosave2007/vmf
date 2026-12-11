#!/usr/bin/env python3
"""Task J: common test machinery (declared tests D1-D4) for Lagrangian densities on perturbed 2-jets.
Units: ell = 1 (lengths in units of ell = 2.2017 km), c = G = 1."""
from __future__ import annotations

import random

import mpmath as mp

import j_engine as E

mp.mp.dps = 80
ONE = mp.mpf(1)
HALF = mp.mpf(1) / 2


def conv(x):
    return mp.mpf(x)


def mpjet(j):
    g0, g1, g2 = j
    f = lambda v: mp.mpf(v) if not isinstance(v, mp.mpf) else v
    return ([[f(x) for x in row] for row in g0], [[[f(x) for x in r2] for r2 in r1] for r1 in g1],
            [[[[f(x) for x in r3] for r3 in r2] for r2 in r1] for r1 in g2])


# ------------------------------------------------------------------------------------------------ backgrounds

def jet_minkowski():
    g0, g1, g2 = E.empty_jet(4, zero=mp.mpf(0))
    g0[0][0] = -ONE
    for i in (1, 2, 3):
        g0[i][i] = ONE
    return g0, g1, g2


def jet_flrw(H, Hdot):
    """k = 0 FLRW, cosmic time, Cartesian comoving coordinates (t, x, y, z), a(t0) = 1."""
    g0, g1, g2 = E.empty_jet(4, zero=mp.mpf(0))
    g0[0][0] = -ONE
    for i in (1, 2, 3):
        g0[i][i] = ONE
        g1[i][i][0] = 2 * H
        g2[i][i][0][0] = 2 * (2 * H * H + Hdot)
    return g0, g1, g2


def flrw_2d_values(H, Hdot):
    """(R2d, eta, tau, psi) of the k = 0 FLRW metric viewed as a warped product (derived in the report)."""
    return 2 * (Hdot + H * H), -(Hdot + 2 * H * H), (Hdot + H * H) ** 2 + H ** 4, H * H


def jet_static(f, f1, f2, r):
    """-f dt^2 + dr^2/f + r^2 dOmega at theta = pi/2, coordinates (t, r, theta, phi)."""
    g0, g1, g2 = E.empty_jet(4, zero=mp.mpf(0))
    g0[0][0] = -f
    g1[0][0][1] = -f1
    g2[0][0][1][1] = -f2
    g0[1][1] = 1 / f
    g1[1][1][1] = -f1 / f ** 2
    g2[1][1][1][1] = -f2 / f ** 2 + 2 * f1 ** 2 / f ** 3
    g0[2][2] = r * r
    g1[2][2][1] = 2 * r
    g2[2][2][1][1] = mp.mpf(2)
    g0[3][3] = r * r
    g1[3][3][1] = 2 * r
    g2[3][3][1][1] = mp.mpf(2)
    g2[3][3][2][2] = -2 * r * r
    return g0, g1, g2


def static_2d_values(f, f1, f2, r):
    return -f2, f1 / r, f1 ** 2 / (2 * r * r), (1 - f) / (r * r)


def hayward(M, r, ell=ONE):
    """f, f', f'' of f = 1 - 2 M r^2/(r^3 + 2 M ell^2)."""
    r_ = mp.mpf(r)
    F = lambda x: 1 - 2 * M * x ** 2 / (x ** 3 + 2 * M * ell ** 2)
    return F(r_), mp.diff(F, r_), mp.diff(F, r_, 2)


# ------------------------------------------------------------------------------------------------ Lagrangians

def L_parts(j):
    """All scalar quantities of interest for one jet."""
    inv = E.invariants(*j, HALF, ONE)
    out = {"inv": inv}
    try:
        bl = E.blocks_B(inv, ONE)
        P, Hc, T, K = bl["P"], bl["Hc"], bl["T"], bl["K"]
        lnP = mp.log(abs(P))
        out["B_P"] = P
        out["B_Hc"] = Hc
        out["B_T"] = T
        out["B_K"] = K
        out["B_GR"] = 2 * P - 4 * Hc + K
        out["B_liftedGB"] = P * K + 2 * (Hc ** 2 - T)          # equals GB/4 on spherical metrics
        out["B_n2_nolog"] = -2 * P * P - 8 * P * Hc - P * K - 6 * (Hc ** 2 - T)
        out["B_n2_logcoef"] = -2 * P * K - 4 * (Hc ** 2 - T)     # multiplies ln|P|
        out["B_n2"] = out["B_n2_nolog"] + out["B_n2_logcoef"] * lnP
        out["B_n3"] = -6 * P ** 3 - 12 * P * P * Hc - 3 * P * P * K - 12 * P * (Hc ** 2 - T)
        # resummed Hayward, ell = 1 (only meaningful for P < 1)
        H2 = 2 * P * (1 - 3 * P) / (1 - P) ** 2
        H3 = 4 / (1 - P) ** 2
        lg = mp.log(abs((1 - P) / P))
        H4 = 1 - P / (1 - P) + 2 * P * lg
        H4p = -1 / (1 - P) ** 2 + 2 * lg - 2 / (1 - P)
        out["B_hayward"] = H2 - H3 * Hc + H4 * K + 2 * H4p * (Hc ** 2 - T)
        out["B_hayward_minus_R"] = out["B_hayward"] - inv["R"]
    except ZeroDivisionError:
        for k in ("B_P", "B_Hc", "B_T", "B_K", "B_GR", "B_liftedGB", "B_n2_nolog", "B_n2_logcoef", "B_n2", "B_n3", "B_hayward",
                  "B_hayward_minus_R"):
            out[k] = mp.nan
    try:
        Z, pol, rat, D = E.Z_densities(inv, ONE, parts=True)
        for n in (3, 4, 5):
            out[f"A_Z{n}"] = Z[n]
            out[f"A_Z{n}_rat"] = rat[n]
        out["A_D"] = D
    except ZeroDivisionError:
        for n in (3, 4, 5):
            out[f"A_Z{n}"] = mp.nan
            out[f"A_Z{n}_rat"] = mp.nan
        out["A_D"] = mp.mpf(0)
    return out


def L_B_exact_2d(R2d, eta, tau, psi):
    """Spherical-sector values of the action-B quantities from the 2D quantities."""
    P, Hc, T, K = psi, eta, tau, R2d
    lnP = mp.log(abs(P))
    out = {"B_P": P, "B_Hc": Hc, "B_T": T, "B_K": K, "B_GR": 2 * P - 4 * Hc + K,
           "B_liftedGB": P * K + 2 * (Hc ** 2 - T),
           "B_n2": -2 * P * P - 8 * P * Hc - P * K - 6 * (Hc ** 2 - T) + (-2 * P * K - 4 * (Hc ** 2 - T)) * lnP,
           "B_n3": -6 * P ** 3 - 12 * P * P * Hc - 3 * P * P * K - 12 * P * (Hc ** 2 - T)}
    lg = mp.log(abs((1 - P) / P))
    H2 = 2 * P * (1 - 3 * P) / (1 - P) ** 2
    H3 = 4 / (1 - P) ** 2
    H4 = 1 - P / (1 - P) + 2 * P * lg
    H4p = -1 / (1 - P) ** 2 + 2 * lg - 2 / (1 - P)
    out["B_hayward"] = H2 - H3 * Hc + H4 * K + 2 * H4p * (Hc ** 2 - T)
    for n in (3, 4, 5):
        out[f"A_Z{n}"] = ((2 * n - 4) * (2 * n - 3) * psi ** n + 2 * n * (2 * n - 4) * psi ** (n - 1) * eta + n * psi ** (n - 1) * R2d
                         - 2 * n * (n - 1) * psi ** (n - 2) * (tau - eta ** 2))
    return out


# ------------------------------------------------------------------------------------------------ expansion tests

def eval_dir(bg, h, eps, h2=None):
    j = E.add_jets(bg, h, 1, eps)
    if h2 is not None:
        j = E.add_jets(j, h2, 1, eps * eps)
    return L_parts(j)


def scan(bg, h, keys, eps_list, h2=None):
    """returns {key: {eps: (L(+eps), L(-eps))}}"""
    res = {k: {} for k in keys}
    for e in eps_list:
        e = mp.mpf(e)
        p = eval_dir(bg, h, e, h2)
        m = eval_dir(bg, h, -e, h2)
        for k in keys:
            res[k][e] = (p[k], m[k])
    return res


def coefficients(sc, L0):
    """From a scan of one key: estimates of value, first and second order coefficients at each eps."""
    out = []
    for e, (p, m) in sorted(sc.items(), key=lambda kv: -kv[0]):
        out.append({"eps": e, "even_mean": (p + m) / 2, "L1": (p - m) / (2 * e), "Q": ((p + m) / 2 - L0) / e ** 2})
    return out


def f(x, n=12):
    try:
        return mp.nstr(x, n)
    except Exception:
        return str(x)


def rel(a, b):
    den = max(abs(a), abs(b))
    return abs(a - b) / den if den != 0 else mp.mpf(0)
