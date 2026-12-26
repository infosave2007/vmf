"""Own linear system on delta Psi=delta theta=0 slices, scaled by sqrt(P), P=rho+p of matter.

Tail (per mode): u, pi/sqrtP, z, dr/P, qr/sqrtP, dm/P, qm/sqrtP. The density of the component that
dominates P is not taken from its own equation but from the energy constraint 2Kz = v pi+V'u+dr+dm
(another scheme than the enthalpy weighting of V6). s=3q/(2K) is not a variable.
source: optional mode with d ln c_r=1, d ln c_m=mpow (modulated reheating).
"""
import math
import numpy as np
from bg import Model, settled, PER, HBAR, E_B, M_PL

X_S = 1.5824228187682565e-115
X0 = 1.5824228041267403e-112
N0 = 62.58653744480813           # author's epoch, used only to define k0
K0 = math.sqrt(X0 / 3) * math.exp(N0)


def pieces(b, T, K):
    P, v = b["P"], b["v"]
    r = math.sqrt(P)
    u, pi, z, dr, qr, dm, qm = T[0], T[1] * r, T[2], T[3] * P, T[4] * r, T[5] * P, T[6] * r
    w = (v * v, 4 * b["rr"] / 3, b["rm"])
    top = w.index(max(w))
    own = 2 * K * z - b["V1"] * u
    if top == 0:
        pi = (own - dr - dm) / v
    elif top == 1:
        dr = own - v * pi - dm
    else:
        dm = own - v * pi - dr
    dp = v * pi - b["V1"] * u + dr / 3
    alpha = -(2 * K * z + 3 * dp) / (2 * K + 3 * P)
    return u, pi, z, dr, qr, dm, qm, alpha


def make_extra(k, modes=1, source=False, mpow=0.75):
    def extra(stage, b, tail):
        K = (k * math.exp(-b["N"]))**2
        P, v, H, Fr, Fm = b["P"], b["v"], b["H"], b["Fr"], b["Fm"]
        r = math.sqrt(P)
        F = Fr + Fm
        vd = -3 * H * v - b["V1"] - F
        g = (2 * v * vd + 4 / 3 * (-4 * H * b["rr"] + Fr * v) - 3 * H * b["rm"] + Fm * v) / (2 * P)   # d ln sqrtP/dt
        out = []
        for j in range(modes):
            u, pi, z, dr, qr, dm, qm, al = pieces(b, tail[7 * j:7 * j + 7], K)
            q = v * u + qr + qm
            sF, sr, sm = (Fr + mpow * Fm, Fr * v, mpow * Fm * v) if (source and j == modes - 1) else (0.0, 0.0, 0.0)
            d = [pi + v * al,
                 (-(K + b["V2"]) * u - 3 * H * pi - (3 * H * v + b["V1"] + F) * al - 3 * F * pi / v - sF) / r - g * pi / r,
                 H * al - q / 2,
                 (-4 * H * dr - 4 * H * b["rr"] * al - K * qr + 4 * Fr * pi + Fr * v * al + sr) / P - 2 * g * dr / P,
                 (-3 * H * qr + dr / 3 + 4 / 3 * b["rr"] * al + Fr * u) / r - g * qr / r,
                 (-3 * H * dm - 3 * H * b["rm"] * al - K * qm + 4 * Fm * pi + Fm * v * al + sm) / P - 2 * g * dm / P,
                 (-3 * H * qm + b["rm"] * al + Fm * u) / r - g * qm / r]
            out += d
        return out
    return extra


def observe(b, tail, k):
    K = (k * math.exp(-b["N"]))**2
    u, pi, z, dr, qr, dm, qm, al = pieces(b, tail, K)
    q = b["v"] * u + qr + qm
    raw = [b["v"] * tail[1] * math.sqrt(b["P"]), b["V1"] * u, tail[3] * b["P"], tail[5] * b["P"], -2 * K * z]
    viol = abs(sum(raw)) / (b["P"] * abs(z) + sum(map(abs, raw)) + 1e-300)
    s = 1.5 * q / K
    return {"N": b["N"], "H": b["H"], "phi": b["phi"], "zeta": z - b["H"] * q / b["P"], "z": z, "Phi": -(z + b["H"] * s), "ham": viol, "u": u, "alpha": al,
            "delta_m_com": (dm + 3 * b["H"] * qm) / b["rm"] if b["rm"] > 0 else 0.0, "entropy": 3 * dr / (4 * b["rr"]) - dm / b["rm"] if b["rr"] > 0 and b["rm"] > 0 else 0.0}


ATOL = [1e-70, 1e-70, 1e-13, 1e-70, 1e-70, 1e-70, 1e-70]


def run(m, phi, k, starts=((0.0, 1.0),), source=False, stop_N=None, rtol=1e-9, mpow=0.75):
    """starts: (u,z) at the bounce per mode; with source=True the last mode starts from zero."""
    V, V1, _ = m.V(phi)
    v = math.sqrt(2 * (m.rho_of_x(1.0) - V))
    tail = []
    for u, z in starts:
        tail += [u, (2 * k * k * z - V1 * u) / v / v, z, 0, 0, 0, 0]
    return m.cycle(phi, rtol=rtol, y_extra=tail, extra=make_extra(k, len(starts), source, mpow), atol_extra=ATOL * len(starts), stop_N=stop_N)


def trace(m, segs, k, modes=1, stages=None, every=1):
    rows = []
    for i, (st, sol) in enumerate(segs):
        nb = 4 if st == "N" else 5
        for c, y in list(zip(sol.t, sol.y.T))[::every]:
            b = m.point(st, c, y)
            rows.append([st, i] + [observe(b, y[nb + 7 * j:nb + 7 * j + 7], k) for j in range(modes)])
    return rows


def at_N(m, segs, N, k, j=0):
    for st, sol in segs:
        if st == "N" and sol.t[0] <= N <= sol.t[-1]:
            y = sol.sol(N)
            return observe(m.point(st, N, y), y[4 + 7 * j:11 + 7 * j], k)
    raise ValueError(N)
