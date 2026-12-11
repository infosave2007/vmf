#!/usr/bin/env python3
"""T4 loops: one-loop corrections fixed by the action (on-shell vacuum conditions) and their shift of D(x).

On-shell rule: every vacuum loop whose divergences are polynomials in W^2, W^4 (U(1)-symmetric counterterms present in
the action) is renormalised by U'(W0) = 0, U''(W0) = m_W^2; for a loop V = kappa y^4 ln y^2 this leaves
  dV(y) = kappa [y^4 ln y^2 - 3/2 y^4 + 2 y^2]   (dV'(1) = dV''(1) = 0).
  A loop   : kappa_A = +3 m_omega^4 /(64 pi^2)        (3 dof, m_A = q_phi W)
  N loop   : kappa_N = -8 M^4 /(64 pi^2)              (p, n Dirac sea, M* = g_s W; fermion determinant even in M -> W^2, W^4 suffice)
  W loop   : V = (1/64 pi^2) m_W(y)^4 [ln(m_W(y)^2/m_W^2) - 3/2], m_W(y)^2 = lambda W0^2 (3 y^2 - 1), same two conditions (numerical)
In-medium W loop: m_W^2 -> m_W^2 - q_phi^2 A0^2; after the on-shell omega-mass condition the remainder is
  (1/64 pi^2)[ (q^2 A0^2) delta^2/m_W^2 - (q^2 A0^2)^3/(3 m_W^2) ] (delta = m_W(y)^2 - m_W^2), evaluated as a size.
R3 (TW99 host) Dirac-sea source with M* = M y - Phi needs counterterms in Phi y, Phi^2, ... that the action does not
contain -> not derivable; size from Chin's RHA subtraction (counterterms through (M - M*)^4) as a sensitivity only.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t4_core as T  # noqa: E402

PI2 = math.pi ** 2
L4 = T.LAMBDA4
mW2 = 2 * T.LAM * T.W0 ** 2


def dV_kappa_prime(y, kappa):
    # d/dy kappa [y^4 ln y^2 - 1.5 y^4 + 2 y^2]
    return kappa * (4 * y ** 3 * math.log(y * y) + 2 * y ** 3 - 6 * y ** 3 + 4 * y)


def W_loop_raw(y):
    m2 = T.LAM * T.W0 ** 2 * (3 * y * y - 1)
    return m2 * m2 * (math.log(m2 / mW2) - 1.5) / (64 * PI2)


def _W_loop_ct():
    # counterterms c2 y^2 + c4 y^4 such that total'(1) = total''(1) = 0
    h = 1e-4
    d1 = (W_loop_raw(1 + h) - W_loop_raw(1 - h)) / (2 * h)
    d2 = (W_loop_raw(1 + h) - 2 * W_loop_raw(1) + W_loop_raw(1 - h)) / h ** 2
    # c2: 2 c2 + 4 c4 = -d1 ; 2 c2 + 12 c4 = -d2
    c4 = (-(d2) + d1) / 8.0
    c2 = (-d1 - 4 * c4) / 2.0
    return c2, c4


C2W, C4W = _W_loop_ct()


def W_loop_prime(y):
    h = 1e-6
    return (W_loop_raw(y + h) - W_loop_raw(y - h)) / (2 * h) + 2 * C2W * y + 4 * C4W * y ** 3


KAPPA_A = 3 * T.M_OMEGA_NVG ** 4 / (64 * PI2)


def kappa_N(M):
    return -8 * M ** 4 / (64 * PI2)


def chin_dVdM(Ms, M):
    d = M - Ms
    return -(4 / (16 * PI2)) * (4 * Ms ** 3 * math.log(Ms / M) + Ms ** 3 - M ** 3 + 7 * M * M * d - 13 * M * d * d + 25.0 / 3.0 * d ** 3)


def y_with_extra(kind, n_fm3, extra):
    """Solve the W equation at symmetric density with extra dV'(y) terms (list of callables of y, and of (y, M*) for R3)."""
    n = n_fm3 * T.HC3
    np_ = nn_ = 0.5 * n
    kp = kn = T.kf(np_)
    if kind == "R0":
        b = T.BareNVG()
        f = lambda y: b._F(y, kp, kn, n) + sum(e(y, None) for e in extra)
        return brentq(f, 0.9, 1.1, xtol=1e-15, rtol=1e-15)
    m = T.TW99W(kind)
    gw, _ = m.coupling("w", n)
    S = gw * gw * n * n / m.p["m_w"] ** 2
    if kind == "R2":
        f = lambda y: T.dU_W(y) - S / y ** 3 + sum(e(y, None) for e in extra)
        return brentq(f, 0.99, 1.05, xtol=1e-15, rtol=1e-15)

    def f(y):
        Phi = m._phi_root(kp, kn, n, y)
        Ms = m.Mp * y - Phi
        rs = 2 * T.fermi(kp, Ms)[2] * m.Mp
        return T.dU_W(y) + rs - S / y ** 3 + sum(e(y, Ms) for e in extra)
    return brentq(f, 0.95, 1.05, xtol=1e-15, rtol=1e-15)


def dip(kind, extra, xs=(1.0, 2.0, 2.8, 3.0, 4.0)):
    n0 = 0.16 if kind == "R0" else 0.15301
    ys = {x: y_with_extra(kind, x * n0, extra) for x in xs}
    return {str(x): {"y": ys[x], "D_percent": 100 * (1 - ys[1.0] / ys[x])} for x in xs}


def main():
    A = lambda y, Ms: dV_kappa_prime(y, KAPPA_A)
    Wl = lambda y, Ms: W_loop_prime(y)
    N0 = lambda y, Ms: dV_kappa_prime(y, kappa_N(T.MN_BARE))
    N3 = lambda y, Ms: dV_kappa_prime(y, kappa_N(939.0))          # W-direction part only (Phi = 0 subtraction)
    CH = lambda y, Ms: 939.0 * chin_dVdM(Ms, 939.0)              # Chin RHA source along W (sensitivity, not derivable)
    out = {"kappa_A_MeV4": KAPPA_A, "kappa_N_MeV4": kappa_N(939.0), "Lambda4_MeV4": L4,
           "kappa_A_over_Lambda4": KAPPA_A / L4, "kappa_N_over_Lambda4": kappa_N(939.0) / L4,
           "W_loop_counterterms": {"c2": C2W, "c4": C4W}}
    res = {}
    for kind, sets in (("R0", {"tree": [], "A+W+N (on-shell, derivable)": [A, Wl, N0]}),
                       ("R2", {"tree": [], "A+W (on-shell, derivable)": [A, Wl]}),
                       ("R3", {"tree": [], "A+W+N_Wdir (on-shell)": [A, Wl, N3], "Chin_RHA_Wsource (sensitivity, NOT derivable)": [CH]})):
        res[kind] = {k: dip(kind, v) for k, v in sets.items()}
        t = res[kind]["tree"]
        for k in sets:
            if k == "tree":
                continue
            res[kind][k]["shift_of_D_vs_tree_percent"] = {x: res[kind][k][x]["D_percent"] - t[x]["D_percent"] for x in t}
    out["dips"] = res
    # in-medium W-loop remainder (size), TW99 R2 at 4 n0
    m = T.TW99W("R2")
    sizes = {}
    for x in (2.0, 3.0, 4.0):
        st = m.snm(x * 0.15301)
        qA2 = (T.Q_PHI * st["omega"]) ** 2
        delta = T.LAM * T.W0 ** 2 * (3 * st["y"] ** 2 - 1) - mW2
        rem = (qA2 * delta ** 2 / mW2 - qA2 ** 3 / (3 * mW2)) / (64 * PI2)
        evec = 0.5 * st["gw"] * st["omega"] * x * 0.15301 * T.HC3
        sizes[str(x)] = {"q2A0^2_MeV2": qA2, "remainder_MeV4": rem, "vector_energy_MeV4": evec, "ratio": rem / evec}
    out["in_medium_W_loop_remainder"] = sizes
    # Chin-RHA size of the W source at n0 vs Fermi-sea source (R3)
    m3 = T.TW99W("R3")
    s = m3.snm(0.15301)
    Ms = 939.0 - s["Phi"]
    kp = T.kf(0.5 * 0.15301 * T.HC3)
    out["R3_sources_at_n0_MeV4"] = {"fermi_sea_M_ns": 2 * T.fermi(kp, Ms)[2] * 939.0, "chin_vacuum_M_dVdM": 939.0 * chin_dVdM(Ms, 939.0),
                                     "vector_minus_Cn2": -s["gw"] ** 2 * (0.15301 * T.HC3) ** 2 / 783.0 ** 2, "Mstar": Ms}
    # induced omega^4 (tree W-omega mixing)
    out["zeta_eq"] = {"formula": "zeta_eq = 6 q_phi^4 /(lambda g_omega^4)", "g_10.12": 6 * T.Q_PHI ** 4 / (T.LAM * 10.12 ** 4),
                      "g_TW99_n0_13.29": 6 * T.Q_PHI ** 4 / (T.LAM * 13.29015 ** 4), "FSUGold": 0.06, "Bridge8_zeta_rmf": 0.0165}
    (HERE / "t4_results_loops.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
