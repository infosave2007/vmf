#!/usr/bin/env python3
"""F_w_gauss_bonnet step 3b (C2): the formal tracking (slow-manifold) branch of the static equations by Picard iteration.

Direct inward integration cannot follow the tracking branch inside the horizon (real exponents +-1/(s u ell) in proper
time, f3_static), so the branch is constructed as the fixed point of
    q_{n+1}(r) = 1 - s X[q_n]/(3 r^2),   X = psi^2/2 - s q'' psi (B^2-1)/(2D) + psi'(B-1)/2  (= r^2 GB/8),
    psi = 2 B nu' = N1/D,  N1 = 1 - B - 3 r^2 (q-1)^2,  D = r - s q'(1-3B),
    B' = (N1 - 2 s q'' B (B-1))/D    (regular through the horizon B = 0).
Units ell = 1.  Output: where the branch ends (melt q = 0, or the singular surface D = 0).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

OUT = Path(__file__).with_suffix(".json")
G, C, MSUN, ELL = 6.67430e-11, 2.99792458e8, 1.98847e30, 2201.6727557685685


def branch(Mg, s, u_out, u_in, n=6000, iters=60, relax=0.5, tol=1e-10):
    r_out, r_in = (2 * Mg / u_out) ** (1 / 3), (2 * Mg / u_in) ** (1 / 3)
    x = np.linspace(math.log(r_in), math.log(r_out), n)
    r = np.exp(x)
    q = 1 - 2 * s * Mg ** 2 / r ** 6
    dB_out = 4 * Mg ** 3 * s ** 2 * (36 * r_out - 67 * Mg) / (3 * r_out ** 10)
    hist = []
    ok = True
    for it in range(iters):
        sp_q = CubicSpline(x, q)
        q1 = sp_q(x, 1) / r
        q2 = (sp_q(x, 2) - sp_q(x, 1)) / r ** 2
        f1 = CubicSpline(x, q1)
        f2 = CubicSpline(x, q2)

        def rhs(xx, y):
            rr = math.exp(xx)
            Bv = y[0]
            qv, q1v, q2v = float(sp_q(xx)), float(f1(xx)), float(f2(xx))
            D = rr - s * q1v * (1 - 3 * Bv)
            N1 = 1 - Bv - 3 * rr ** 2 * (qv - 1) ** 2
            return [rr * (N1 - 2 * s * q2v * Bv * (Bv - 1)) / D]

        def dzero(xx, y):
            rr = math.exp(xx)
            return (rr - s * float(f1(xx)) * (1 - 3 * y[0])) / rr - 1e-3
        dzero.terminal = True
        sol = solve_ivp(rhs, (x[-1], x[0]), [1 - 2 * Mg / r_out + dB_out], method="LSODA", rtol=1e-11, atol=1e-13, t_eval=x[::-1], events=dzero)
        if sol.status == 1 or len(sol.t) < n:
            ok = False
            x_end = float(sol.t[-1])
            hist.append({"iter": it, "D_reached_zero_at_u": 2 * Mg / math.exp(3 * x_end), "q_there": float(sp_q(x_end))})
            break
        B = sol.y[0][::-1]
        D = r - s * q1 * (1 - 3 * B)
        N1 = 1 - B - 3 * r ** 2 * (q - 1) ** 2
        B1 = (N1 - 2 * s * q2 * B * (B - 1)) / D
        psi = N1 / D
        N1p = -B1 - 6 * r * (q - 1) ** 2 - 6 * r ** 2 * (q - 1) * q1
        Dp = 1 - s * q2 * (1 - 3 * B) + 3 * s * q1 * B1
        psip = N1p / D - N1 * Dp / D ** 2
        X = psi ** 2 / 2 - s * q2 * psi * (B ** 2 - 1) / (2 * D) + psip * (B - 1) / 2
        q_new = 1 - s * X / (3 * r ** 2)
        # keep the outer boundary on the perturbative tracking solution, relax in the interior
        change = float(np.max(np.abs(q_new - q)))
        q = (1 - relax) * q + relax * q_new
        hist.append({"iter": it, "max_change": change, "min_D_over_r": float(np.min(D / r)), "min_q": float(np.min(q))})
        if change < tol:
            break
    out = {"M_over_ell": Mg, "s": s, "u_out": u_out, "u_in": u_in, "converged": bool(ok and hist[-1].get("max_change", 1) < 1e-7),
           "iterations": len(hist), "last": hist[-1]}
    if ok:
        u = 2 * Mg / r ** 3
        out["profile_u_q_qdec_B/BS_D/r"] = [[float(u[i]), float(q[i]), float(1 - 2 * s * Mg ** 2 / r[i] ** 6), float(B[i] / (1 - 2 * Mg / r[i])), float(D[i] / r[i])]
                                            for i in np.linspace(0, n - 1, 13).astype(int)]
        out["min_D_over_r"] = float(np.min(D / r))
        out["q_min"] = float(np.min(q))
    return out


res = {}
for label, Msun_ in (("3 Msun", 3.0), ("10 Msun", 10.0), ("1e6 Msun", 1e6)):
    Mg = G * Msun_ * MSUN / C ** 2 / ELL
    u_h = (1 / (2 * Mg)) ** 2
    for s in (0.5, 1.0, 2.0, 4.0):
        key = f"{label}, s={s}"
        res[key] = []
        u_out = min(0.3 * u_h, 3e-3) if Msun_ < 100 else 3e-3
        z_list = (0.01, 0.03, 0.06, 0.08, 0.10, 0.12, 0.15, 0.2, 0.3)
        for z in z_list:  # z = s^2 u^3 at the inner edge
            u_in = (z / s ** 2) ** (1 / 3)
            if u_in <= u_out * 1.5:
                continue
            try:
                o = branch(Mg, s, u_out, u_in)
            except Exception as ex:  # noqa: BLE001
                o = {"u_in": u_in, "error": repr(ex)}
            o["z_in = s^2 u_in^3"] = z
            res[key].append(o)
            print(key, "z_in=%.3g u_in=%.3g" % (z, u_in), {k: o.get(k) for k in ("converged", "iterations", "last", "min_D_over_r", "q_min", "error")}, flush=True)
            if not o.get("converged", False):
                break
        good = [o for o in res[key] if o.get("converged")]
        if good:
            g = good[-1]
            res[key + " summary"] = {"largest_converged_z_in": g["z_in = s^2 u_in^3"], "u_in": g["u_in"], "q_at_inner_edge": g["profile_u_q_qdec_B/BS_D/r"][0][1],
                                     "D_over_r_at_inner_edge": g["profile_u_q_qdec_B/BS_D/r"][0][4], "u_melt_decoupling": math.sqrt(2 / s),
                                     "z_melt_decoupling": s ** 2 * math.sqrt(2 / s) ** 3}
OUT.write_text(json.dumps(res, indent=1, default=float))
