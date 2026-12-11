#!/usr/bin/env python3
"""E_eibi step 1: EiBI FLRW (C1, C4 cosmological part, C5, C6).

Units: 8 pi G = c = 1, rho in units of rho_c, kappa = s / rho_c with s = sign(kappa) (|kappa| fixed by
8 pi G |kappa| rho_c = 1).  Time unit t_u = 1/sqrt(8 pi G rho_c) = ell/(sqrt(3) c).

Exact relations (perfect fluid, lambda = 1):
  tau = [(1 + k rho)(1 - k p)^3]^(-1/2);  X = (1 + k rho)(1 - k p);  b = a X^(1/4);  U = (1 - k p)^(3/2)/(1 + k rho)^(1/2)
  q-frame Friedmann (GR for q with apparent fluid): H_q^2 = rho_q/3, rho_q = (1 - tau)/k + tau (rho + 3 p)/2
  physical:  H^2 = U H_q^2 / D^2,  D = 1 + (1/4) dlnX/dlna.
Independent check: the residuals of q_mn = g_mn + k R_mn(q) (both 00 and ij) are evaluated with finite differences
of the numerically integrated a(t), i.e. without using the derived H^2 formula.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.integrate import quad
import mpmath as mp

OUT = Path(__file__).with_suffix(".json")
RHO_C_MEV4 = 1.4292e11
ELL_KM = 2.2017
C_KMS = 299792.458
T_U_S = ELL_KM / (math.sqrt(3.0) * C_KMS)


def fluid(x, w, s):
    """x = rho/rho_c; returns tau, X, U, rho_q, p_q (units rho_c)."""
    k = s
    p = w * x
    A, B = 1 + k * x, 1 - k * p
    tau = (A * B ** 3) ** -0.5
    X = A * B
    U = B ** 1.5 / A ** 0.5
    rq = (1 - tau) / k + tau * (x + 3 * p) / 2
    pq = (tau - 1) / k + tau * (x - p) / 2
    return tau, X, U, rq, pq


def H2(x, w, s):
    k = s
    p = w * x
    tau, X, U, rq, pq = fluid(x, w, s)
    dlnX = -3 * (x + p) * (k / (1 + k * x) - k * w / (1 - k * p))
    D = 1 + 0.25 * dlnX
    return U * (rq / 3.0) / D ** 2, D, rq


def H2_GR(x):
    return x / 3.0


def fluid_mp(x, w, s):
    k = mp.mpf(s); x = mp.mpf(x); p = w * x
    A, B = 1 + k * x, 1 - k * p
    tau = (A * B ** 3) ** mp.mpf(-0.5)
    rq = (1 - tau) / k + tau * (x + 3 * p) / 2
    pq = (tau - 1) / k + tau * (x - p) / 2
    return tau, A * B, B ** 1.5 / mp.sqrt(A), rq, pq


def H2_mp(x, w, s):
    k = mp.mpf(s); x = mp.mpf(x); p = w * x
    tau, X, U, rq, pq = fluid_mp(x, w, s)
    dlnX = -3 * (x + p) * (k / (1 + k * x) - k * w / (1 - k * p))
    D = 1 + dlnX / 4
    return U * (rq / 3) / D ** 2


def cq2(x, w, s):
    """apparent sound speed dp_q/drho_q (exact derivative, 40-digit arithmetic)."""
    with mp.workdps(40):
        w = mp.mpf(w)
        dp = mp.diff(lambda t: fluid_mp(t, w, s)[4], mp.mpf(x))
        dr = mp.diff(lambda t: fluid_mp(t, w, s)[3], mp.mpf(x))
        return float(dp / dr)


def scan(w, s):
    xs = np.concatenate([np.logspace(-12, -1, 23), np.linspace(0.1, 0.999999, 400)])
    rows = []
    for x in xs:
        if s > 0 and w > 0 and w * x >= 1:
            break
        h2, D, rq = H2(x, w, s)
        rows.append((x, h2, D, rq))
    return np.array(rows)


def bounce_limit(w, s=-1):
    eps = np.logspace(-2, -10, 9)
    vals = [H2(1 - e, w, s)[0] / e for e in eps]
    C = vals[-1]
    # Hdot at bounce: 2 H Hdot = C d eps/dt, d eps/dt = 3 (1+w) x H -> Hdot = 1.5 (1+w) C
    Hdot = 1.5 * (1 + w) * C
    K = 12 * (Hdot ** 2)            # flat FLRW Kretschmann at H = 0: 12[(a''/a)^2 + H^4]
    return {"H2_over_eps_series": [float(v) for v in vals], "C": float(C), "Hdot_tu2": float(Hdot),
            "addot_over_a_tu2": float(Hdot), "Kretschmann_tu4": float(K), "Kretschmann_ell4": float(K * 9.0),
            "Ricci_scalar_ell2": float(6 * Hdot * 3.0)}


def field_eq_residuals(w, s=-1, x_vals=(0.1, 0.5, 0.9, 0.99)):
    """Independent check: build a(t) by integrating dlna/dt = -sqrt(H2) and evaluate the q-metric Ricci tensor
    from finite differences; check q_00 = g_00 + k R_00(q) and q_11 = g_11 + k R_11(q) (g = diag(-1, a^2))."""
    out = {}
    for xv in x_vals:
        lna0 = -math.log(xv) / (3 * (1 + w))      # a with rho = x0 a^-3(1+w), x0 = 1 at a = 1

        def rhs(t, y):
            x = math.exp(-3 * (1 + w) * y[0])
            return [-math.sqrt(H2(x, w, s)[0])]
        hstep = 1e-3 * (1 - xv + 1e-3)
        ts = np.array([-2, -1, 0, 1, 2]) * hstep
        sol = solve_ivp(rhs, (ts[0], ts[-1]), [lna0 + hstep * 2 * math.sqrt(H2(xv, w, s)[0])], t_eval=ts,
                        rtol=1e-13, atol=1e-15, method="DOP853")
        lna = sol.y[0]
        a = np.exp(lna)
        x = np.exp(-3 * (1 + w) * lna)
        tau, X, U, rq, pq = fluid(x, w, s)
        b = a * X ** 0.25
        # q = diag(-U, b^2): Ricci components (standard formulae for ds^2 = -U dt^2 + b^2 dx^2)
        db = np.gradient(b, ts, edge_order=2); ddb = np.gradient(db, ts, edge_order=2)
        dU = np.gradient(U, ts, edge_order=2)
        i = 2
        R00 = -3 * (ddb[i] / b[i] - 0.5 * dU[i] / U[i] * db[i] / b[i])
        R11 = (b[i] * ddb[i] + 2 * db[i] ** 2) / U[i] - 0.5 * b[i] * db[i] * dU[i] / U[i] ** 2
        k = s
        res00 = (-U[i]) - (-1 + k * R00)
        res11 = b[i] ** 2 - (a[i] ** 2 + k * R11)
        out[str(xv)] = {"res00_rel": float(res00 / U[i]), "res11_rel": float(res11 / b[i] ** 2)}
    return out


def tensor_modes(w, s=-1, ks=(0.1, 1.0, 10.0), x_start=0.01):
    """q-frame tensor equation in physical time t: d/dt(b^3 U^-1/2 hdot) + k^2 b U^1/2 h = 0 (h_g = h_q exactly).
    Integrated in ln a from x_start toward the bounce, Pi = b^3 U^-1/2 hdot; h(t) ~ -Pi_B/(c0 (t_B - t)) near t_B.
    k in units 1/(t_u c) at a = 1 (comoving, a normalised to 1 at x = 1)."""
    res = {}
    for kk in ks:
        def f(lna, y):
            x = min(math.exp(-3 * (1 + w) * lna), 1 - 1e-16)
            h2, _, _ = H2(x, w, s)
            H = -math.sqrt(max(h2, 1e-300))           # contracting
            tau, X, U, rq, pq = fluid(x, w, s)
            a = math.exp(lna)
            b = a * X ** 0.25
            h, Pi = y
            hdot = Pi / (b ** 3 * U ** -0.5)
            Pidot = -kk ** 2 * b * U ** 0.5 * h
            return [hdot / H, Pidot / H]
        lna_s = -math.log(x_start) / (3 * (1 + w))
        rows = []
        y = [1.0, 0.0]
        prev = lna_s
        for eps in np.logspace(-1, -12, 23):
            lna_t = -math.log(1 - eps) / (3 * (1 + w))
            sol = solve_ivp(f, (prev, lna_t), y, rtol=1e-10, atol=1e-14, method="LSODA")
            y = sol.y[:, -1].tolist(); prev = lna_t
            rows.append({"eps": float(eps), "h": float(y[0]), "Pi": float(y[1])})
        res[str(kk)] = rows
    return res


def main():
    out = {"units": {"t_u_s": T_U_S, "rho_c_MeV4": RHO_C_MEV4, "ell_km": ELL_KM,
                     "kappa_geom_km2": ELL_KM ** 2 / 3.0}}
    # sign test: which sign bounces (H^2 -> 0 at finite rho with H^2 > 0 before)
    sign = {}
    for s in (-1, +1):
        for w, name in ((1 / 3, "radiation"), (0.0, "dust")):
            arr = scan(w, s)
            pos = bool(np.all(arr[:, 1] > 0))
            last = arr[-1]
            sign[f"s={s}_{name}"] = {"H2_positive_on_scan": pos, "x_max_scanned": float(last[0]), "H2_at_xmax": float(last[1]),
                                     "H2_over_H2GR_at_xmax": float(last[1] / H2_GR(last[0]))}
    # kappa > 0 radiation: approaches 1 - k p = 0 at x = 3; dust: no barrier
    xs = [2.9, 2.99, 2.999, 2.9999]
    sign["s=+1_radiation_near_x3"] = [{"x": x, "H2": H2(x, 1 / 3, +1)[0]} for x in xs]
    xs = [10, 100, 1e4, 1e6, 1e8]
    sign["s=+1_dust_large_x"] = [{"x": x, "H2": H2(x, 0.0, +1)[0], "H2_limit_8_over_3k": 8 / 3} for x in xs]
    out["sign_test"] = sign
    out["bounce"] = {}
    for w, name in ((1 / 3, "radiation"), (0.0, "dust"), (1.0, "stiff")):
        bl = bounce_limit(w)
        # time from x = 0.05 to the bounce: t = int dx / (3 (1+w) x |H|), x = 1 - u^2
        f = lambda u: 2 * u / (3 * (1 + w) * (1 - u * u) * math.sqrt(H2(1 - u * u, w, -1)[0])) if u > 1e-9 else 2 / (3 * (1 + w) * math.sqrt(bl["C"]))
        tq = quad(f, 0.0, math.sqrt(0.95), limit=200)[0]
        tgr = quad(lambda x: 1 / (3 * (1 + w) * x * math.sqrt(x / 3)), 0.05, 1.0)[0]
        bl["t_x0.05_to_bounce_tu"] = tq
        bl["t_x0.05_to_bounce_s"] = tq * T_U_S
        bl["GR_t_x0.05_to_x1_tu"] = tgr
        # a(t) near the bounce: a/a_B - 1 = (Hdot_B/2) t^2
        bl["a_minus_aB_over_aB_vs_t"] = "Hdot_B t^2 / 2 with Hdot_B = %.6f t_u^-2 = %.6f c^2/ell^2" % (bl["Hdot_tu2"], 3 * bl["Hdot_tu2"])
        bl["field_eq_residuals"] = field_eq_residuals(w)
        # c_q^2 along the way
        xg = np.concatenate([np.logspace(-6, -1, 11), np.linspace(0.15, 0.99, 15)])
        c2 = [cq2(x, w, -1) for x in xg]
        bl["cq2"] = [{"x": float(x), "cq2": float(c)} for x, c in zip(xg, c2)]
        if w > 0:
            bl["cq2_zero_x"] = float(brentq(lambda x: cq2(x, w, -1), 1e-4, 0.999))
        else:
            bl["cq2_small_x_over_x"] = float(cq2(1e-4, w, -1) / 1e-4)
        bl["q_metric_at_bounce"] = "b = a X^(1/4) -> 0 and U -> infinity as X ~ eps -> 0: q degenerate (curvature of the connection R_mn(Gamma) ~ tau/k -> infinity)"
        out["bounce"][name] = bl
    # radiation temperature at bounce
    gstar = {"61.75 (u,d,s,g,gamma,e,mu,3nu; ideal gas)": 61.75, "47.5 (lattice-QCD-like interacting value at ~0.3 GeV, rough)": 47.5,
             "106.75 (full SM)": 106.75}
    out["T_max_MeV"] = {k: (30 * RHO_C_MEV4 / (math.pi ** 2 * g)) ** 0.25 for k, g in gstar.items()}
    # BBN: T = 1 MeV, g* = 10.75
    rho1 = math.pi ** 2 / 30 * 10.75 * 1.0
    x1 = rho1 / RHO_C_MEV4
    with mp.workdps(60):
        d1 = H2_mp(mp.mpf(x1), mp.mpf(1) / 3, -1) / (mp.mpf(x1) / 3) - 1
        series = {str(x): float((H2_mp(mp.mpf(x), mp.mpf(1) / 3, -1) / (mp.mpf(x) / 3) - 1) / mp.mpf(x) ** 2) for x in (1e-2, 1e-4, 1e-6)}
        series_dust = {str(x): float((H2_mp(mp.mpf(x), mp.mpf(0), -1) / (mp.mpf(x) / 3) - 1) / mp.mpf(x)) for x in (1e-2, 1e-4, 1e-6)}
    out["BBN"] = {"x_1MeV": x1, "dH2_over_H2_at_1MeV_60digits": float(d1), "dH_over_H_at_1MeV": float(d1) / 2,
                  "radiation_(dH2/H2)/x^2": series, "dust_(dH2/H2)/x": series_dust}
    # C5: GW vs light cone in matter: c_T^2/c_gamma^2 = (1 - k p)/(1 + k rho) = (1 + p/rho_c)/(1 - rho/rho_c)
    rho_crit_kgm3 = 8.5e-27
    rho_c_kgm3 = RHO_C_MEV4 / 197.3269804 ** 3 * 1.782661921e15
    out["C5"] = {"rho_c_kg_m3": rho_c_kgm3, "today_cosmic_x": rho_crit_kgm3 / rho_c_kgm3,
                 "cT_minus_1_today": 0.5 * rho_crit_kgm3 / rho_c_kgm3,
                 "ISM_1e-21kgm3_cT_minus_1": 0.5 * 1e-21 / rho_c_kgm3, "vacuum": "exactly 0 (vacuum EiBI = GR)"}
    out["tensor_modes_radiation"] = tensor_modes(1 / 3)
    out["tensor_modes_dust"] = tensor_modes(0.0)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("sign_test", "T_max_MeV", "BBN", "C5")}, indent=1))
    for n, b in out["bounce"].items():
        print(n, {k: b[k] for k in b if k not in ("cq2", "field_eq_residuals", "integrated", "H2_over_eps_series")})
        print("  residuals", b["field_eq_residuals"])
    for n in ("tensor_modes_radiation", "tensor_modes_dust"):
        for kk, rows in out[n].items():
            print(n, kk, [(r["eps"], round(r["h"], 4), r["Pi"]) for r in rows[::4]])


if __name__ == "__main__":
    main()
