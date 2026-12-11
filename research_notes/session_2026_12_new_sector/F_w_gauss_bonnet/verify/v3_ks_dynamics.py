#!/usr/bin/env python3
"""Verifier step 3: EXACT dynamics of Einstein + canonical W + f(W) GB in the Kantowski-Sachs minisuperspace,
started on the Schwarzschild interior (vacuum under the horizon), in units ell = 1, rho_c = 1, kappa = 3, field w = W/W0:

  L/rho_c = R/6 - (eps/2)(dw)^2 - (w^2-1)^2 - (s/12) w^2 GB,      physical eps = 4.15e-38; toy eps here.

Tracking: w^2 = 1 - s GB/24; fluctuation mass^2 = 8 w^2/eps; Z = (2/3) s^2 w^2 GB/eps  (= 8 s^2 u^2 w^2/eps).
Questions: (1) does a small deviation from tracking oscillate for Z < 1 and grow at the rate m/sqrt(Z-1) for Z > 1?
           (2) what is the end state of the interior: a de Sitter core with w = 0, or a singular end point?
The builder integrated the STATIC eps -> 0 system in r; here time evolution with finite eps (different equations, different code).
"""
import json
import math
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

KAP = 3.0
A, B, w, vA, vB, vw, N = sp.symbols("A B w vA vB vw N", real=True)
eps_s, s_s = sp.symbols("eps s", positive=True)
f = -s_s * w ** 2 / 12
L = (-2 * (2 * vA * B * vB + A * vB ** 2) / N + 2 * N * A) / (2 * KAP) + A * B ** 2 * (eps_s * vw ** 2 / (2 * N) - N * (w ** 2 - 1) ** 2) \
    - sp.diff(f, w) * vw * 8 * vA * (vB ** 2 / N ** 2 + 1) / N
qs, vs = [A, B, w], [vA, vB, vw]
Cons = sp.diff(L, N).subs(N, 1)
L1 = L.subs(N, 1)
Mmat = sp.Matrix(3, 3, lambda i, j: sp.diff(L1, vs[i], vs[j]))
Force = sp.Matrix([sp.diff(L1, qs[i]) - sum(sp.diff(L1, vs[i], qs[j]) * vs[j] for j in range(3)) for i in range(3)])
args = qs + vs + [eps_s, s_s]
M_f = sp.lambdify(args, Mmat, "numpy")
F_f = sp.lambdify(args, Force, "numpy")
C_f = sp.lambdify(args, Cons, "numpy")


def gb_ks(y, acc):
    """GB = d/dtau[8 vA (vB^2+1)] / (A B^2) for N = 1."""
    A_, B_, w_, vA_, vB_, vw_ = y
    return 8 * (acc[0] * (vB_ ** 2 + 1) + 2 * vA_ * vB_ * acc[1]) / (A_ * B_ ** 2)


def run(Mbh, T0, eps, s, delta, tmax=None, label=""):
    h = 2 * Mbh / T0 - 1
    GB0 = 48 * Mbh ** 2 / T0 ** 6
    g0 = s * GB0 / 24
    w0 = math.sqrt(1 - g0)
    # tracking velocity: d(w)/dtau = dw/dT * dT/dtau, dT/dtau = -sqrt(h); g ~ T^-6
    dwdT = (6 * g0 / T0) / (2 * w0)
    y0 = [math.sqrt(h), T0, w0 + delta, Mbh / T0 ** 2, -math.sqrt(h), dwdT * (-math.sqrt(h))]

    def cons_vA(v):
        yy = list(y0); yy[3] = v
        return float(C_f(*yy, eps, s))
    try:
        y0[3] = brentq(cons_vA, y0[3] * 0.5, y0[3] * 1.5, xtol=1e-15)
    except ValueError:
        pass

    def rhs(tt, y):
        Mm = np.array(M_f(*y, eps, s), dtype=float)
        Ff = np.array(F_f(*y, eps, s), dtype=float).ravel()
        return np.concatenate([y[3:], np.linalg.solve(Mm, Ff)])

    def ev_melt(tt, y):
        return y[2] - 1e-3
    ev_melt.terminal = True

    def ev_big(tt, y):
        return 3.0 - abs(y[2])
    ev_big.terminal = True

    def ev_det(tt, y):
        Mm = np.array(M_f(*y, eps, s), dtype=float)
        # normalised determinant: singular kinetic matrix = end of evolution
        return np.linalg.det(Mm) / (abs(Mm).max() ** 3 + 1e-300) - 1e-10 * np.sign(det0)
    det0 = np.linalg.det(np.array(M_f(*y0, eps, s), dtype=float))
    ev_det.terminal = True

    def ev_B(tt, y):
        return y[1] - 1e-3 * T0
    ev_B.terminal = True
    if tmax is None:
        tmax = 4 * math.pi * Mbh
    sol = solve_ivp(rhs, (0, tmax), y0, method="Radau", rtol=1e-9, atol=1e-13, events=[ev_melt, ev_big, ev_det, ev_B], dense_output=True, max_step=tmax / 2000)
    ts = np.linspace(0, sol.t[-1], 6000)
    Y = sol.sol(ts)
    Bt, wt = Y[1], Y[2]
    # deviation from the tracking value evaluated with the Schwarzschild GB at the same areal radius B (valid while backreaction is small)
    gtr = s * 48 * Mbh ** 2 / Bt ** 6 / 24
    wtr = np.sqrt(np.clip(1 - gtr, 1e-12, None))
    dev = wt - wtr
    Zt = (2 / 3) * s ** 2 * wtr ** 2 * (48 * Mbh ** 2 / Bt ** 6) / eps
    out = {"label": label, "M": Mbh, "T0": T0, "eps": eps, "s": s, "delta0": delta, "Z_initial": float(Zt[0]),
           "u_initial": 2 * Mbh / T0 ** 3, "constraint_initial": float(C_f(*y0, eps, s)), "constraint_final": float(C_f(*sol.y[:, -1], eps, s)),
           "end_reason": ["melt w->0", "|w|>3", "det(kinetic matrix)->0", "B->0"][[i for i, e in enumerate(sol.t_events) if len(e)][0]] if sol.status == 1 else ("tmax" if sol.status == 0 else "integrator failure"),
           "B_end": float(Bt[-1]), "u_end(Schw)": float(2 * Mbh / Bt[-1] ** 3), "w_end": float(wt[-1]), "w2_end": float(wt[-1] ** 2),
           "tau_end": float(sol.t[-1])}
    acc = rhs(0, sol.y[:, -1])[3:]
    out["GB_end"] = float(gb_ks(sol.y[:, -1], acc))
    # linear-regime analysis
    lin = (np.abs(dev) < 2e-3) & (ts > 0)
    sc = int(np.sum(np.diff(np.sign(dev[lin])) != 0)) if lin.sum() > 3 else 0
    out["sign_changes_in_linear_regime"] = sc
    grow = (np.abs(dev) > 10 * abs(delta)) & (np.abs(dev) < 1e3 * abs(delta)) & (np.abs(dev) < 2e-3)
    if grow.sum() > 20 and sc <= 1:
        sl = np.polyfit(ts[grow], np.log(np.abs(dev[grow])), 1)[0]
        Zm = float(np.mean(Zt[grow]))
        wm = float(np.mean(wtr[grow]))
        out["fitted_growth_rate"] = float(sl)
        out["Z_mean_in_fit"] = Zm
        out["predicted_rate m/sqrt(Z-1)"] = math.sqrt(8 * wm ** 2 / eps / (Zm - 1)) if Zm > 1 else None
    elif sc > 4:
        idx = np.where(lin)[0]
        zc = idx[:-1][np.diff(np.sign(dev[lin])) != 0]
        per = 2 * (ts[zc[-1]] - ts[zc[0]]) / (len(zc) - 1)
        Zm = float(np.mean(Zt[zc[0]:zc[-1] + 1])); wm = float(np.mean(wtr[zc[0]:zc[-1] + 1]))
        out["measured_omega"] = 2 * math.pi / per
        out["Z_mean"] = Zm
        out["predicted_omega m/sqrt(1-Z)"] = math.sqrt(8 * wm ** 2 / eps / (1 - Zm)) if Zm < 1 else None
    return out


res = {"units": "ell = 1, rho_c = 1, kappa = 3; 3 Msun: M = 2.01, 10 Msun: M = 6.71 (M = G M/c^2 in units of ell)"}
runs = []
# (1) growth-rate tests: short runs in the linear regime
M10 = 6.706
for Ztar, T0frac in ((0.3, None), (3.0, None), (30.0, None)):
    eps = 1e-3
    # choose T0 so that Z = Ztar: Z = 8 u^2 w^2/eps ~ 8 u^2/eps -> u = sqrt(Z eps/8); T0^3 = 2M/u
    u0 = math.sqrt(Ztar * eps / 8)
    T0 = (2 * M10 / u0) ** (1 / 3)
    if T0 >= 2 * M10 * 0.98:
        continue
    runs.append(run(M10, T0, eps, 1.0, 1e-7, tmax=1.2, label=f"linear test Z~{Ztar}"))
    runs.append(run(M10, T0, eps, 1.0, -1e-7, tmax=1.2, label=f"linear test Z~{Ztar}, negative delta"))
res["linear_tests"] = runs
# (2) fate of the interior: long runs from just under the horizon (or from where Z < 1 if possible)
fate = []
for Mbh, nm in ((2.012, "3 Msun"), (6.706, "10 Msun")):
    for eps in (1e-1, 1e-2, 1e-3):
        for s in (1.0, 2.0):
            for delta in (0.0, 1e-6, -1e-6):
                T0 = 0.9 * 2 * Mbh
                try:
                    o = run(Mbh, T0, eps, s, delta, label=f"fate {nm} eps={eps} s={s} delta={delta}")
                except Exception as e:  # noqa
                    o = {"label": f"fate {nm} eps={eps} s={s} delta={delta}", "error": str(e)[:200]}
                fate.append(o)
                print(o.get("label"), "->", o.get("end_reason"), "w2_end", o.get("w2_end"), "u_end", o.get("u_end(Schw)"), "GB_end", o.get("GB_end"), flush=True)
res["fate_runs"] = fate
res["fate_summary"] = {"n_runs": len(fate), "n_reach_melt": sum(1 for o in fate if o.get("end_reason") == "melt w->0"),
                       "end_reasons": {k: sum(1 for o in fate if o.get("end_reason") == k) for k in set(o.get("end_reason") for o in fate)}}
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
for o in runs:
    print(json.dumps(o, default=float))
print(res["fate_summary"])
