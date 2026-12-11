#!/usr/bin/env python3
"""I step 3a: two SMOOTH crossing null-dust fluxes on a 3 Msun GH black hole (double-null evolution, i_kernel).
Ingoing flux: Price law Ev(v) = L0 S(v) (v/v_i)^-p, p = 12, v_i = 1/kappa_plus.  Outgoing flux: Eu(u) = A * smoothstep(u; 0, u_w), u_w = 0.2: it starts at u = 0 (the first outgoing ray of the grid) and stays on.
(The outgoing flux must cover the whole grid: on rays with NO outgoing flux the exact e^{-2s} r_u is -1/2 and the truncation error,
 measured in i1b as +2.8e-6 (h/0.01)^2 e^{kappa_- v}, would play the role of a fake negative-energy outgoing flux.)
Question: do the curvature invariants stay bounded once the outgoing flux has finite width (the thin-shell models of steps 1-2 hide
the invariant eps^4 e^{-4s} T_uu T_vv inside the delta function)?
Recorded: per v-row maxima over u of K, R_mn R^mn, eps^4 e^{-4s} Tuu Tvv, min eps; on fixed u-lines: K(v), M(v), psi(v); layer-by-layer peak of K."""
import json, sys, time
from pathlib import Path
import numpy as np
from i_lib import *

P_EXP = 12
ms = 3.0
M0 = ms * MSUN
rm, rp = horizons(M0)
km, kp = kappas(M0)
v_i = 1.0 / kp
res = {"setup": {"M_sun": ms, "r_minus": rm, "r_plus": rp, "kappa_minus": km, "v_i": v_i, "p": P_EXP,
                 "initial ingoing ray": "r from r_minus + 0.9 down to r_minus + 0.25, gauge r_u = -1/2",
                 "outgoing flux": "Eu = A smoothstep(u, 0, 0.2) (C^2, ~ 10 (u/0.2)^3 near u = 0), on for all u > 0", "ingoing flux": "Ev = (p-1) eta_in M0/v_i * S(v) (v/v_i)^-p, S = smooth step over [v_i, v_i+1]"}}
r0 = rm + 0.9
U = 2 * (0.9 - 0.25)
u_w = 0.2


def run(eta_in, A, Nu, dv, kv_end, lines_u):
    Nv = int(round(kv_end / km / dv))
    L0 = (P_EXP - 1) * eta_in * M0 / v_i
    Ev = lambda v: L0 * smoothstep(v, v_i, v_i + 1.0)[0] * (np.asarray(v, float) / v_i) ** (-P_EXP)
    Eu = lambda u: A * smoothstep(u, 0.0, u_w)[0]
    idata = initial_data(M0, r0, Nu, Nv, U / Nu, dv, Eu=Eu, Ev=Ev, v0=v_i)
    lines = [int(round(x / (U / Nu))) for x in lines_u]
    t0 = time.time()
    out = evolve(idata, lines)
    out["time_s"] = time.time() - t0
    out["idata"] = idata
    return out


lines_u = [0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80, 1.20]
runs = []
for (eta_in, A) in ((1e-2, 2e-2), (1e-2, 2e-3), (1e-3, 2e-2)):
    per_res = []
    for Nu, dv in ((650, 0.02), (1300, 0.01), (2600, 0.005)):
        out = run(eta_in, A, Nu, dv, 46.0, lines_u)
        idata = out["idata"]
        vn = idata["vn"]
        kv = km * (vn - v_i)
        rows = out["rows"]
        kvr = 0.5 * (kv[1:] + kv[:-1])
        un = idata["un"]
        # cumulative outgoing energy on the initial ray: e(u) = M(u, v_i) - M0
        e_u = idata["M_row0"] - M0
        samp = {}
        for kk in (5, 10, 15, 20, 25, 30, 35, 40, 45):
            j = int(np.argmin(np.abs(kvr - kk)))
            samp[kk] = {"max K ell^4": float(rows[j, 0]), "u at max K": float(un[int(rows[j, 1])]), "max R_mn R^mn ell^4": float(rows[j, 2]),
                        "max eps^4 e^-4s Tuu Tvv": float(rows[j, 6]), "min eps": float(rows[j, 7]), "max psi ell^2": float(rows[j, 11]),
                        "max Cuu": float(rows[j, 8]), "max Cvv": float(rows[j, 9])}
        layer = []
        for l, uu in enumerate(lines_u):
            L = out["lines"][l]
            jm = int(np.argmax(L[:, 11]))
            layer.append({"u": uu, "e(u) = cumulative outgoing mass": float(e_u[out["line_idx"][l]]), "Eu(u)": float(idata["Eu_n"][out["line_idx"][l]]),
                          "peak K ell^4 on this line": float(L[jm, 11]), "kappa_minus (v - v_i) at peak": float(kv[jm]),
                          "M/M0 at end": float(L[-1, 9] / M0), "psi ell^2 at end": float(L[-1, 10]), "K ell^4 at end": float(L[-1, 11]),
                          "lam = e^-2s r_u at end": float(L[-1, 3]), "r at end": float(L[-1, 0])})
        per_res.append({"Nu": Nu, "dv": dv, "rc": out["rc"], "time_s": round(out["time_s"], 1), "dM_out total": float(e_u[-1]), "samples": samp, "layers": layer,
                        "global max K ell^4": float(rows[:, 0].max()), "kv of global max K": float(kvr[int(np.argmax(rows[:, 0]))])})
        print(eta_in, A, Nu, "rc", out["rc"], "t", round(out["time_s"], 1), "dMout %.3e" % e_u[-1], "| maxK at kv:", {k: "%.3g@u=%.3f" % (v["max K ell^4"], v["u at max K"]) for k, v in samp.items()}, flush=True)
        print("     layer peaks:", [(l["u"], "%.2e" % l["e(u) = cumulative outgoing mass"], "%.3g" % l["peak K ell^4 on this line"], round(l["kappa_minus (v - v_i) at peak"], 1), "%.3g" % l["M/M0 at end"]) for l in layer], flush=True)
    runs.append({"eta_in": eta_in, "A_out": A, "resolutions": per_res})
res["runs"] = runs
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
