#!/usr/bin/env python3
"""V2b: two smooth crossing null-dust fluxes, 3 Msun, same physical data and same coordinates as builder's i4 (eta_in, A), own code (v2_lib)."""
import numpy as np, json, sys, time
from v2_lib import *
P = 12
ms = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
M0 = ms * MSUN
rm, rp = horizons(M0); km, kp = kappas(M0)
v_i = 1 / kp
r0, U, u_w = rm + 0.9, 1.3, 0.2
lines_u = [0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80, 1.20, 1.30]
KV = (10, 15, 20, 25, 30, 35, 40, 45)
res = {"M_sun": ms, "r_minus": rm, "kappa_minus": km, "v_i": v_i, "runs": []}
cases = [(1e-2, 2e-2), (1e-2, 2e-3), (1e-3, 2e-2)] if len(sys.argv) < 3 else [tuple(float(x) for x in sys.argv[2].split(","))]
for eta, A in cases:
    L0 = (P - 1) * eta * M0 / v_i
    Ev = lambda v: L0 * smooth(v, v_i, v_i + 1.0)[0] * (np.asarray(v, float) / v_i) ** (-P)
    Eu = lambda u: A * smooth(u, 0.0, u_w)[0]
    per = []
    for Nu, dv in ((350, 0.04), (700, 0.02), (1400, 0.01), (2800, 0.005)):
        t0 = time.time()
        Nv = int(round(46.0 / km / dv))
        o = run(M0, r0, ugrid(U, Nu, extra=lines_u), v_i, Nv, dv, Eu, Ev, lines_u=lines_u)
        kv = km * (o["vn"] - v_i)
        kvc = 0.5 * (kv[1:] + kv[:-1])
        samp = {}
        for k in KV:
            j = int(np.argmin(np.abs(kv - k))); jc = int(np.argmin(np.abs(kvc - k)))
            samp[k] = dict(maxK=float(o["rowmaxK"][j]), u_at=float(o["rowargK"][j]), maxK_fd=float(o["rowmaxKfd"][jc]), u_at_fd=float(o["rowargKfd"][jc]),
                           maxpsi=float(o["rowmaxpsi"][j]), Cv=float(o["maxCv"][jc]))
        lay = []
        for uu, i in zip(lines_u, o["lines_i"]):
            L = o["lines"][i]
            jm = int(np.argmax(L["K"]))
            lay.append(dict(u=uu, peakK=float(L["K"][jm]), kv_peak=float(kv[jm]), M_end=float(L["M"][-1] / M0), psi_end=float(L["psi"][-1]), K_end=float(L["K"][-1]),
                            N_end=float(np.exp(L["nu"][-1])), lnK_at={k: float(np.log(L["K"][int(np.argmin(np.abs(kv - k)))])) for k in KV},
                            M_at={k: float(L["M"][int(np.argmin(np.abs(kv - k)))] / M0) for k in KV}))
        # growth rate of row max between kv = 22 and 34
        j1, j2 = int(np.argmin(np.abs(kv - 22))), int(np.argmin(np.abs(kv - 34)))
        rate = float((np.log(o["rowmaxK"][j2]) - np.log(o["rowmaxK"][j1])) / (kv[j2] - kv[j1]))
        vmid = 0.5 * (o["vn"][j1] + o["vn"][j2])
        per.append(dict(Nu=Nu, dv=dv, samples=samp, layers=lay, rate_22_34=rate, rate_formula=float(4 - 2 * P / (km * vmid)), maxit=o["maxit"],
                        fd_vs_formula=o["fd_vs_formula"], maxCv_median=float(np.median(o["maxCv"])), maxCv_max=float(o["maxCv"].max()), time=round(time.time() - t0, 1)))
        print("eta %g A %g Nu %d: maxK(formula) %s" % (eta, A, Nu, {k: "%.3g@%.3f" % (s["maxK"], s["u_at"]) for k, s in samp.items()}), flush=True)
        print("      maxK(FD of s)  %s" % {k: "%.3g@%.3f" % (s["maxK_fd"], s["u_at_fd"]) for k, s in samp.items()})
        print("      vv-constraint residual (rows) %s | maxpsi %s" % ({k: "%.1e" % s["Cv"] for k, s in samp.items()}, {k: "%.4f" % s["maxpsi"] for k, s in samp.items()}))
        print("      rate %.3f formula %.3f | maxit %.1e | FD/formula K2 ratio (u, median, min, max, n): %s" % (rate, 4 - 2 * P / (km * vmid), o["maxit"], [tuple(round(x, 4) for x in t) for t in o["fd_vs_formula"][::5]]))
        print("      layers (u, peakK, kv_peak, M_end/M0):", [(l["u"], "%.3g" % l["peakK"], round(l["kv_peak"], 1), "%.3g" % l["M_end"]) for l in lay], "t=%.0fs" % (time.time() - t0), flush=True)
    res["runs"].append(dict(eta_in=eta, A=A, res=per))
    json.dump(res, open("v2_dust_%g.json" % ms, "w"), indent=1)
