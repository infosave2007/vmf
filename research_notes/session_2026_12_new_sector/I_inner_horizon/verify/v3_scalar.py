#!/usr/bin/env python3
"""V3: massless scalar in the GH 2D theory with own code (v2_lib), same data as builder's i5: ingoing Price tail phi(0, v) = a_in S(v) (v/v_i)^-5,
outgoing phi(u, v_i) = a_out smoothstep(u; 0, 0.2).  phi means sqrt(4 pi G) phi."""
import numpy as np, json, sys, time
from v2_lib import *
P = 12; q = (P - 2) / 2
KV = (10, 15, 20, 25, 30, 35, 40, 43)
lines_u = [0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.20, 1.30]
res = {"runs": []}
tag = sys.argv[1] if len(sys.argv) > 1 else "all"
cases = {"3a": (3.0, 0.1, 0.02), "3b": (3.0, 0.03, 0.005), "3c": (3.0, 0.1, 0.0), "10a": (10.0, 0.1, 0.02), "10b": (10.0, 0.03, 0.005)}
todo = list(cases) if tag == "all" else tag.split(",")
for name in todo:
    ms, a_in, a_out = cases[name]
    M0 = ms * MSUN
    rm, rp = horizons(M0); km, kp = kappas(M0); v_i = 1 / kp
    r0, U, u_w = rm + 0.9, 1.3, 0.2
    def z_col(v):
        v = np.asarray(v, float)
        S, dS = smooth(v, v_i, v_i + 1.0)
        pw = (v / v_i) ** (-q)
        return a_in * (dS * pw - S * q * pw / v)
    w_row = lambda u: a_out * smooth(u, 0.0, u_w)[1]
    zero = lambda x: np.zeros_like(np.asarray(x, float))
    per = []
    dv0 = 0.04 if ms == 3.0 else 0.02
    for k in range(3):
        Nu, dv = 800 * 2 ** k, dv0 / 2 ** k
        t0 = time.time()
        Nv = int(round(44.0 / km / dv))
        o = run(M0, r0, ugrid(U, Nu, u_min=1e-26, extra=lines_u), v_i, Nv, dv, zero, zero, w_row=w_row, z_col=z_col, lines_u=lines_u)
        kv = km * (o["vn"] - v_i); kvc = 0.5 * (kv[1:] + kv[:-1])
        samp = {}
        for kk in KV:
            j = int(np.argmin(np.abs(kv - kk))); jc = int(np.argmin(np.abs(kvc - kk)))
            samp[kk] = dict(maxK=float(o["rowmaxK"][j]), u_at=float(o["rowargK"][j]), maxK_fd=float(o["rowmaxKfd"][jc]), maxpsi=float(o["rowmaxpsi"][j]), Cv=float(o["maxCv"][jc]))
        lay = []
        for uu, i in zip(lines_u, o["lines_i"]):
            L = o["lines"][i]
            jm = int(np.nanargmax(L["K"]))
            g2 = 2 * np.exp(L["nu"] - L["al"]) * np.abs(L["w"] * L["z"])
            lay.append(dict(u=uu, peakK=float(L["K"][jm]), kv_peak=float(kv[jm]), M_end=float(L["M"][-1] / M0), psi_max=float(np.nanmax(L["psi"])),
                            lnK_at={kk: float(np.log(L["K"][int(np.argmin(np.abs(kv - kk)))])) for kk in KV},
                            gradphi2_at={kk: float(g2[int(np.argmin(np.abs(kv - kk)))]) for kk in KV}))
        j1, j2 = int(np.argmin(np.abs(kv - 22))), int(np.argmin(np.abs(kv - 34)))
        rate = float((np.log(o["rowmaxK"][j2]) - np.log(o["rowmaxK"][j1])) / (kv[j2] - kv[j1]))
        per.append(dict(Nu=Nu, dv=dv, samples=samp, layers=lay, rate_22_34=rate, maxit=o["maxit"], fd_vs_formula=o["fd_vs_formula"],
                        maxpsi=float(np.nanmax(o["rowmaxpsi"])), Cv_median=float(np.nanmedian(o["maxCv"]))))
        print(name, ms, a_in, a_out, "Nu", Nu, "maxK:", {kk: "%.3g@%.2f" % (s["maxK"], s["u_at"]) for kk, s in samp.items()}, flush=True)
        print("    Cv:", {kk: "%.1e" % s["Cv"] for kk, s in samp.items()}, "maxpsi %.5f" % per[-1]["maxpsi"], "rate %.3f" % rate, "maxit %.1e" % o["maxit"], "t %.0fs" % (time.time() - t0))
        print("    FD/formula (u, med, min, max, n):", [tuple(round(x, 4) for x in t) for t in o["fd_vs_formula"][-9::2]])
        print("    layers:", [(l["u"], "%.3g" % l["peakK"], round(l["kv_peak"], 1), "%.3g" % l["M_end"], "%.4f" % l["psi_max"]) for l in lay], flush=True)
    # convergence of ln K on lines
    conv = {}
    for li, uu in enumerate(lines_u):
        for kk in KV:
            v3 = [per[k]["layers"][li]["lnK_at"][kk] for k in range(3)]
            conv["u=%.2f kv=%d" % (uu, kk)] = dict(lnK=v3, d_cm=v3[0] - v3[1], d_mf=v3[1] - v3[2])
    worst = max(abs(c["d_mf"]) for kname, c in conv.items() if int(kname.split("kv=")[1]) <= 35)
    print("    max |lnK medium - fine| on lines, kv <= 35: %.4f ; kv <= 43: %.4f" % (worst, max(abs(c["d_mf"]) for c in conv.values())))
    res["runs"].append(dict(name=name, M_sun=ms, a_in=a_in, a_out=a_out, res=per, conv=conv))
    json.dump(res, open("v3_scalar_%s.json" % tag.replace(",", "_"), "w"), indent=1)
