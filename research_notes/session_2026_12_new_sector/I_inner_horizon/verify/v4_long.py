#!/usr/bin/env python3
"""V4: long dust run (3 Msun, eta_in = 1e-2, A = 2e-2 and A = 2e-3) to kappa_minus (v - v_i) = 90 with own code:
(a) per-ray peak of K towards the leading edge u -> 0 (is sup K unbounded?), (b) fate of K behind the peak, (c) observer integrals along outgoing rays."""
import numpy as np, json, sys, time
from v2_lib import *
P = 12
M0 = 3 * MSUN
rm, rp = horizons(M0); km, kp = kappas(M0); v_i = 1 / kp
r0, U, u_w = rm + 0.9, 1.3, 0.2
KVEND = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
lines_u = [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.2]
KV = [40, 45, 50, 55, 60, 70, 80, 90]
res = {"kv_end": KVEND, "runs": []}
for eta, A in ((1e-2, 2e-2), (1e-2, 2e-3)):
    L0 = (P - 1) * eta * M0 / v_i
    Ev = lambda v: L0 * smooth(v, v_i, v_i + 1.0)[0] * (np.asarray(v, float) / v_i) ** (-P)
    Eu = lambda u: A * smooth(u, 0.0, u_w)[0]
    per = []
    for Nu, dv in ((1500, 0.02), (3000, 0.01)):
        t0 = time.time()
        Nv = int(round(KVEND / km / dv))
        un = ugrid(U, Nu, u_min=1e-16, extra=lines_u)
        o = run(M0, r0, un, v_i, Nv, dv, Eu, Ev, lines_u=lines_u, want_rows=True, nsamp=8)
        kv = km * (o["vn"] - v_i)
        # cumulative outgoing mass on the initial row: e(u) = M(u, v_i) - M0
        lay = []
        for uu, i in zip(lines_u, o["lines_i"]):
            L = o["lines"][i]
            K = L["K"]
            jm = int(np.nanargmax(K))
            e2 = 2 * np.exp(L["al"] - L["nu"])
            lam = cumtrap(e2, dv)
            I1 = cumtrap(L["K2"] * e2, dv)
            I2 = cumtrap(I1 * e2, dv)
            Tvv = o["Ev_n"] / L["r"] ** 2
            flu = cumtrap(Tvv / e2, dv)
            eps = 1 - L["psi"]
            I1a = cumtrap(2 * eps ** 2 * Tvv / e2, dv)
            I2a = cumtrap(I1a * e2, dv)
            at = {}
            for k in KV:
                if k <= KVEND:
                    j = int(np.argmin(np.abs(kv - k)))
                    at[k] = dict(lnK=float(np.log(K[j])), M=float(L["M"][j] / M0), psi=float(L["psi"][j]), lnN=float(L["nu"][j]), lam=float(lam[j]), I1r=float(I1[j]), I2r=float(I2[j]),
                                 flu=float(flu[j]), I1a=float(I1a[j]), I2a=float(I2a[j]), r=float(L["r"][j]))
            lay.append(dict(u=uu, Eu=float(Eu(np.array([uu]))[0]), e_u=float(o["lines"][i]["M"][0] - M0), peakK=float(K[jm]), kv_peak=float(kv[jm]), peak_at_end=bool(jm >= len(K) - 3),
                            maxabsI1r=float(np.max(np.abs(I1))), at=at))
        j1 = int(np.argmin(np.abs(kv - 50)))
        per.append(dict(Nu=Nu, dv=dv, layers=lay, maxit=o["maxit"], Cv_max=float(np.nanmax(o["maxCv"])), rowmaxK_at={k: float(o["rowmaxK"][int(np.argmin(np.abs(kv - k)))]) for k in KV if k <= KVEND},
                        rowargK_at={k: float(o["rowargK"][int(np.argmin(np.abs(kv - k)))]) for k in KV if k <= KVEND}, maxpsi=float(np.nanmax(o["rowmaxpsi"]))))
        print("eta %g A %g Nu %d dv %g  t %.0fs maxit %.1e Cv_max %.1e maxpsi %.5f" % (eta, A, Nu, dv, time.time() - t0, o["maxit"], per[-1]["Cv_max"], per[-1]["maxpsi"]), flush=True)
        print("   row max K:", {k: "%.3g@%.2g" % (per[-1]["rowmaxK_at"][k], per[-1]["rowargK_at"][k]) for k in per[-1]["rowmaxK_at"]})
        for l in lay:
            print("   u=%-7g Eu %.2e e(u) %.2e peak K %.3g at kv %.1f%s | lnK:" % (l["u"], l["Eu"], l["e_u"], l["peakK"], l["kv_peak"], " (END)" if l["peak_at_end"] else ""),
                  {k: round(a["lnK"], 2) for k, a in l["at"].items()}, "| M/M0:", {k: "%.3g" % a["M"] for k, a in l["at"].items()}, "| psi:", {k: "%.4f" % a["psi"] for k, a in l["at"].items()})
        for l in lay[-3:]:
            print("     obs u=%g: affine len %s | I1r %s | I2r %s | fluence %s | I1a %s | I2a %s" % (l["u"], *[{k: "%.4g" % a[q] for k, a in l["at"].items()} for q in ("lam", "I1r", "I2r", "flu", "I1a", "I2a")]), "max|I1r| %.3g" % l["maxabsI1r"], flush=True)
    res["runs"].append(dict(eta=eta, A=A, res=per))
    json.dump(res, open("v4_long.json", "w"), indent=1)
