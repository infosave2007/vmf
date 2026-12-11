#!/usr/bin/env python3
"""I step 3: full double-null evolution of a minimally coupled massless scalar in the 2D GH theory, 3 and 10 Msun.
Data: ingoing Price-type tail on the first outgoing ray, phi(0, v) = a_in S(v) (v/v_i)^-(p-2)/2 (so T_vv ~ v^-p, p = 12, v_i = 1/kappa_plus);
outgoing pulse on the initial ingoing ray, phi(u, v_i) = a_out smoothstep(u; 0, 0.2).  phi means sqrt(4 pi G) phi.
Both initial rays are inside the black hole (r_minus < r < r_plus): r from r_minus + 0.9 ell down to r_minus + 0.25 ell.
Monitors: psi ell^2, K ell^4, R_mn R^mn ell^4, (grad phi)^2, eps^2 (grad phi)^2, M, constraints; convergence with 3 resolutions (ratio 2)."""
import json, sys, time
from pathlib import Path
import numpy as np
from i_lib import *

P_EXP = 12
u_w = 0.2
lines_u = [0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.20]
KV_END = 44.0
SAMP = (5, 10, 15, 20, 25, 30, 35, 40, 43)
res = {"setup": {"p": P_EXP, "u_w": u_w, "lines_u": lines_u, "kv_end": KV_END, "phi normalisation": "sqrt(4 pi G) phi"}, "runs": []}


def run(ms, a_in, a_out, Nu, dv):
    M0 = ms * MSUN
    rm, rp = horizons(M0)
    km, kp = kappas(M0)
    v_i = 1.0 / kp
    r0 = rm + 0.9
    U = 2 * (0.9 - 0.25)
    Nv = int(round(KV_END / km / dv))
    q = (P_EXP - 2) / 2

    def phi_v(v):
        v = np.asarray(v, float)
        S, dS = smoothstep(v, v_i, v_i + 1.0)
        pw = (v / v_i) ** (-q)
        return a_in * S * pw, a_in * (dS * pw - S * q * pw / v)

    def phi_u(u):
        S, dS = smoothstep(u, 0.0, u_w)
        return a_out * S, a_out * dS
    idata = initial_data(M0, r0, Nu, Nv, U / Nu, dv, phi_u=phi_u, phi_v=phi_v, v0=v_i)
    lines = [int(round(x / (U / Nu))) for x in lines_u]
    t0 = time.time()
    out = evolve(idata, lines)
    out.update(idata=idata, time_s=time.time() - t0, km=km, v_i=v_i, M0=M0, rm=rm)
    return out


for ms, dv0 in ((3.0, 0.02), (10.0, 0.01)):
    for (a_in, a_out, nres) in ((0.1, 0.02, 3), (0.03, 0.005, 2), (0.1, 0.0, 2)):
        per = []
        keep = []
        for k in range(nres):
            Nu, dv = 650 * 2 ** k, dv0 / 2 ** k
            out = run(ms, a_in, a_out, Nu, dv)
            idata = out["idata"]; vn = idata["vn"]; km = out["km"]
            kv = km * (vn - out["v_i"])
            rows = out["rows"]; kvr = 0.5 * (kv[1:] + kv[:-1])
            un = idata["un"]
            samp = {}
            for kk in SAMP:
                j = int(np.argmin(np.abs(kvr - kk)))
                samp[kk] = {"max K ell^4": float(rows[j, 0]), "u at max K": float(un[int(rows[j, 1])]), "max R_mn R^mn ell^4": float(rows[j, 2]),
                            "max |(grad phi)^2|": float(rows[j, 4]), "max eps^2 |(grad phi)^2|": float(rows[j, 5]), "max eps^4 e^-4s Tuu Tvv": float(rows[j, 6]),
                            "min eps": float(rows[j, 7]), "max psi ell^2": float(rows[j, 11]), "max Cuu": float(rows[j, 8]), "max Cvv": float(rows[j, 9]), "max r mismatch": float(rows[j, 10])}
            layer = []
            for l, uu in enumerate(lines_u):
                L = out["lines"][l]
                jm = int(np.argmax(L[:, 11]))
                ob = observer_integrals(L, vn)
                layer.append({"u": uu, "lam(v_i) - 1/2... cumulative outgoing focusing -(lam + 1/2) on the initial ray": float(-(idata["row0"][3][out["line_idx"][l]] + 0.5)),
                              "peak K ell^4": float(L[jm, 11]), "kv at peak K": float(kv[jm]), "peak |K2| ell^2": float(np.abs(L[:, 15]).max()),
                              "M/M0 at end": float(L[-1, 9] / out["M0"]), "psi ell^2 at end": float(L[-1, 10]), "max psi ell^2 on line": float(L[:, 10].max()),
                              "K ell^4 at end": float(L[-1, 11]), "r at end": float(L[-1, 0]),
                              "affine length to the last point": float(ob["lam"][-1]), "affine length gained over the last 10 e-folds": float(ob["lam"][-1] - np.interp(KV_END - 10, kv, ob["lam"])),
                              "radial tidal impulse Int K2 dlam": float(ob["I1_radial"][-1]), "max |Int K2 dlam|": float(np.abs(ob["I1_radial"]).max()),
                              "radial second integral": float(ob["I2_radial"][-1]),
                              "angular Int R_ll dlam": float(ob["I1_angular"][-1]), "angular second integral": float(ob["I2_angular"][-1]),
                              "max R_ll": float(ob["R_ll"].max()), "max T_ll": float(ob["T_ll"].max()), "fluence Int T_ll dlam": float(ob["fluence"][-1]),
                              "fluence gained over the last 10 e-folds": float(ob["fluence"][-1] - np.interp(KV_END - 10, kv, ob["fluence"]))})
            per.append({"Nu": Nu, "dv": dv, "rc": out["rc"], "time_s": round(out["time_s"], 1), "samples": samp, "layers": layer,
                        "global max K ell^4": float(rows[:, 0].max()), "global max psi ell^2": float(rows[:, 11].max()), "global min eps": float(rows[:, 7].min())})
            keep.append((out["lines"], kv))
            print(ms, a_in, a_out, Nu, "rc", out["rc"], "t", round(out["time_s"], 1), "| maxK:", {k: "%.3g" % v["max K ell^4"] for k, v in samp.items()},
                  "| max psi %.6f min eps %.2e" % (rows[:, 11].max(), rows[:, 7].min()), flush=True)
        # convergence: line quantities at common (u, v) points
        conv = {}
        if nres == 3:
            for l, uu in enumerate(lines_u):
                for kk in (10, 20, 30, 35, 40):
                    vals = []
                    for (LL, kvv) in keep:
                        j = int(np.argmin(np.abs(kvv - kk)))
                        vals.append([LL[l][j, 0], LL[l][j, 2], LL[l][j, 9], LL[l][j, 10], np.log(LL[l][j, 11])])
                    vals = np.array(vals)
                    d1, d2 = np.abs(vals[0] - vals[1]), np.abs(vals[1] - vals[2])
                    with np.errstate(divide="ignore", invalid="ignore"):
                        order = np.log2(d1 / d2)
                    conv["u=%.2f kv=%d" % (uu, kk)] = {"finest [r, phi, M, psi, ln K]": [float(x) for x in vals[2]], "|medium - fine|": [float(x) for x in d2],
                                                       "order [r, phi, M, psi, ln K]": [float(x) for x in order]}
            oo = np.array([c["order [r, phi, M, psi, ln K]"] for c in conv.values()])
            print("   convergence orders (median over points) [r, phi, M, psi, lnK]:", np.round(np.nanmedian(oo, axis=0), 2), " min:", np.round(np.nanmin(oo, axis=0), 2), flush=True)
        ly = per[-1]["layers"]
        print("   layers(finest):", [(l["u"], "pk %.2g@%.0f" % (l["peak K ell^4"], l["kv at peak K"]), "M %.3g" % l["M/M0 at end"], "I1r %.3g" % l["max |Int K2 dlam|"], "I2r %.2g" % l["radial second integral"],
                                     "I1a %.3g" % l["angular Int R_ll dlam"], "flu %.3g" % l["fluence Int T_ll dlam"], "lam %.4g" % l["affine length to the last point"]) for l in ly], flush=True)
        res["runs"].append({"M_sun": ms, "a_in": a_in, "a_out": a_out, "resolutions": per, "convergence": conv})
        Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
