#!/usr/bin/env python3
"""B4 numerical test in the repo's model: direct nonlinear evolution (tiny amplitude = linear regime) of the closed bounce
on the Hayward tower for a barotropic fluid p = w rho, using an unmodified COPY of the task K library (k_lib_copy.py).
Runs: w = 1/3, 1, 10;  x_b = 1e4, 1e8;  density-type profile P1, A = 1e-6 (and 1e-8 as a linearity check).
Measured: |q-1|max at start (x = 1, contracting), at the bounce, at the end (x = 1, expanding);
          local rate d ln|q-1| / d ln a at chosen x on both sides, against lambda = 3w - (3/2)(1+w)/(1+x).
Pass/fail rule was declared in declared.json BEFORE this run:
   'w > 1 fixes task K' PASSES only if amplification bounce -> x = 1 (expanding) is <= 1 (within 10 %) for w = 10.
No fitting.
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import k_lib_copy as kl

warnings.filterwarnings("ignore")
OUT = Path(__file__).with_suffix(".json")
res = {"runs": []}

def lam(x, w):
    return 3 * w - 1.5 * (1 + w) / (1 + x)

def one(w, xb, A, Nc, rtol=1e-12):
    bg = kl.background(xb, w)
    Nmax = bg["C"] ** (w / (1 + w))                 # lapse at x = 1
    G = kl.Grid(Nc)
    pidx = [Nc // 2, Nc // 4]
    t0 = time.time()
    r = kl.evolve(xb, "P1", A, Nc=Nc, rtol=rtol, w=w, probes=pidx, max_step=0.002 / max(1.0, Nmax) ** 0.0 if w < 0.5 else 0.01, t_wall=900)
    s = kl.summarize(r)
    row = {"w": w, "x_b": xb, "A": A, "Nc": Nc, "status": s["status"], "efolds_each_side": bg["efolds"], "lapse_at_x=1": Nmax,
           "qdev_initial": s["qdev_initial"], "qdev_at_bounce": s["qdev_at_bounce"], "qdev_end": s.get("qdev_end"),
           "qdev_max_post": s["qdev_max_post"], "Kmax_window": s["Kmax_window"], "cM_max": s["cM_max"], "cP_max": s["cP_max"], "cH_max": s["cH_max"],
           "wall_s": round(time.time() - t0, 1)}
    if s["status"] == "done" and s["qdev_at_bounce"]:
        row["G_pre = qdev_bounce/qdev_initial"] = s["qdev_at_bounce"] / s["qdev_initial"]
        row["G_post = qdev_end/qdev_bounce"] = s["qdev_end"] / s["qdev_at_bounce"]
        row["G_total = qdev_end/qdev_initial"] = s["qdev_end"] / s["qdev_initial"]
        pred = np.sqrt((1 + xb) / (2 * xb)) * xb ** (w / (1 + w))
        row["G_post local law"] = float(pred)
        row["G_post / local law"] = float(row["G_post = qdev_end/qdev_bounce"] / pred)
    # local rates from probes
    S = r["series"]; t = np.array(S["t"]); pr = np.array(S["probe"]); npb = len(pidx)
    lnq, lnx, b = pr[:, :npb], pr[:, npb:2 * npb], pr[:, 2 * npb:]
    tb = r["t_bounce"]
    rates = []
    if tb is not None:
        for side, mask in (("contracting", t < tb), ("expanding", t > tb)):
            for ip, lab in enumerate(("equator", "pi/4")):
                qm1 = np.expm1(lnq[mask, ip]); xx = np.exp(lnx[mask, ip]); bb = b[mask, ip]
                for xt in (3.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6):
                    if xt > 0.03 * xb or len(xx) < 10:
                        continue
                    j = int(np.argmin(np.abs(np.log(xx) - np.log(xt))))
                    if j < 3 or j > len(xx) - 4:
                        continue
                    sl = slice(j - 3, j + 4)
                    if np.any(qm1[sl] * qm1[j] <= 0) or np.ptp(bb[sl]) == 0:
                        continue
                    rate = np.polyfit(bb[sl], np.log(np.abs(qm1[sl])), 1)[0]       # finite-difference slope over 7 stored points
                    rates.append({"side": side, "point": lab, "x": float(xx[j]), "rate_numerical": float(rate), "rate_law": float(lam(xx[j], w)),
                                  "rel_diff": float(rate / lam(xx[j], w) - 1) if lam(xx[j], w) != 0 else None})
    row["local_rates"] = rates
    return row

cases = [(1 / 3, 1e4), (1 / 3, 1e8), (1.0, 1e4), (1.0, 1e8), (10.0, 1e4), (10.0, 1e8)]
for w, xb in cases:
    for A, Nc in ((1e-6, 64), (1e-6, 128), (1e-8, 64)):
        try:
            row = one(w, xb, A, Nc)
        except Exception as ex:                      # noqa
            row = {"w": w, "x_b": xb, "A": A, "Nc": Nc, "status": f"exception: {ex}"}
        res["runs"].append(row)
        print("w=%.4g x_b=%g A=%g Nc=%d %s  efolds %.3f  qdev: init %.4g bounce %s end %s  G_pre %s G_post %s (law %s, ratio %s)  cM %.1e  wall %ss" % (
            w, xb, A, Nc, row["status"], row.get("efolds_each_side", float("nan")), row.get("qdev_initial", float("nan")), row.get("qdev_at_bounce"), row.get("qdev_end"),
            row.get("G_pre = qdev_bounce/qdev_initial"), row.get("G_post = qdev_end/qdev_bounce"), row.get("G_post local law"), row.get("G_post / local law"),
            row.get("cM_max", float("nan")), row.get("wall_s")), flush=True)
        for rr in row.get("local_rates", []):
            if rr["point"] == "equator":
                print("     %-11s x=%-9.4g rate num %.4f law %.4f" % (rr["side"], rr["x"], rr["rate_numerical"], rr["rate_law"]), flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float))
OUT.write_text(json.dumps(res, indent=1, default=float))
