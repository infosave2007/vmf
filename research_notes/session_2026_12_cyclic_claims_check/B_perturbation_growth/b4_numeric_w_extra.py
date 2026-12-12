#!/usr/bin/env python3
"""B4 numerical test, additional runs (written AFTER b4_numeric_w.py; reasons stated, rule unchanged).
Reasons:
 1. w = 10, x_b = 1e4 is not a valid background of the task K setup: the start point x = 1 needs a0^2 = x_b^(2/(3(1+w))) > 2,
    i.e. x_b > 2^(3(1+w)/2) = 9.3e4 for w = 10 (a closed universe with a smaller x_b turns around before it dilutes to x = 1).
    Nearest feasible values are added: x_b = 1e6, 1e10 (1e8 was run).
 2. w = 1 runs with A = 1e-6, 1e-8 were contaminated by constraint noise (cM ~ 1e-7): amplitudes 1e-3 and 1e-4 are added
    (still linear), and x_b = 1e12 to see more e-folds.
 3. w = 10: amplitudes 1e-8 and 1e-10 added so that the end state stays linear (growth factor ~ 1e6).
"""
import json, time, warnings
from pathlib import Path
import numpy as np
import k_lib_copy as kl

warnings.filterwarnings("ignore")
OUT = Path(__file__).with_suffix(".json")
res = {"feasibility": {}, "runs": []}
for w in (1 / 3, 1.0, 10.0, 50.0):
    res["feasibility"][f"w={w:.4g}"] = {"min x_b for a start at x = 1 (a0^2 > 2)": 2 ** (1.5 * (1 + w)), "min x_b for a bounce ((1+3w)/2)": (1 + 3 * w) / 2}

def lam(x, w):
    return 3 * w - 1.5 * (1 + w) / (1 + x)

def one(w, xb, A, Nc, rtol=1e-12):
    bg = kl.background(xb, w)
    pidx = [Nc // 2]
    t0 = time.time()
    r = kl.evolve(xb, "P1", A, Nc=Nc, rtol=rtol, w=w, probes=pidx, max_step=0.01, t_wall=600)
    s = kl.summarize(r)
    row = {"w": w, "x_b": xb, "A": A, "Nc": Nc, "status": s["status"], "efolds_each_side": bg["efolds"],
           "qdev_initial": s["qdev_initial"], "qdev_at_bounce": s["qdev_at_bounce"], "qdev_end": s.get("qdev_end"), "qdev_min_pre": s["qdev_min_pre"],
           "Kmax_window": s["Kmax_window"], "cM_max": s["cM_max"], "wall_s": round(time.time() - t0, 1)}
    if s["status"] == "done" and s["qdev_at_bounce"]:
        row["G_pre"] = s["qdev_at_bounce"] / s["qdev_initial"]
        row["G_post"] = s["qdev_end"] / s["qdev_at_bounce"]
        row["G_total"] = s["qdev_end"] / s["qdev_initial"]
        row["G_post_local_law"] = float(np.sqrt((1 + xb) / (2 * xb)) * xb ** (w / (1 + w)))
        row["exp(N)"] = float(np.exp(bg["efolds"]))
    S = r["series"]; t = np.array(S["t"]); pr = np.array(S["probe"])
    lnq, lnx, b = pr[:, 0], pr[:, 1], pr[:, 2]
    tb = r["t_bounce"]; rates = []
    if tb is not None:
        for side, mask in (("contracting", t < tb), ("expanding", t > tb)):
            qm1 = np.expm1(lnq[mask]); xx = np.exp(lnx[mask]); bb = b[mask]
            for xt in (3.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e8):
                if xt > 0.03 * xb or len(xx) < 10:
                    continue
                j = int(np.argmin(np.abs(np.log(xx) - np.log(xt))))
                if j < 3 or j > len(xx) - 4:
                    continue
                sl = slice(j - 3, j + 4)
                if np.any(qm1[sl] * qm1[j] <= 0) or np.ptp(bb[sl]) == 0:
                    continue
                rates.append({"side": side, "x": float(xx[j]), "a": float(np.exp(bb[j])), "rate_numerical": float(np.polyfit(bb[sl], np.log(np.abs(qm1[sl])), 1)[0]),
                              "rate_law": float(lam(xx[j], w))})
    row["local_rates_equator"] = rates
    return row

cases = [(1.0, 1e4, 1e-3), (1.0, 1e4, 1e-4), (1.0, 1e8, 1e-3), (1.0, 1e8, 1e-4), (1.0, 1e12, 1e-3), (1.0, 1e12, 1e-4),
         (10.0, 1e6, 1e-6), (10.0, 1e6, 1e-8), (10.0, 1e8, 1e-8), (10.0, 1e8, 1e-10), (10.0, 1e10, 1e-8), (10.0, 1e10, 1e-10),
         (1 / 3, 1e12, 1e-6)]
for w, xb, A in cases:
    for Nc in (64, 128):
        try:
            row = one(w, xb, A, Nc)
        except Exception as ex:                      # noqa
            row = {"w": w, "x_b": xb, "A": A, "Nc": Nc, "status": f"exception: {ex}"}
        res["runs"].append(row)
        print("w=%.4g x_b=%g A=%g Nc=%d %s N=%.3f qdev init %.4g bounce %s end %s | G_pre %s G_post %s G_total %s (law %s) cM %.1e" % (
            w, xb, A, Nc, row["status"], row.get("efolds_each_side", float("nan")), row.get("qdev_initial", float("nan")), row.get("qdev_at_bounce"), row.get("qdev_end"),
            row.get("G_pre"), row.get("G_post"), row.get("G_total"), row.get("G_post_local_law"), row.get("cM_max", float("nan"))), flush=True)
        if Nc == 128:
            for rr in row.get("local_rates_equator", []):
                print("     %-11s x=%-9.4g a=%-7.4g rate num %.4f law %.4f" % (rr["side"], rr["x"], rr["a"], rr["rate_numerical"], rr["rate_law"]), flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float))
