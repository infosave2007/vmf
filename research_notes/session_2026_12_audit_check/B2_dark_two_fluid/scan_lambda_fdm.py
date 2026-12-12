#!/usr/bin/env python3
"""Lambda(1.36 Msun) versus f_DM with my independent solver. Writes scan_lambda_fdm_results.json."""
import json, math, sys, time
import numpy as np
from scipy.optimize import brentq
import my_two_fluid as tf

GD = float(sys.argv[1]) if len(sys.argv) > 1 else 3000.0
MCHI = float(sys.argv[2]) if len(sys.argv) > 2 else 938.5
FS = [0.0, 0.0025, 0.005, 0.01, 0.0125, 0.015, 0.0175, 0.02, 0.0225, 0.025, 0.03, 0.04, 0.05, 0.055, 0.06, 0.065, 0.07, 0.08, 0.10]
if len(sys.argv) > 3:
    FS = [float(x) for x in sys.argv[3].split(",")]
tag = "GD%g_m%g" % (GD, MCHI)
vis = tf.VisibleEOS(); dark = tf.DarkEOS(GD, MCHI)
rows = []
t0 = time.time()
for f in FS:
    try:
        s = tf.star_at(vis, dark, 1.36, f)
    except Exception as e:  # noqa
        rows.append(dict(f_target=f, error=repr(e))); print(f, "ERR", e, flush=True); continue
    s = {k: float(v) for k, v in s.items()}
    s["f_target"] = f
    s["regime"] = "halo (R_dark>R_vis)" if s["Rd"] > s["Rv"] else "core (R_dark<R_vis)"
    rows.append(s)
    print("f=%.4f M=%.4f Rv=%.3f Rd=%.3f Lam=%.2f Lam(further out)=%.2f Lam(inner-surface match)=%.2f  [%s] t=%.0fs" % (
        f, s["M"], s["Rv"], s["Rd"], s["Lambda"], s.get("Lambda_matched_further_out", float("nan")),
        s.get("Lambda_if_matched_at_inner_surface", float("nan")), s["regime"], time.time() - t0), flush=True)
res = dict(G_D_GeV_inv2=GD, m_chi_MeV=MCHI, M_target=1.36, rows=rows)
ok = [r for r in rows if "Lambda" in r]
if len(ok) > 4:
    fa = np.array([r["f_target"] for r in ok]); la = np.array([r["Lambda"] for r in ok])
    i = int(np.argmin(la)); res["grid_min"] = dict(f=float(fa[i]), Lambda=float(la[i]))
    # true crossing of 720 by root finding (not linear interpolation)
    above = np.where((la > 720) & (fa > fa[i]))[0]
    if len(above):
        j = above[0]
        g = lambda f: tf.star_at(vis, dark, 1.36, f)["Lambda"] - 720.0
        fx = brentq(g, fa[j - 1], fa[j], xtol=2e-5)
        res["f_cross_720_rootfind"] = float(fx)
        res["f_cross_720_linear_between_5_and_7pct_like_repo"] = None
        d = {round(r["f_target"], 4): r["Lambda"] for r in ok}
        if 0.05 in d and 0.07 in d:
            res["f_cross_720_linear_between_5_and_7pct_like_repo"] = 0.05 + (720 - d[0.05]) / (d[0.07] - d[0.05]) * 0.02
        g2 = lambda f: tf.star_at(vis, dark, 1.36, f)["Lambda"] - 580.0
        try:
            res["f_cross_580_rootfind"] = float(brentq(g2, fa[i], fx, xtol=2e-5))
        except Exception as e:  # noqa
            res["f_cross_580_rootfind"] = None
        print("cross720", res["f_cross_720_rootfind"], "linear(5,7)", res["f_cross_720_linear_between_5_and_7pct_like_repo"], "cross580", res.get("f_cross_580_rootfind"))
json.dump(res, open("scan_lambda_fdm_results_%s.json" % tag, "w"), indent=1)
