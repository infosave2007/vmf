#!/usr/bin/env python3
"""HESS J1731 radius at 0.77 Msun, M_max, Lambda_1.4, with my independent solver."""
import json, math, sys, time
import numpy as np
import my_two_fluid as tf
vis = tf.VisibleEOS()
out = {}
t0 = time.time()
def short(s): return {k: float(v) for k, v in s.items()}
# (a) R_vis(0.77)
for GD, f in ((3000.0, 0.0), (3000.0, 0.05), (3000.0, 0.10), (3000.0, 0.25), (0.0, 0.20), (0.0, 0.15)):
    dark = tf.DarkEOS(GD)
    try:
        s = tf.star_at(vis, dark, 0.77, f, pcv_lo=6.0, pcv_hi=300.0)
        out["R077_GD%g_f%g" % (GD, f)] = short(s)
        print("M=0.77 GD=%g f=%.2f: Rv=%.3f Rd=%.3f  HESS 1sigma window 9.62-11.26 km: %s  t=%.0f" % (GD, f, s["Rv"], s["Rd"], 9.62 <= s["Rv"] <= 11.26, time.time() - t0), flush=True)
    except Exception as e:
        print("M=0.77 GD=%g f=%.2f ERR %r" % (GD, f, e), flush=True)
# (b) M_max
for GD, f in ((3000.0, 0.0), (3000.0, 0.05), (3000.0, 0.25), (0.0, 0.10), (0.0, 0.20)):
    dark = tf.DarkEOS(GD)
    pts = tf.mmax_branch(vis, dark, f, pcv_grid=np.geomspace(60.0, 680.0, 22))
    m = max(pts, key=lambda x: x[0])
    out["Mmax_GD%g_f%g" % (GD, f)] = dict(Mmax=float(m[0]), Rv=float(m[1]), Rd=float(m[2]), pcv=float(m[3]), at_grid_edge=bool(m[3] >= 679.0))
    print("Mmax GD=%g f=%.2f: %.4f Msun Rv=%.2f Rd=%.2f pcv=%.0f t=%.0f" % (GD, f, m[0], m[1], m[2], m[3], time.time() - t0), flush=True)
# (c) Lambda_1.4
dark = tf.DarkEOS(3000.0)
for f in (0.0, 0.02, 0.05, 0.08):
    s = tf.star_at(vis, dark, 1.40, f)
    out["Lam14_GD3000_f%g" % f] = short(s)
    print("M=1.40 GD=3000 f=%.2f: Lambda=%.1f Rv=%.3f Rd=%.3f t=%.0f" % (f, s["Lambda"], s["Rv"], s["Rd"], time.time() - t0), flush=True)
json.dump(out, open("check_branches_results.json", "w"), indent=1)
