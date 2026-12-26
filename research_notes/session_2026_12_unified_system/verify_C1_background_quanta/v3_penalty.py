"""Direct CLASS runs at the shifts of the map (no quadratic form); own likelihood sum; sky fraction 0.86 and 1; own r_max by bisection for the tightest fit. Uses the patched CLASS copy and cl() of ../verify_H2_one_action_cycle/v5_class.py."""
import json, math, os, sys
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "verify_H2_one_action_cycle"))
import numpy as np, v5_class as v
v.K = os.environ["UNI_SCRATCH"]+"/work_verify_c_background/"
OBS = [225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658]
def chi2(cl, fs):
    s = 0.
    for l, o in zip(range(2, 11), OBS): D = cl[l]*l*(l+1)/2/math.pi; s += fs*(2*l+1)*(o/D+math.log(D/o)-1)
    return s
f5 = json.load(open(os.path.join(H, "../H2_one_action_cycle/f5_low_multipoles.json")))["cases"]
def pieces(n, r, fs):
    q = np.array(f5[n+":P=40.00"]["pieces_aa_ab_bb"]); L = np.arange(2, 11); w = 2*math.pi/L/(L+1); a = np.r_[0, 0, q[:, 0]*w]; b = np.r_[0, 0, (q @ [1, 2*r, r*r])*w]; return chi2(b, fs)-chi2(a, fs)
out = {}
for n, r in v.fit.items():
    z = v.cl(r, 0.); row = {}
    for s in (.0426, .1255, .2948, .30, .3870, .3898, .3916):
        c = v.cl(r, v.U*s) if n in ("pd_d1", "pd_union3_d1", "pd_desy5_d1") or s in (.2948, .3898) else None
        row[str(s)] = {"class_fsky0.86": chi2(c, .86)-chi2(z, .86), "class_fsky1": chi2(c, 1.)-chi2(z, 1.)} if c is not None else {}
        row[str(s)].update({"tracked_fsky0.86": pieces(n, s, .86), "tracked_fsky1": pieces(n, s, 1.)})
    for fs in (.86, 1.):
        g = np.linspace(0, 1, 4001); p = np.array([pieces(n, x, fs) for x in g]); row["r_max_tracked_fsky%g" % fs] = float(g[p < 2][-1])
    out[n] = row; print(n, json.dumps({k: ({a: round(b, 3) for a, b in w.items()} if isinstance(w, dict) else w) for k, w in row.items()}), flush=True); json.dump(out, open(os.path.join(H, "v3_penalty.json"), "w"), indent=0)
