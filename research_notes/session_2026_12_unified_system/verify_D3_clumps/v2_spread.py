"""Vacuum spread of chi_0 (decay channel closed) with and without the charge of phi quanta. Engine: verify_C4_joint_point/own.py; charge 1.18-1.22 from v1_phi_quanta.json."""
import sys, os, json, math
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "verify_C4_joint_point"))
from own import *
HERE = os.path.dirname(os.path.abspath(__file__)); u = json.load(open(os.path.join(HERE, "..", "C1_background_quanta", "c2_quanta_shapes.json"))); s = u["shapes"]["S1 edge 2, quintic 4 (main)"]["q"]; q0 = lambda C: math.exp(np.interp(math.log(C), np.log(u["C"]), np.log(s)))
part = sys.argv[1]; W = "pd_pantheonplus_d1"; JOBS = {"a": [("pd_pantheonplus_d1", 1e-14, 0.), ("pd_pantheonplus_d1", 1e-14, 1.19), ("pd_dovekie_d1", 1e-14, 1.19), ("pd_dovekie_d1", 3.6e-14, 1.19), ("pd_desy5_d1", 1e-14, 1.19), ("pd_union3_d1", 1e-14, 1.19), ("pd_d1", 1e-14, 1.19)], "b": [(W, 2e-15, 1.19), (W, 3.5e-15, 1.19), (W, 5e-15, 1.19), (W, 1e-14, .3), (W, 1e-14, .6), ("pd_d1", 1.3e-13, 1.19), ("pd_dovekie_d03", 1e-14, 1.19), ("pd_dovekie_d03", 1.3e-13, 1.19)]}[part]; out = []
for f, m, add in JOBS:
    J = Joint(f, m, 1e-21, lambda C: q0(C)+add, .01545); J.noise_setup(); r = J.spread(law="closed"); out.append(dict(fit=f, m=m, q_phi=add, P=J.P, C=J.C, r_shift=J.r, spread=r["vac"], no_quench=r["no_quench"])); print(out[-1], flush=True); json.dump(out, open(os.path.join(HERE, "v2_spread_%s.json" % part), "w"), indent=0, default=float)
