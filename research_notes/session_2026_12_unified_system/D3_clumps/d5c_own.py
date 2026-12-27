"""Second implementation (verify_C4_joint_point/own.py) of the joint point with the phi quanta added: spread of chi_0 with a closed decay channel."""
import sys, os, json, math
sys.dont_write_bytecode = True; D3 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(D3, "..", "verify_C4_joint_point"))
from own import *
if __name__ == "__main__":
    u = json.load(open(os.path.join(D3, "..", "C1_background_quanta", "c2_quanta_shapes.json"))); s = u["shapes"]["S1 edge 2, quintic 4 (main)"]["q"]; q0 = lambda C: math.exp(np.interp(math.log(C), np.log(u["C"]), np.log(s))); out = []
    for m, al in ((1e-14, 7.266e-22), (1.3e-13, 2.0152e-22)):
        for add in (0., 1.22):
            J = Joint("pd_dovekie_d1", m, al, lambda C: q0(C)+add, .01545); J.noise_setup(); r = J.spread(law="closed"); out.append(dict(m=m, alpha=al, q_phi=add, P=J.P, C=J.C, r_shift=J.r, spread=r["vac"])); print(out[-1], flush=True); json.dump(out, open(os.path.join(D3, "d5c_own.json"), "w"), indent=0, default=float)
