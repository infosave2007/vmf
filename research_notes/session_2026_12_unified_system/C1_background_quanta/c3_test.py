"""Check of the joint solver: one point, table against direct spectrum, direct quanta, second background solver."""
from cfit import *
import time
if __name__ == "__main__":
    t = time.time(); spec = Spec(2.); print("table", time.time()-t, flush=True); st = FITS["pd_dovekie_d1"]; out = {}
    for m, al in ((1e-15, 1e-19), (1e-11, 1e-20)):
        t = time.time(); U, I, o, r = solve(st, m, al, SHAPES[MAIN], q_of_C(MAIN), spec); print(time.time()-t, r, flush=True)
        kp = I["H0"]*math.exp(I["N0"])*PIV/(I["h"]/2997.92458); p = [chi_power(U, I, o, kp*math.exp(j), r["delta"]) for j in (-1, 0, 1)]
        r["direct"] = {"A_s": r["N1"]**2*p[1], "n_s": 1+math.log(p[2]/p[0])/2}
        q = charge(numbers(U, Track(U, o), KS, [(r["delta"], r["C"])])[0])[0]; r["direct"]["q_chi"] = q; r["direct"]["q_table"] = r["R0_over_hbar"]-2*Q1T; print(r["direct"], late_check(U, I), flush=True); out[f"{m}:{al}"] = r
    json.dump(out, open(HERE/"c3_test.json", "w"), indent=1, default=float)
