"""Own joint points against c6_map.json; corners of the claimed rectangle; five cycles for the two extreme fits."""
from joint import *
from multiprocessing import Pool
A = "pd_dovekie_d1"
J = [(A, m, a, 1) for m, a in ((1e-15, 1e-20), (1e-13, 1e-20), (1e-13, 1e-24), (1e-14, 1e-18), (1e-15, 1e-6), (1e-13, 1e-14), (1e-15, 6e-23), (1e-15, 8e-20), (4e-13, 6e-23), (4e-13, 8e-20), (4.3e-13, 1e-20))]
J += [(f, m, a, 1) for f in ("pd_d1", "pd_pantheonplus_d03") for m, a in ((1e-15, 6e-23), (4e-13, 8e-20), (4e-13, 6e-23), (1e-15, 8e-20))]
def job(a):
    f, m, al, ch = a
    try:
        U, I, r = joint(f, m, al, qtab()); c = chain(U, I); r["cycles"] = sum(x != "trap" for x in c); r["max_phase_change"] = max(abs(c[i+1][0]-c[i][0]) for i in range(4)) if "trap" not in c else None; r["first_cycle_error"] = abs(c[0][0]-r["phase"]) if c[0] != "trap" else None; return a, r
    except Exception as e: return a, {"fail": repr(e)[:200]}
if __name__ == "__main__":
    B = json.load(open("../C1_background_quanta/c6_map.json")); out = {}
    with Pool(2) as p:
        for a, r in p.imap(job, J):
            k = "%s:%.3g:%.3g" % a[:3]; out[k] = r; print(k, " ".join("%s=%.6g" % (x, v) for x, v in r.items() if isinstance(v, float)), r.get("cycles"), r.get("fail", ""), flush=True)
            b = B.get("%.0e:%.0e" % a[1:3])
            if b and a[0] == A and abs(float("%.0e" % a[1])/a[1]-1) < 1e-9: r["builder"] = {x: b[x] for x in ("P", "C", "delta", "R0_over_hbar", "N0", "r_shift", "fNL", "S_over_zeta", "k_l2_next_over_T", "N1")}; print("   builder", r["builder"], flush=True)
            json.dump(out, open("v2_joint.json", "w"), indent=0, default=float)
