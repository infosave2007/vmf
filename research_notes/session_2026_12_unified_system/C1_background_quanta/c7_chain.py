"""Five consecutive cycles started 0.05 off the attractor; three or more points for the main fit, two points for all ten fits; freeze-point shift per fit."""
from cfit import *
from multiprocessing import Pool
PTS = [(1e-15, 1e-19), (1e-13, 1e-20), (1e-11, 1e-20), (1e-12, 1e-24), (1e-10, 1e-20)]
J = [("pd_dovekie_d1", *p) for p in PTS]+[(n, *p) for p in (PTS[0], PTS[2]) for n in FITS if n != "pd_dovekie_d1"]
def job(a):
    n, m, al = a
    try:
        U, I, o, r = solve(FITS[n], m, al, SHAPES[MAIN], q_of_C(MAIN), Spec(2.), full=False); c = chain(U, I, 5); L = late_check(U, I)
        ok = len(c) == 5 and "trap" not in c; ph = [abs(c[i+1][0]-c[i][0]) for i in range(len(c)-1)] if ok else None
        r.update(late=L, cycles=len(c), phase_change=ph, first_return_error=abs(c[0][0]-I["phase"]) if ok else None, phi_freeze_spread=float(np.ptp([x[1] for x in c[1:]])) if ok else None, z_ratio_M_R=[x[3]/c[0][3]-1 for x in c] if ok else None,
                 law_residual=float(max(max(abs(x[4]), abs(x[5])) for x in c)) if ok else None); return a, r
    except Exception as e: return a, {"fail": type(e).__name__+" "+str(e)[:100]}
if __name__ == "__main__":
    out = {}
    with Pool(2) as p:
        for a, r in p.imap(job, J):
            out["%s:%.0e:%.0e" % a] = r; print(a, r.get("fail") or (round(r["P"], 4), round(r["C"], 2), r["cycles"], r["phase_change"], r["r_shift"], r["late"], r["law_residual"]), flush=True); json.dump(out, open(HERE/"c7_chain.json", "w"), indent=0, default=float)
