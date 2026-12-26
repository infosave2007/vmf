"""Joint solution (P, C, delta with the quanta of that C) for every shape of F, for chi0=0.1, 0.3, 0.5, 1.0, and at m between the map points."""
from cfit import *
from c6_map import job, matter_efolds
from multiprocessing import Pool
W = "pd_pantheonplus_d03"                          # the fit that needs the largest charge (c5_threshold)
def run(a):
    tag, m, al, lab, fit, chi0 = a; k, r = job((m, al, lab, fit, chi0, True))
    if "P" in r:
        try: U, I, o, r2 = solve(FITS[fit], m, al, SHAPES[lab], R0=r["R0_over_hbar"]*HB(2.2e16), C=r["C"], chi0=chi0, P=r["P"], tune_only=True, n_outer=3); c = chain(U, I, 5); r["cycles"] = 0 if "trap" in c else len(c); r["phase_change"] = [abs(c[i+1][0]-c[i][0]) for i in range(4)]
        except Exception as e: r["cycles"] = type(e).__name__+" "+str(e)[:60]
    return a, r
J = [("shape", 1e-13, 1e-20, l, f, .5) for l in SHAPES for f in ("pd_dovekie_d1", W)]
J += [("chi0", m, al, MAIN, "pd_dovekie_d1", c) for c in (.1, .3, 1.) for m, al in ((1e-15, 1e-19), (1e-13, 1e-20), (1e-12, 1e-22))]
J += [("m", m, 1e-20, MAIN, "pd_dovekie_d1", .5) for m in (3e-16, 3e-15, 3e-14, 3e-13, 2e-12, 3e-12, 5e-12, 3e-11)]
if __name__ == "__main__":
    f = HERE/"c8_shapes_chi0.json"; out = {k: v for k, v in json.load(open(f)).items() if v.get("C", 0) > 1} if f.exists() else {}; J = [a for a in J if "|".join(map(str, a)) not in out]
    with Pool(2) as p:
        for a, r in p.imap(run, J):
            out["|".join(map(str, a))] = r
            print(a, r.get("fail") or r.get("skip") or "P %.3f C %.2f q %.4g d %.5f k/T %.3g R %.4f rs %.4f fNL %.2f S %.1e cyc %s" % tuple(r[x] for x in ("P", "C", "R0_over_hbar", "delta", "k_l2_next_over_T", "R_today", "r_shift", "fNL", "S_over_zeta", "cycles")), flush=True)
            json.dump(out, open(HERE/"c8_shapes_chi0.json", "w"), indent=0, default=float)
