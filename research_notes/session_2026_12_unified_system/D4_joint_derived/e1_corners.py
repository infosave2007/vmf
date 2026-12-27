"""Ten fits at corners, centre and edges of the rectangle of items (1)-(9): cycles, shift, f_NL, S, quanta, scatter with the relic-neutrino mass. argv: tag fits m:alpha,..."""
from b1_scatter import *
import pts
MUC = (0., .1, .3, 1.)
def two(a):
    m, al, f = a; o = dict(m=m, m_GeV=m*UNIT, alpha=al, fit=f)
    try:
        J = joint(m, al, f); c = pts.chain(J); N = Noise(J); o.update(P=J.P, C=J.C, delta=J.dl, r_shift=J.r, fNL=J.fNL, S=J.S, charge=J.R0/J.hb, efolds_to_release=J.nr-J.N0, k2_over_T=N.k2/N.T, dNeff_quanta=6.1429*J.R0/J.ex["R"], T_dec_GeV=Tdec(m, al), cycles=sum(q != "trap" for q in c), phase_scatter=max(abs(c[i][0]-c[i-1][0]) for i in range(1, 5)) if "trap" not in c else None, law=[J.ex["law"], J.lawc], mu=MUC, scatter=[N.spread(x, nk=(16, 22, 20)) for x in MUC])
    except Exception as e: o["fail"] = type(e).__name__+" "+str(e)[:200]
    return o
if __name__ == "__main__":
    F = ALL if sys.argv[2] == "all" else sys.argv[2].split(","); J = [(*map(float, x.split(":")), f) for x in sys.argv[3].split(",") for f in F]; out = []
    with Pool(2) as p:
        for r in p.imap(two, J): out.append(r); save("e1_%s.json" % sys.argv[1], out); print("%.3g %.2g %s" % (r["m"], r["alpha"], r["fit"]), r.get("fail") or "P %.3f r %.4f fNL %.3f cyc %d dph %.1e" % (r["P"], r["r_shift"], r["fNL"], r["cycles"], r["phase_scatter"] or -1), r.get("scatter") and [round(float(x), 4) for x in r["scatter"]], flush=True)
