"""Scatter of chi_0 as a function of the relic-neutrino mass of delta at the release, for a grid of m; plus shift, f_NL, S, P of the joint solution. argv: tag q_phi fits(comma) m(comma)"""
from dj import *
from multiprocessing import Pool
MU = (0., .003, .01, .03, .1, .3, 1., 10., 300.)
def al_mid(m): return min(30*4.77e-23/(m*UNIT), 1e-18)
def one(a):
    m, f, q = a[:3]; al = a[3] if len(a) > 3 else al_mid(m); o = dict(m=m, m_GeV=m*UNIT, alpha=al, fit=f, q_phi=q)
    try:
        J = joint(m, al, f, q); N = Noise(J); o.update(P=J.P, C=J.C, delta=J.dl, r_shift=J.r, fNL=J.fNL, S=J.S, phase=J.ph, charge=J.R0/J.hb, efolds_to_release=J.nr-J.N0, k2_over_T=N.k2/N.T, T_rel_H0=N.T, W=N.W, law=[J.ex["law"], J.lawc], dNeff_quanta=6.1429*J.R0/J.ex["R"], N1=J.N1, scatter=[N.spread(x, nk=(16, 22, 20)) for x in MU])
    except Exception as e: o["fail"] = type(e).__name__+" "+str(e)[:200]
    return o
if __name__ == "__main__":
    tag, q = sys.argv[1], float(sys.argv[2]); F = ALL if sys.argv[3] == "all" else D1 if sys.argv[3] == "d1" else sys.argv[3].split(","); fn = "b1_%s.json" % tag; out = []
    J = [(float(x.split(":")[0]), f, q, *map(float, x.split(":")[1:])) for x in sys.argv[4].split(",") for f in F]
    with Pool(int(os.environ.get("NP", "2"))) as p:
        for r in p.imap(one, J): out.append(r); save(fn, dict(mu=MU, rows=out)); print("%.3g %.2g %s" % (r["m"], r["alpha"], r["fit"]), r.get("fail") or "P %.3f C %.0f r %.4f fNL %.4f" % (r["P"], r["C"], r["r_shift"], r["fNL"]), r.get("scatter") and [round(float(x), 4) for x in r["scatter"]], flush=True)
