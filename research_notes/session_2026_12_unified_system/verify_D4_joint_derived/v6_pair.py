"""Claim J8: one fixed pair (M_N, U^2) over the rectangle; own lower edge of U^2 (chain, scatter), laboratory edge, loop, blocking, and the shift of chi for an asymmetry equal to 0.3 of the baryon density per state."""
from v4_run import *
from v3_source import shift
T = {(a[0], a[1]): R for a, R in pickle.load(open(os.path.join(CACHE, "resp.pkl"), "rb")) if a[2] == "pd_pantheonplus_d1"}; o = []
for f, M, U2 in (("mu", .7, 1.8e-7), ("tau", .6, 1e-6), ("e", .8, 1e-7)):
    for m, al in ((3.4/UNIT, 1.55e-23), (3.4/UNIT, 3.9e-20), (3e-13, 6.5e-22), (5400/UNIT if f == "e" else 6500/UNIT, 1.55e-23), (5400/UNIT if f == "e" else 6500/UNIT, 3.9e-20)):
        g = need(al*m*UNIT/GM, m*UNIT/2/M); S = sum(w*x*1e-9 for w, x in zip(W[f], MI)); u = 2*y_of(m, al, M)**2/M**2*112*HC3*S/(.675*H100)**2; r = dict(flavour=f, M_N=M, U2=U2, m_GeV=m*UNIT, alpha=al, U2_chain=g and g*GM/vw.width(M, f), U2_scatter=mn(m)**2/u, U2_lab=lab(f, M), loop=loop(m, al, M), block=blocking(m, al, M)); r["passes"] = bool(g and max(r["U2_chain"], r["U2_scatter"]) < U2 < r["U2_lab"] and abs(r["loop"]) < .1 and r["block"] < .1); o.append(r); print({k: v if isinstance(v, (str, bool)) else float("%.3g" % v) for k, v in r.items()})
json.dump(o, open(os.path.join(HERE, "v6_pair.json"), "w"), indent=0, default=float)
