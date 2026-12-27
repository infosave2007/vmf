"""Fine lower edge in m, allowed M_N and U^2 at chosen points, and the overlay of item (10) for one table."""
from h1_region import *
nd = Need("all"); out = dict(low_edge_GeV={}, points=[])
for n, fl in dict(all=FL, e=("e",), mu=("mu",), tau=("tau",)).items():
    a, b = 5e-15, 1.6e-14
    f = lambda m: alpha_range(m, nd, OPT, fl) is not None
    for _ in range(12): c = sqrt(a*b); a, b = (a, c) if f(c) else (c, b)
    out["low_edge_GeV"][n] = b*UNIT
print(out["low_edge_GeV"])
R = lambda x: [float("%.3g" % z) for z in x]
for m, al in ((1e-14, 2.5e-23), (1e-14, 5e-22), (1e-14, 4e-21), (1e-14, 1.7e-20), (1.3e-13, 1e-22), (1.3e-13, 1e-20), (3e-13, 6.5e-22), (1e-12, 2e-20), (1e-12, 2e-19), (1e-11, 2.5e-23), (1e-11, 1.7e-20)):
    p = point(m, al, nd); r = dict(m_GeV=m*UNIT, alpha=al); mG = m*UNIT; M0 = np.array([.8 if mG < 3 else 1.5])
    for f in FL:
        q = p[f]; lo, hi = band(m, al, f, M0, nd, OPT); r[f] = dict(factor=q["factor"], M_N=q["M"] if q["factor"] > 1 else None, U2_at="%g GeV" % M0[0], U2=[lo[0], hi[0]], common_decades=q.get("common_decades"), U2_needed_by_scatter=float((nd(m)/mu_of(m, al, M0[0], 1., f, 0., MNU[f]))**2))
    for k in ("half", "late", "clean"): r["item10_"+k] = ok2(m, al, nd, {**OPT, "clump": k})
    out["points"].append(r); print("%.3g %.2g" % (mG, al), {f: (R(r[f]["M_N"] or [0, 0]), R(r[f]["U2"]), float("%.2g" % r[f]["U2_needed_by_scatter"])) for f in FL}, [r["item10_"+k] for k in ("half", "late", "clean")])
save("h4_detail.json", out)
