from h1_region import *
import time
merge([t for t in ("main", "high", "top", "top2", "top3") if os.path.exists(os.path.join(D4, "b1_%s.json" % t))]); nd = Need("all"); out = {}; t0 = time.time()
mp = m_pen(nd); out["m_top_from_penalty"] = dict(main=mp, GeV=mp and mp*UNIT, r_limit=r_limit(), fsky1=m_pen(nd, fsky=1.), pen_plus5=m_pen(nd, scale=1.05), pen_minus5=m_pen(nd, scale=.95)); print(out["m_top_from_penalty"], exp(nd.lm[-1])); top = mp or exp(nd.lm[-1])
V = {"items 1-9": {}, "plus half-energy time": dict(clump="half"), "plus late energy not violated": dict(clump="late"), "plus late energy clean without survival assumption": dict(clump="clean")}
for k, o in V.items():
    m, A, G = grid(nd, {**OPT, **o}); out[k] = rect(m, A, G, top); i = np.where(G.any(1))[0]; out[k]["edges"] = [dict(m_GeV=m[j]*UNIT, alpha=[A[G[j]].min(), A[G[j]].max()], connected=bool(np.diff(np.where(G[j])[0]).max(initial=1) == 1)) for j in i[::3]]; print("==", k, {a: b for a, b in out[k].items() if a != "edges"}); [print("   %.3g  %.2e %.2e %s" % (e["m_GeV"], *e["alpha"], e["connected"])) for e in out[k]["edges"]]; save("h2_regions.json", out)
print(time.time()-t0)
