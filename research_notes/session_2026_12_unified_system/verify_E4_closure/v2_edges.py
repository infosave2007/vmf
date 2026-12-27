"""V2, V3, V6, V7: edges in m of the violated and of the harmless part of late energy, delay of the decay time, continued loss (extrapolation), stars with a larger share."""
from vlib import *
AL = (2.5e-23, 1e-22, 6.5e-22, 3e-21, 1.7e-20); f3 = lambda x: None if x is None else float("%.3g" % x)
def medge(f, a=1.7, b=6500., n=30):
    g = np.geomspace(a, b, n); q = [f(z) > 1 for z in g]
    if not any(q): return None
    i = max(k for k in range(n) if q[k])
    if i == n-1: return b
    p, r = g[i], g[i+1]
    for _ in range(7): c = math.sqrt(p*r); p, r = (c, r) if f(c) > 1 else (p, c)
    return math.sqrt(p*r)
def whole(f):
    ok = None
    for m in np.geomspace(1.7, 150, 36):
        if all(f(m, a) > 1 for a in np.geomspace(4.77e-23/m*1.01, 1.9e-20*m/2, 12)): ok = float(m)
        else: break
    return ok
if __name__ == "__main__":
    o = {}; Lb, L2 = Lweak("builder"), Lweak("E2")
    V = {"own law, own limit, shares E2": {}, "own law, own limit, shares verify_E2": dict(run="verify_E2"), "own limit without the factor 2 in the rate": dict(law=lambda g, R, v: np.minimum(np.maximum(1, np.sqrt(g)), sum(count(g, R, v))/(1+count(g, R, v)[0]))), "limit of builder": dict(L=Lb), "limit of E2": dict(L=L2), "share/100": dict(div=100.), "share not divided": dict(div=1.), "EXTRAPOLATION loss 0.27 per e-fold, share not divided by 10": dict(div=1., loss=.27), "EXTRAPOLATION loss 0.35 per e-fold, share not divided by 10": dict(div=1., loss=.35), "EXTRAPOLATION loss 0.35 per e-fold and /10": dict(loss=.35)}
    for k, w in V.items(): f = lambda m, a: low(H(m), a, **w)[0]; o["violated: "+k] = dict(edges={"%g" % a: f3(medge(lambda m: f(m, a))) for a in AL}, whole_alpha_range_up_to=f3(whole(f))); print(k, o["violated: "+k], flush=True)
    for k, w in {"slow": {}, "quick law": dict(law=quick)}.items(): o["not harmless: "+k] = {"%g" % a: f3(medge(lambda m: high(H(m), a, **w), 10, 6500, 22)) for a in AL}; print(k, o["not harmless: "+k], flush=True)
    for s in (.05, 1.): o["not harmless: stars with share %g" % s] = {"%g" % a: f3(medge(lambda m: stars_late(H(m), a, s), 1.7, 6500, 40)) for a in AL}; print("stars", s, o["not harmless: stars with share %g" % s], flush=True)
    for k, (h, f, l, c) in {"smallest estimate (quick law)": (.67, .9, quick, 0), "uniform, H=Gamma, slow": (1., 1., slow, 0), "largest estimate (profile, slow)": (2.7, 1., slow, 10.)}.items():
        lo, hi = 1e-5, 10.
        for _ in range(45): c0 = math.sqrt(lo*hi); lo, hi = (lo, c0) if delay(c0*2/MP, 2., h, f, l, c) > .1 else (c0, hi)
        o["delay 10 percent at alpha M_Pl/m: "+k] = f3(lo); print(k, f3(lo), "alpha at 60 GeV %.2g" % (lo*60/MP), flush=True)
    json.dump(o, open(os.path.join(HERE, "v2_edges.json"), "w"), indent=0)
