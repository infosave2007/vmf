"""How the edges in m move: background without phi quanta (first halos at H twice higher, mass 0.65), clump scales +-, limits, share not divided or divided by 100, N_eff window, minimum masses for late energy over the whole alpha range."""
import p3_late as L, math, json, os, numpy as np
from p3_late import *
AL = (2.5e-23, 6.5e-22, 1.7e-20); f3 = lambda x: x and float("%.3g" % x); o = {}
def HH(fH=1., fM=1.):
    def g(m): h = Halo(m); h.H1 *= fH; h.mu1 *= fM; return h
    return g
def whole(fn):
    ok = None
    for m in np.geomspace(1.7, 150, 40):
        if all(fn(m, a) > 1 for a in np.geomspace(4.77e-23/m*1.01, 1.9e-20*m/2, 10)): ok = float(m)
        else: break
    return ok
V = {"main": (HH(), {}), "background without phi quanta": (HH(2.04, .65), {}), "H1 x 1.3": (HH(1.3), {}), "H1 / 1.3": (HH(1/1.3), {}), "share not divided": (HH(), dict(div=1.)), "share / 100": (HH(), dict(div=100.)), "slow escape": (HH(), dict(law=slow)), "limit of E2": (HH(), dict(kind="E2")), "strongest class": (HH(), dict(kind="strong"))}
for k, (h, w) in V.items(): fn = lambda m, a: low_x(h(m), m, a, **w)[0]; o["violated: "+k] = dict(edges=[f3(medge(lambda m: fn(m, a), 2., 3000.)) for a in AL], whole_alpha_range_up_to=f3(whole(fn))); print(k, o["violated: "+k], flush=True)
for k, h in {"main": HH(), "background without phi quanta": HH(2.04, .65), "H1 x 1.3": HH(1.3), "H1 / 1.3": HH(1/1.3), "masses x 3": HH(1., 3.)}.items(): o["not harmless: "+k] = [f3(medge(lambda m: high_x(h(m), m, a)[0], 20., 4000., 18)) for a in AL]; print(k, o["not harmless: "+k], flush=True)
for a in AL: print("what sets the harmless edge at", a, high_x(Halo(200.), 200., a))
json.dump(o, open(os.path.join(OUT, "p9_sens.json"), "w"), indent=0)
