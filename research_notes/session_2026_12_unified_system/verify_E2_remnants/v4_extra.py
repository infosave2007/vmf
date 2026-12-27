"""Further edges: (a) harmless part with the clump masses found in the simulations instead of the typical mass, slow escape; (b) only clumps that have not relaxed; (c) trend and early-limit variants; (d) largest allowed share. argv: tag, main share file, big-box share file"""
from v3_decay import *
tag = sys.argv[1]; rd = lambda f, t="": [(math.exp(b["ln_rho"]), b["M"], b["share"], t+b["group"]) for b in json.load(open(f))["bins"]]; B, C = rd(sys.argv[2]), rd(sys.argv[3], "big "); o = {}
def hi_sim(m, a, law="slow", fix=True, smin=1e-3, kind="had"):
    """simulated clumps, simulated share, no division, slow escape"""
    return ex_low(m, a, [b for b in B+C if b[2] > smin], kind=kind, law=law, div=1., fix=fix)[0]
o["harmless above, simulated clump masses and shares, slow"] = {"%g" % a: edge(lambda m: hi_sim(m, a), 10, 6600, 30) for a in AL}
o["same, epoch as E2"] = {"%g" % a: edge(lambda m: hi_sim(m, a, fix=False), 10, 6600, 30) for a in AL}
o["same, epoch as E2, only the run r128 or A"] = {"%g" % a: edge(lambda m: ex_low(m, a, [b for b in B if b[2] > 1e-3], kind="had", law="slow", div=1.)[0], 10, 6600, 30) for a in AL}
o["same, epoch as E2, fast escape"] = {"%g" % a: edge(lambda m: hi_sim(m, a, "E2fast", False), 10, 6600, 30) for a in AL}
for k, w in {"any": {}, "any, own bound": dict(law="own"), "pion": dict(kind="pion"), "any, 30 percent, after 1 s": dict(late=.3, tmin=1.)}.items(): o["violated, only unrelaxed clumps, "+k] = dict(whole=whole(lambda m, a: ex_low(m, a, B+C, relax=True, **w)[0]), edges={"%g" % a: edge(lambda m: ex_low(m, a, B+C, relax=True, **w)[0], 2.2, 900) for a in AL})
f3 = lambda m, a, early, tm=.1: ex_low(m, a, B, early=early, tmin=tm)[0]
for e in (.3, 3., 10.): o["violated, limit before 1 s = %g of the radiation" % e] = dict(whole=whole(lambda m, a: f3(m, a, e)), edges={"%g" % a: edge(lambda m: f3(m, a, e), 2.2, 900) for a in AL})
def trend(m, a, kind="any", p=.39, law="E2fast"): x = 2/3*math.log(scale(m, False)[0]/a); return ex_low(m, a, B, kind=kind, div=math.exp(p*max(x-2, 0)), law=law)[0]
for p in (.13, .25, .39, .6): o["violated if the share falls as exp(-%g x) to the decay, any" % p] = dict(whole=whole(lambda m, a: trend(m, a, p=p)), edges={"%g" % a: edge(lambda m: trend(m, a, p=p), 1.7, 900) for a in AL}, at_2GeV=[(float("%.3g" % a), round(trend(2., a, p=p), 3)) for a in np.geomspace(4.77e-23/2, 1.9e-20, 9)])
o["same, 0.39, pion"] = dict(whole=whole(lambda m, a: trend(m, a, "pion")), edges={"%g" % a: edge(lambda m: trend(m, a, "pion"), 1.7, 900) for a in AL})
def need(m, a, kind, law): return min(1/(.75*Trh(m, a)*np.max(np.maximum(left(m, a, r, M, law, T_, False), 1e-300)/limit(kind, m, T_))) for r, M in ((1, 1), (.05, 5), (1e-3, 80)))
o["largest allowed share, fastest E2 law, any"] = {"%g GeV" % m: [float("%.2g" % need(m, a, "any", "E2fast")) for a in np.geomspace(4.77e-23/m, 1.9e-20*m/2, 5)] for m in (2, 7, 26, 60)}
o["largest allowed share, fastest E2 law, pion"] = {"%g GeV" % m: [float("%.2g" % need(m, a, "pion", "E2fast")) for a in np.geomspace(4.77e-23/m, 1.9e-20*m/2, 5)] for m in (2, 7, 26, 60)}
o["relaxation time of the first halos over their age"] = {"%.0f GeV" % p["m_GeV"]: .047*p["mvR"]**3/math.log(p["mvR"])*(p["R1_m"]/p["v"])/(2/3/p["H_first_over_m"]) for p in S2}
for k, v in o.items(): print(k, v)
json.dump(o, open("v4_extra_%s.json" % tag, "w"), indent=0, default=float)
