"""EXTRAPOLATION, not a calculation: share of the own run A continued as exp(-p x) from ln a=2 to the decay, any N, fastest law of E2 and own bound; p=0.27 is the slope of the best run E (1000 particles, softening R1/60). Alpha intervals where the excess is above 1 at a few masses."""
from v3_decay import *
B = [(math.exp(b["ln_rho"]), b["M"], b["share"], b["group"]) for b in json.load(open("v1_bins_A.json"))["bins"]]; o = {}
for p in (.27, .32, .39):
    for law in ("E2fast", "own"):
        f = lambda m, a: ex_low(m, a, B, law=law, div=math.exp(p*max(2/3*math.log(scale(m, False)[0]/a)-2, 0)))[0]; q = dict(whole=whole(f), edges={"%g" % a: edge(lambda m: f(m, a), 1.7, 900) for a in AL}, ranges={})
        for m in (2, 5, 10, 20, 40): g = np.geomspace(4.77e-23/m, 1.9e-20*m/2, 40); z = [a for a in g if f(m, a) > 1]; q["ranges"][str(m)] = [float(min(z)), float(max(z))] if z else None
        o["p=%g %s" % (p, law)] = q; print(p, law, q)
json.dump(o, open("v7_trend.json", "w"), indent=0)
