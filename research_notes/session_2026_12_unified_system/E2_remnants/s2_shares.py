"""Clump table for the map from the analysis of one run. argv: run, ln a of the snapshot, smallest patch (particles)"""
from sim import *
nm, x, pm = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); A = json.load(open(os.path.join(WK, "an_%s.json" % nm))); s = min(A["snaps"], key=lambda s: abs(s["ln_a"]-x)); npm = A["meta"]["npm"]; e = np.geomspace(1e-3, 1e4, 29); B = []
for q, p in s["patches"].items():
    for i, h in enumerate(p["mass_hist"]):
        M = math.sqrt(e[i]*e[i+1])
        if h > 0 and M*npm >= pm: B.append(dict(ln_rho=float(q)+math.log(p["mean_density_ratio"]), M=M, share=h, group=q))
json.dump(dict(source=dict(run=nm, ln_a=s["ln_a"], npm=npm, min_patch=pm), bins=B, sums={q: sum(b["share"] for b in B if b["group"] == q) for q in s["patches"]}), open(os.path.join(HERE, "s2_shares.json"), "w"), indent=0)
print({q: round(sum(b["share"] for b in B if b["group"] == q), 4) for q in s["patches"]})
