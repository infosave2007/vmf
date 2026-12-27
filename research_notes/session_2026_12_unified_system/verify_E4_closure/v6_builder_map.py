"""Claims against the files: statuses and rectangles recomputed from the numbers in p6_map.json with the own rectangle search; clean rectangle recomputed the same way."""
from v3_map import rectangles, r3, json, os, np, BASE, HERE
d = json.load(open(os.path.join(BASE, "E4_closure", "p6_map.json"))); c = d["columns"]; P = [dict(zip(c, p)) for p in d["points"]]; m = np.array(d["m_GeV"]); a = sorted(set(p["alpha"] for p in P)); n = (len(m), len(a)); I = np.zeros(n, bool); D = {k: np.full(n, np.nan) for k in c[3:]}
for p in P:
    q = (p["i"], a.index(p["alpha"])); I[q] = True
    for k in D: D[k][q] = p[k]
np.seterr(invalid="ignore"); V = I & ((D["delay_low"] > .1) | (D["late_low"] > 1)); U = I & ((D["delay_high"] > .1) | (D["late_high"] > 1)); s = D["star_central"]; o = {}
for k, g in {"not violated": I & ~V, "violated": V, "harmless apart from stars": I & ~V & ~U, "central stars below limit, not violated": I & ~V & (s < 1), "hard stars below limit, not violated": I & ~V & (D["star_hard"] < 1), "delay alone": I & (D["delay_low"] > .1) & ~(D["late_low"] > 1)}.items(): o[k] = dict(points=int(g.sum()), rectangle=r3(rectangles(g, np.log10(m), np.log10(a)))); print(k, o[k])
z = s[I & ~V]; o["central"] = dict(median=float(np.median(z)), q5_q95=[float(x) for x in np.quantile(z, [.05, .95])], above=int((z > 1).sum()), of=int(I.sum()), above_1e5=int((z > 1e5).sum())); o["star_upper_min"] = float(D["star_upper"][I & ~V].min()); o["mass_of_first_fully_violated_rows"] = [float(m[i]) for i in range(len(m)) if V[i][I[i]].all()]; print(o["central"], o["star_upper_min"], o["mass_of_first_fully_violated_rows"])
json.dump(r3(o), open(os.path.join(HERE, "v6_builder_map.json"), "w"), indent=0)
