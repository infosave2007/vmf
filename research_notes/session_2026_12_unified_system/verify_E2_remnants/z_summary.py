"""Slopes, ratios and a comparison with E2 summary.json."""
import json, math, os
H = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(H+"/v1_shares.json")); E = json.load(open(H+"/../E2_remnants/summary.json"))["runs"]; o = {}
g = lambda r, k, q="0": D[r]["snaps"][k]["share"][q]
for r, a, b in [z for z in (("A", "1.00", "2.00"), ("A", "1.50", "2.00"), ("B", "1.00", "2.00"), ("B", "2.00", "2.50"), ("B", "1.00", "2.50"), ("C", "1.00", "2.00"), ("D", "1.00", "2.00"), ("E", "1.00", "1.50"), ("E", "1.00", "2.00"), ("E", "1.50", "2.00"), ("F", "1.00", "2.00")) if z[2] in D[z[0]]["snaps"]]:
    o["decline per e-fold %s %s-%s" % (r, a, b)] = {q: round(math.log(g(r, a, q)/g(r, b, q))/(float(b)-float(a)), 3) for q in ("0", "2.3", "-3") if g(r, b, q) > 0}
o["B over A (same phases, 262 and 1000 particles per M1)"] = {k: {q: round(g("B", k, q)/g("A", k, q), 3) for q in ("0", "2.3", "-3") if q in D["A"]["snaps"][k]["share"]} for k in ("0.00", "1.00", "1.50", "2.00")}
o["C over B (softening R1/60 over R1/30)"] = {k: {q: round(g("C", k, q)/g("B", k, q), 3) for q in ("0", "2.3", "-3")} for k in ("1.00", "1.50", "2.00")}
o["E over A (softening R1/60 over R1/30 at 1000 particles per M1)"] = {k: {q: round(g("E", k, q)/g("A", k, q), 3) for q in ("0", "2.3", "-3")} for k in ("1.00", "1.50", "1.75", "2.00") if k in D["E"]["snaps"]}
o["own A over E2 r128"] = {k: {q: round(g("A", k, q)/E["r128"]["share"][k][q], 3) for q in ("0", "2.3", "-3") if q in E["r128"]["share"][k]} for k in ("0.00", "0.50", "1.00", "1.50", "2.00")}
json.dump(o, open(H+"/summary.json", "w"), indent=0); [print(k, v) for k, v in o.items()]
