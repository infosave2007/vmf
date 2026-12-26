"""Penalty at l=2..10 from the freeze-point shift: ten fits, whole map; two transfer calculations; table of passing points; limits in m."""
import json, math, sys
sys.dont_write_bytecode = True
import numpy as np
from pathlib import Path
from scipy.interpolate import PchipInterpolator
H = Path(__file__).resolve().parent; L = lambda n: json.load(open(H/n))
PL = np.array([225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658]); l = np.arange(2, 11)
K = L("c4_class_pieces.json"); F5 = json.load(open(H.parent/"H2_one_action_cycle/f5_low_multipoles.json"))["cases"]
def g(a, m): return .86*float(np.sum((2*l+1)*(PL*(1/m-1/a)+np.log(m/a))))
def pen(n, r):
    k = K[n]; f = l*(l+1)/2/math.pi; a, b, c = (np.array(k[x][2:11])*f for x in ("aa", "ab", "bb")); q = np.array(F5[n+":P=40.00"]["pieces_aa_ab_bb"]); return g(a, a+2*r*b+r*r*c), g(q[:, 0], q[:, 0]+2*r*q[:, 1]+r*r*q[:, 2])
if __name__ == "__main__":
    R = np.linspace(0, 1, 2001); out = {"r_max": {}, "map": {}, "pass": []}
    for n in K: p = np.array([max(pen(n, r)) for r in R]); out["r_max"][n] = float(R[p < 2][-1])
    print("r_max", {k: round(v, 3) for k, v in out["r_max"].items()}); M = L("c6_map.json")
    for k, r in M.items():
        if "P" not in r: out["map"][k] = r.get("skip") or r.get("fail"); continue
        p = {n: round(max(pen(n, r["r_shift"])), 3) for n in K}; w = max(p, key=p.get)
        items = {"2shift": p[w] < 2, "4": 5e-3 < r["T_dec_GeV"] < r["m_GeV"], "5": abs(r["fNL"]+.9) < 10.2 and abs(r["S_over_zeta"]) < .01, "6": r["dNeff_gravitons_max"] < .17}
        out["map"][k] = {"penalty": p, "worst": [w, p[w]], "items": items}
        if all(items.values()): out["pass"].append(k)
    for m in sorted({r["m"] for r in M.values()}): print("m=%.0e" % m, " ".join("%.0e:%s" % (r["alpha"], ("%.2f%s" % (out["map"][k]["worst"][1], "".join(x for x, v in out["map"][k]["items"].items() if not v) and "("+",".join(x for x, v in out["map"][k]["items"].items() if not v)+")")) if "P" in r else "-") for k, r in M.items() if r["m"] == m))
    print("pass", out["pass"])
    c8 = L("c8_shapes_chi0.json") if (H/"c8_shapes_chi0.json").exists() else {}
    s = [(r["m"], r["r_shift"]) for a, r in c8.items() if a.startswith("m|") and "P" in r]+[(r["m"], r["r_shift"]) for r in M.values() if "P" in r and abs(r["alpha"]-1e-20) < 1e-25]
    if s:
        s = sorted(set(s)); f = PchipInterpolator(np.log([x[0] for x in s]), [x[1] for x in s]); x = np.linspace(math.log(s[0][0]), math.log(s[-1][0]), 4001); rm = min(out["r_max"].values()); y = f(x); out["m_max_alpha_1e-20"] = {n: float(math.exp(x[np.where(y < v)[0][-1]])) if (y < v).any() else None for n, v in out["r_max"].items()}; print("m_max", out["m_max_alpha_1e-20"])
    json.dump(out, open(H/"c11_penalty.json", "w"), indent=0)
