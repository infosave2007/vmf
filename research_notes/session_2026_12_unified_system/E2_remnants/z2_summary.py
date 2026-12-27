"""Collects the simulated shares, checks and edges in summary.json; copies the clump tables of the runs without particle data."""
from sim import *
o = dict(runs={}, waves={}); tr = {}
for nm in ("r128", "r128f", "r96s2", "r64", "t64eta", "t64", "r64p0", "r64p2", "r64e15", "b96"):
    f = os.path.join(WK, "an_%s.json" % nm)
    if not os.path.exists(f): continue
    A = json.load(open(f)); m = A["meta"]; q = {k: m[k] for k in ("n", "npm", "point", "seed", "eps_over_R1")}; q["args"] = m["args"][6:]; q["ticks"] = A["ticks"]; q["Mlim_WangWhite_over_M1"] = 10.1*m["L_ko"]/m["n"]/.6**2/m["M1"]; q["energy_error_end"] = A["layzer"][-1]["error_over_aW"]
    q["share"] = {"%.2f" % s["ln_a"]: {g: round(p["share"], 4) for g, p in s["patches"].items()} for s in A["snaps"]}; q["share_in_patches_over_100_particles"] = {"%.2f" % s["ln_a"]: {g: round(p["over_100"], 4) for g, p in s["patches"].items()} for s in A["snaps"]}; q["retention_end"] = A["snaps"][-1]["retention"]; o["runs"][nm] = q
r = o["runs"]; g = lambda n, x, k="0": r[n]["share"][x][k]; o["resolution_r64_over_r128"] = {x: {k: round(g("r64", x, k)/g("r128", x, k), 3) for k in ("0", "2.3", "-3", "-6") if k in r["r64"]["share"][x]} for x in ("0.25", "0.50", "1.00", "1.50", "2.00")}
o["decline_per_efold"] = {n+" "+k+" "+a+"-"+b: round(-math.log(g(n, b, k)/g(n, a, k))/(float(b)-float(a)), 3) for n in ("r128", "r64") for k in ("0", "-3") for a, b in (("1.00", "2.00"), ("1.50", "2.00"))}
o["wave_validity"] = [dict(m_GeV=p["m_GeV"], generation=x["efold"], mvR=x["R_m"]*x["v"]) for p in json.load(open(os.path.join(HERE, "s1_spectrum.json"))) for x in p["generations"][:4]]
for f in glob.glob(os.path.join(WK, "z1_*.json")) if (glob := __import__("glob")) else []:
    z = json.load(open(f)); s = z["series"]
    if len(s) > 20: o["waves"][os.path.basename(f)] = dict(q=z["q"], t_relax=z["t_relax"], rows=[dict(t_over_tr=round(v["t"]/z["t_relax"], 2), bound_mass=round(v["M"], 2), star=round(v["star"], 2), outside_star=round(v["M"]-v["star"], 2)) for v in s[::6]+[s[-1]]])
json.dump(o, open(os.path.join(HERE, "summary.json"), "w"), indent=0); print(json.dumps({k: v for k, v in o.items() if k != "runs"}, indent=0)); print({n: (q["share"][max(q["share"], key=float)], round(q["Mlim_WangWhite_over_M1"], 3), round(q["energy_error_end"], 4)) for n, q in r.items()})
