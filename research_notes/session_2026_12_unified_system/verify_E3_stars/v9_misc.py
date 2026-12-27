"""Small checks: direct collapse against the strictest limit on the whole grid; energy ratio of the D4 stars; share of points above the limit in the builder's central estimate with and without the factor P_unmerged; stretch factors of the kinetic model."""
from v4_shares import *
G = json.load(open("../E3_stars/p1_map.json")); D3 = json.load(open("../D3_clumps/d6_clump_decay.json")); K = json.load(open("../E3_stars/k3_compare.json")); V8 = json.load(open("../verify_D4_joint_derived/v8_stars.json")); o = {}
sH = max(q["black_holes"]["sigma_horizon"] for q in D3); b = .05556*sH**5; Ms = np.geomspace(2e10, 1e16, 400)
o["direct"] = dict(sigma_horizon=sH, beta=b, builder_points="%d points, m %.3g-%.3g GeV" % (len(D3), min(q["m_GeV"] for q in D3), max(q["m_GeV"] for q in D3)), max_ratio_grid=max(((b/min(lim(M, r["T_dec_GeV"]) for M in Ms if M > CRIT/r["m_GeV"]), r["m_GeV"], r["alpha"]) for r in G)))
o["D4_stars_x3_over_eps2"] = [s["share"]**3/s["eps"]**2 for s in V8["stars"]]
c = [(r["central"], r["central_halo"]["P_unmerged"] if r["central_halo"] else 1., r["share_limit"], r["central_halo"] and r["central_halo"]["mu_over_first"]) for r in G]; o["central_above_limit"] = sum(a > l for a, p, l, _ in c); o["central_above_limit_without_P_unmerged"] = sum(p > 0 and a/p > l for a, p, l, _ in c); o["central_halo_mass_over_first"] = [min(x[3] for x in c if x[3]), max(x[3] for x in c if x[3])]
o["kinetic_over_3d"] = {k["run"]: [round(r["kinetic"]/r["star_3d"], 2) for r in k["rows"]] for k in K}; o["kinetic_time_stretch"] = {k["run"]: [round(r["slow"], 1) for r in k["rows"]] for k in K}
print(json.dumps(o, indent=0)); json.dump(o, open("v9_misc.json", "w"), indent=0)
