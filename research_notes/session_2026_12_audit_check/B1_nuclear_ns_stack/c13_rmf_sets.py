#!/usr/bin/env python3
"""Claim 1.3 / 1.5: five published RMF sets recomputed with OWN code (no repo imports for the physics)."""
import json, math, os, sys
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import own_rmf as o

OUT = {"saturation": {}, "vacuum": {}}
for name, par in o.SETS.items():
    st = lambda a, b, par=par: o.rmf_state(par, a, b)
    s = o.saturation(st)
    pub = o.PUBLISHED[name]
    OUT["saturation"][name] = {"own": s, "published_from_memory": pub,
                               "rel_dev_pct": {k: 100 * (s[k] - pub[k]) / abs(pub[k]) for k in pub}}
    # vacuum audit in Phi = g_s*phi [MeV] and in s = Phi/g_s
    gs = math.sqrt(par["gs2"]); cs = par["ms"]**2 / par["gs2"]; kap, lam = par["kap"], par["lam"]
    U = lambda P: 0.5 * cs * P**2 + kap / 6 * P**3 + lam / 24 * P**4
    # stationary points: P (cs + kap/2 P + lam/6 P^2) = 0
    roots = np.roots([lam / 6, kap / 2, cs]) if lam != 0 else np.array([-2 * cs / kap])
    stat = []
    for r in roots:
        if abs(r.imag) < 1e-9:
            P = r.real; upp = cs + kap * P + lam / 2 * P * P
            stat.append({"Phi_MeV": P, "s_MeV": P / gs, "U_MeV4": U(P), "type": "min" if upp > 0 else "max",
                         "Mstar_there_MeV": o.MN - P})
    zeros = [z.real for z in (np.roots([lam / 24, kap / 6, cs / 2]) if lam != 0 else []) if abs(z.imag) < 1e-9]
    OUT["vacuum"][name] = {"lambda": lam, "bounded_below": lam > 0, "stationary_points_other_than_0": stat,
                           "U_zero_crossings_Phi_MeV": zeros, "U_zero_crossings_s_MeV": [z / gs for z in zeros],
                           "deeper_minimum_exists": any(x["type"] == "min" and x["U_MeV4"] < 0 for x in stat),
                           "physical_window_Phi_0_to_MN_monotone": all(not (0 < x["Phi_MeV"] < o.MN) for x in stat)}
# IU-FSU sensitivity of the second minimum to the last printed digit of lambda
par = dict(o.SETS["IU-FSU"]); gs = math.sqrt(par["gs2"]); cs = par["ms"]**2 / par["gs2"]
sens = {}
for lam in (0.000295, 0.000296, 0.000297, 0.0002955, 0.0002965):
    r = np.roots([lam / 6, par["kap"] / 2, cs]); r = sorted(x.real for x in r)
    sens[str(lam)] = {"s_min_MeV": r[0] / gs, "Phi_min_MeV": r[0]}
OUT["IUFSU_second_minimum_sensitivity"] = sens
OUT["IUFSU_claimed_minus_2291_check"] = {"paper_value_s_MeV": -2291.0, "own_value_s_MeV": sens["0.000296"]["s_min_MeV"],
                                          "repo_json_value_s_MeV": -3285.5921067994514}
json.dump(OUT, open(os.path.join(HERE, "c13_rmf_sets.json"), "w"), indent=1, default=float)
for n, v in OUT["saturation"].items():
    print(n, {k: round(x, 4) for k, x in v["own"].items()}, {k: round(x, 2) for k, x in v["rel_dev_pct"].items()})
for n, v in OUT["vacuum"].items():
    print(n, json.dumps(v, default=float))
print(json.dumps(sens, indent=0))
