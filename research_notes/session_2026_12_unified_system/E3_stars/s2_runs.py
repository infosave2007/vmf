"""Summary of the 3D runs (time series stay in E3_WORK): star mass from the central density, star energy against the energy of the cloud, mergers of N stars."""
import os, json, math, numpy as np
W = os.environ["E3_WORK"]; HERE = os.path.dirname(os.path.abspath(__file__)); out = []
for f in ("box_M20_L18_n64_s1", "box_M50_L36_n96_s1", "halo_M12_L24_n96_s1", "halo_M20_L50_n160_s1", "stars_N8_m2.5_R9_s1", "stars_N20_m1.8_R11_s2"):
    d = np.load(os.path.join(W, f+".npz")); T, X, S, e = d["T"], d["X"], d["S"], d["e0"]; me = json.loads(str(d["meta"])); m = 2.0618*(4*math.pi*X)**.25; iso = not f.startswith("box"); c = 1.4186/me["L"]*iso; E0 = e[1]+e[2]-c*e[0]**2; r = dict(run=f, meta=me, M0=e[0], E0=E0, t_end=T[-1], series=[])
    for i in sorted(set(np.unique(np.geomspace(1, len(S), 10).astype(int)-1))): s = S[i]; q = (T > .85*s[0]) & (T <= s[0]); a = float(np.median(m[q])); r["series"].append(dict(t=s[0], mass=s[1], energy=s[2]+s[3]-c*s[1]**2, star=a, star_half_mass_estimate=s[5], star_energy_over_E0=.0543*a**3/abs(E0), r_half_over_dx=s[6]*me["n"]/me["L"]))
    if "N" in me: a = r["series"][-1]["star"]; r["star_over_initial_star"] = a/me["m"]; r["star_energy_over_sum_of_initial"] = a**3/me["N"]/me["m"]**3; r["N_to_one_third"] = me["N"]**(1/3)
    out.append(r); print(f, "E0 %.2f" % E0, {k: round(float(v), 3) for k, v in r["series"][-1].items()}, {k: round(v, 3) for k, v in r.items() if k.startswith(("star_", "N_"))})
json.dump(out, open(os.path.join(HERE, "s2_runs.json"), "w"), indent=0, default=float)
