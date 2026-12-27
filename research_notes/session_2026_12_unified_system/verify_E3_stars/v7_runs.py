"""Summary of own 3D runs and of the energy ledger of the builder's runs."""
import os, glob, json, math, numpy as np
from scipy.optimize import brentq
MU, GAM = 2.0620670, .0542; W = os.environ["VE3_WORK"]; B = os.path.join(os.environ["UNI_SCRATCH"], "work_e_stars", "runs"); out = dict(own=[], builder_ledger=[])
law = lambda t, e: brentq(lambda x: 3*math.log(1+x**3/e**2)-5*math.log(1-x)-math.log((t+.1)/1.1), 1e-12, .999) if t > 1 else 0.
for f in sorted(glob.glob(os.path.join(W, "*.npz"))):
    d = np.load(f); m = json.loads(str(d["meta"])); T, X, S = d["T"], MU*(4*np.pi*d["X"])**.25, d["S"]; med = lambda t, w=.1: float(np.median(X[(T > t*(1-w)) & (T <= t*(1+w))])); E0 = float(d["E0"][1]+d["E0"][2]); r = dict(run=os.path.basename(f)[:-4], meta=m, E0=E0, t_end=float(T[-1]), rows=[])
    if m["mode"] == "box":
        tg = .9*math.sqrt(2)/(12*math.pi**3*(m["M"]/m["L"]**3)**2*math.log(m["L"])); e = math.sqrt(.75/GAM)/m["M"]; base = med(.4*tg, .3); r["t_gr"] = tg; r["energy_drift"] = float((S[-1][2]+S[-1][3])/E0-1)
        r["formation_over_tgr_15_35_percent"] = [next((float(t) for t in np.arange(.5, 3, .02) if t*tg*1.1 < T[-1] and med(t*tg) > z*base), None) for z in (1.15, 1.35)]
        for t in (1.5, 2, 3, 4, 6, 8, 10, 12): 
            if t*tg*1.1 < T[-1]: r["rows"].append(dict(tau=t, star=med(t*tg), law=law(t, e)*m["M"]))
    else:
        for t in (25, 50, 75, 100, 150, 200, 250, 295, 315):
            if t > T[-1]: continue
            i = int(np.argmin(abs(S[:, 0]-t))); a = med(t, .12); r["rows"].append(dict(t=t, mass=float(S[i, 1]), energy=float(S[i, 2]+S[i, 3]), star=a, star_fit=float(np.median(S[max(0, i-2):i+3, 5])), star_energy_over_E0=GAM*a**3/abs(E0), star_energy_over_energy_left=GAM*a**3/abs(float(S[i, 2]+S[i, 3])), mean_energy_per_mass_of_lost=(E0-float(S[i, 2]+S[i, 3]))/max(float(d["E0"][0])-float(S[i, 1]), 1e-9)))
        if m["mode"] == "stars": r["star_over_initial"] = r["rows"][-1]["star"]/m["m"] if r["rows"] else None
    out["own"].append(r); print(r["run"], "E0 %.2f" % E0, {k: v for k, v in r.items() if k not in ("rows", "meta", "run", "E0")}); [print("   ", {k: round(v, 3) for k, v in q.items()}) for q in r["rows"]]
for n in ("halo_M12_L24_n96_s1", "halo_M20_L50_n160_s1", "stars_N8_m2.5_R9_s1", "stars_N20_m1.8_R11_s2"):
    d = np.load(os.path.join(B, n+".npz")); m = json.loads(str(d["meta"])); c = 2.837297/2/m["L"]; e = d["e0"]; s = d["S"][-1]; E0 = e[1]+e[2]-c*e[0]**2; E = s[2]+s[3]-c*s[1]**2; a = 2.0618*(4*np.pi*float(np.median(d["X"][-100:])))**.25; out["builder_ledger"].append(dict(run=n, E0=E0, E_end=E, mass0=e[0], mass_end=s[1], energy_per_mass_of_lost=(E0-E)/(e[0]-s[1]), star=a, star_share_of_mass_left=a/s[1], star_energy_over_E0=GAM*a**3/abs(E0), star_energy_over_energy_left=GAM*a**3/abs(E))); print({k: v if isinstance(v, str) else round(float(v), 3) for k, v in out["builder_ledger"][-1].items()})
json.dump(out, open("v7_runs.json", "w"), indent=0, default=float)
