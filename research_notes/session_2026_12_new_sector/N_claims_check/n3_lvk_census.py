#!/usr/bin/env python3
"""N3: independent recount of the LVK census (Frontier 132) and its discriminating power.
Reads the repo data file read-only: verification/data/gwtc_events.csv (path given as argv[1]).
Criterion of the repo script: every event with M_f > 10 Msun has a Kerr-Hayward horizon at the
ASSUMED spins a* = 0.68 and a* = 0.88 (the same two spins for all events; measured spins are not used).
Own code: horizon threshold from a_hor^2 = max_r(2 r m(r) - r^2) with scipy; no repo code imported."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar, brentq

CSV = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent / "n3_lvk_census.json"
ELL, GM = 2.2016728785467903, 1.476625038

def a_hor(L):
    f = lambda r: -(2*r*r**3/(r**3 + 2*L*L) - r*r)
    r = np.linspace(1e-3, 3, 30001)
    i = int(np.argmin(f(r)))
    res = minimize_scalar(f, bounds=(max(r[i]-1e-3, 1e-6), r[i]+1e-3), method="bounded", options={"xatol": 1e-14})
    v = -res.fun
    return math.sqrt(v) if v >= 0 else float("nan")   # nan: no horizon even at a = 0
def M_threshold(a, ell=ELL):
    """Mass below which a KH object with spin a has no horizon."""
    g = lambda M: (a_hor(ell/(GM*M)) if not math.isnan(a_hor(ell/(GM*M))) else -1.0) - a
    return brentq(g, 0.2*ell/ELL, 5000*ell/ELL, xtol=1e-12)

def fl(s):
    try:
        v = float(s); return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None

latest, n_rows, n_imputed_rows = {}, 0, 0
with CSV.open(newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        n_rows += 1
        name = (row.get("commonName") or row.get("id") or "").strip()
        if not name: continue
        ver = int(fl(row.get("version")) or 0)
        mf, mt, m1, m2 = (fl(row.get(k)) for k in ("final_mass_source", "total_mass_source", "mass_1_source", "mass_2_source"))
        imputed = False
        if mf is None and mt is not None: mf, imputed = 0.95*mt, True
        elif mf is None and m1 is not None and m2 is not None: mf, imputed = 0.95*(m1+m2), True
        dl = fl(row.get("luminosity_distance"))
        if mf is None or mf <= 0 or dl is None or dl <= 0: continue
        if imputed: n_imputed_rows += 1
        p = latest.get(name)
        if p is None or ver >= p["ver"]:
            latest[name] = {"name": name, "ver": ver, "Mf": mf, "imputed": imputed, "chi_eff": fl(row.get("chi_eff")),
                            "cat": row.get("catalog.shortName", "")}
ev = sorted(latest.values(), key=lambda e: e["Mf"])
heavy = [e for e in ev if e["Mf"] > 10.0]; light = [e for e in ev if e["Mf"] <= 10.0]
for e in ev:
    e["a_hor"] = a_hor(ELL/(GM*e["Mf"]))
out = {"csv_rows": n_rows, "unique_events": len(ev), "heavy_gt10": len(heavy), "light_le10": len(light),
       "heavy_with_imputed_Mf_0p95Mtot": sum(e["imputed"] for e in heavy)}
for a in (0.0, 0.68, 0.88):
    out[f"heavy_with_horizon_at_a{a}"] = sum(1 for e in heavy if e["a_hor"] >= a)
    out[f"light_with_horizon_at_a{a}"] = sum(1 for e in light if not math.isnan(e["a_hor"]) and e["a_hor"] >= a)
out["lightest_heavy"] = {k: heavy[0][k] for k in ("name", "Mf", "a_hor", "imputed", "cat")}
out["five_lightest_heavy"] = [{k: e[k] for k in ("name", "Mf", "a_hor", "imputed")} for e in heavy[:5]]
out["light_events"] = [{k: e[k] for k in ("name", "Mf", "a_hor", "imputed", "chi_eff")} for e in light]
out["M_threshold_Msun_at_ell_NVG"] = {str(a): M_threshold(a) for a in (0.0, 0.5, 0.68, 0.8, 0.88, 0.95, 0.99)}
# GR (ell = 0): a Kerr horizon exists for every |a| <= 1, so the same criterion gives the same count
out["GR_ell0_heavy_with_horizon"] = len(heavy)
# smallest ell at which the repo criterion (horizon at a = 0.88 for all M_f > 10) first fails:
# threshold mass scales linearly with ell, so ell_fail = ell * Mf_min / M_thr(0.88)
mmin = heavy[0]["Mf"]
out["ell_first_fail_km"] = {f"a{a}": ELL*mmin/M_threshold(a) for a in (0.0, 0.68, 0.88)}
out["ell_first_fail_over_ell_NVG"] = {k: v/ELL for k, v in out["ell_first_fail_km"].items()}
# the cut itself: if the 10 Msun cut is replaced by 'all events', how many keep a horizon at a = 0.88?
out["all_events_with_horizon_at_a0.88"] = sum(1 for e in ev if not math.isnan(e["a_hor"]) and e["a_hor"] >= 0.88)
out["note"] = ("The spins 0.68 and 0.88 are assumed, identical for all events; chi_eff is in the CSV but the remnant spin is not, "
               "so a test with measured remnant spins cannot be done from this file.")
OUT.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
