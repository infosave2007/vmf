#!/usr/bin/env python3
"""Claim 3.4: are the HADES/STAR HEPData files present, really loaded by f91, and what does a
structureless baseline give on the same bins?  Own loader + own chi2 (no repo code)."""
import glob, hashlib, json, math, os, re
import numpy as np
D = "../../../verification/data/"
out = {"files": {}}
for p in sorted(glob.glob(D + "hepdata_*.json")):
    j = json.load(open(p))
    out["files"][os.path.basename(p)] = {"bytes": os.path.getsize(p), "doi": j.get("doi"), "name": j.get("name"), "location": j.get("location"),
                                         "n_rows": len(j["values"]), "error_labels": sorted({e.get("label") for r in j["values"] for e in r["y"][0].get("errors", [])}),
                                         "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]}
src91 = open("../../../verification/nvg_frontier91_hades_hepdata_acceptance_chi2_audit.py").read()
src92 = open("../../../verification/nvg_frontier92_multi_experiment_hades_star_dalitz_audit.py").read()
out["loaded_by_f91"] = sorted(set(re.findall(r"hepdata_[a-z0-9_]+\.json", src91)))
out["loaded_by_f92"] = sorted(set(re.findall(r"hepdata_[a-z0-9_]+\.json", src92)))
out["f91_mentions_STAR_file"] = "hepdata_star" in src91
out["f91_network_calls"] = bool(re.search(r"urlopen|requests\.|http", src91))

j = json.load(open(D + "hepdata_hades_ins1758156_fig3_excess.json"))
M = np.array([float(r["x"][0]["value"]) * 1e3 for r in j["values"]])
Y = np.array([float(r["y"][0]["value"]) for r in j["values"]])
def err(r, key):
    return sum(float(e["symerror"]) ** 2 for e in r["y"][0]["errors"] if key in e["label"].lower()) ** 0.5
Es = np.array([err(r, "stat") for r in j["values"]]); Ey = np.array([err(r, "syst") for r in j["values"]])
Et = np.hypot(Es, Ey)
out["fig3"] = {"n_points": len(M), "M_min_MeV": float(M.min()), "M_max_MeV": float(M.max()), "median_syst_over_stat": float(np.median(Ey / Es))}
def fit(pred, y, s):
    w = 1 / s**2; a = np.sum(y * pred * w) / np.sum(pred**2 * w); return float(np.sum((y - a * pred)**2 * w))
base = lambda T: M**1.5 * np.exp(-M / T)
sel20 = (M >= 225) & (M <= 950); sel23 = np.ones(len(M), bool)
res = {}
for tag, sel in (("20bins_225_950", sel20), ("all_bins", sel23)):
    for etag, E in (("stat+syst", Et), ("stat_only", Es)):
        Ts = np.linspace(50, 110, 601)
        c = [fit(base(T)[sel], Y[sel], E[sel]) for T in Ts]
        res[f"{tag}|{etag}"] = {"n": int(sel.sum()), "chi2_T=71.8_fixed": fit(base(71.8)[sel], Y[sel], E[sel]),
                                "chi2_T_free": float(min(c)), "T_best_MeV": float(Ts[int(np.argmin(c))])}
out["structureless_boltzmann_M^1.5_exp(-M/T)"] = res
r = json.load(open("reruns/nvg_frontier91_hades_hepdata_acceptance_chi2_audit_results.json"))
def grab(o, path=""):
    hits = {}
    if isinstance(o, dict):
        if "chi2" in o and "dof" in o: hits[path] = {"chi2": o["chi2"], "dof": o["dof"]}
        for k, v in o.items(): hits.update(grab(v, path + "/" + k))
    return hits
out["f91_rerun_chi2"] = grab(r)
acc = [v for k, v in r.items() if "accept" in k.lower()]
out["f91_gate_names"] = list(r.get("gates", {}).keys())
json.dump(out, open("c34_hades_own.json", "w"), indent=1)
for k, v in out["files"].items(): print(k, v["bytes"], v["doi"], v["n_rows"], v["error_labels"])
print("f91 loads:", out["loaded_by_f91"]); print("f92 loads:", out["loaded_by_f92"]); print("f91 network:", out["f91_network_calls"])
print(out["fig3"]); 
for k, v in res.items(): print(k, {a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()})
for k, v in out["f91_rerun_chi2"].items(): print(k, round(v["chi2"], 2), v["dof"])
