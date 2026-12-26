#!/usr/bin/env python3
"""Applies the rule of BRIEF.md to the exact minima and collects the tables. Also H(z), D_M(z) shifts against LCDM."""
import json, math
from pathlib import Path

import numpy as np

import h1lib as H

HERE = Path(__file__).resolve().parent
rd = lambda n: json.loads((HERE / n).read_text())  # noqa: E731
F = rd("fits.json")["fits"]
g = {(f["model"], f["delta0"], f["data"]): f for f in F}
more = {(f["model"], f["delta0"], f["data"]): f for f in rd("fits_more.json")["fits"] if f["model"] != "profile"}
ph = rd("posthoc_delta.json")["fits"]
rows, rule = [], {}
for d in (0.3, 0.5, 1.0, 2.0):
    ok4, aic = [], []
    for c in H.COMBOS:
        L, a, b, q = g["lcdm", None, c], g["r1", d, c], g["free", d, c], more["quint", 0.3, c]
        rows.append({"delta0": d, "data": c, "chi2_LCDM": L["chi2"], "chi2_r1": a["chi2"], "chi2_free": b["chi2"], "chi2_no_screening": q["chi2"], "r1_minus_free": a["chi2"] - b["chi2"],
                     "r1_minus_LCDM": a["chi2"] - L["chi2"], "dAIC_r1_vs_LCDM": a["chi2"] - L["chi2"] + 2, "dAIC_free_vs_LCDM": b["chi2"] - L["chi2"] + 4,
                     "r1_minus_no_screening": a["chi2"] - q["chi2"]})
        ok4.append(a["chi2"] - b["chi2"] <= 4)
        aic.append(a["chi2"] + 2 < L["chi2"])
    rule[str(d)] = {"combinations_within_4": sum(ok4), "combinations_AIC_better_than_LCDM": sum(aic)}
verdict = "SUPPORTED" if any(v["combinations_within_4"] == 5 for v in rule.values()) else "TENSION" if any(v["combinations_AIC_better_than_LCDM"] >= 3 for v in rule.values()) else "REJECTED"


def shifts(f, d, L0):
    zs = np.array([0.5, 1.0, 1.5, 2.33, 3.0, 4.0])
    L = H.late(f["Omega_m"], f["h"], f["c_de"], 1.0, d, 1401)
    z = np.linspace(0, 4, 4001)
    Ha = 100 * f["h"] * np.sqrt(np.interp(-np.log1p(z), L["N"], L["x"]))
    om, h = L0["Omega_m"], L0["h"]
    ore = H.v8.OMEGA_R_H2 / h**2
    Hb = 100 * h * np.sqrt(om * (1 + z)**3 + ore * (1 + z)**4 + 1 - om - ore)
    cum = lambda e: np.concatenate([[0], np.cumsum(0.5 * (1 / e[1:] + 1 / e[:-1]) * np.diff(z))])  # noqa: E731
    i = (zs * 1000).round().astype(int)
    return {"z": zs.tolist(), "H_percent": (100 * (Ha / Hb - 1))[i].round(2).tolist(), "D_M_percent": (100 * (cum(Ha)[i] / cum(Hb)[i] - 1)).round(2).tolist(),
            "rho_de_over_today": (np.interp(-np.log1p(zs), L["N"], L["rho_de"]) / L["rho_de"][-1]).round(3).tolist()}


out = {"rule_verdict_H1": verdict, "rule": rule, "H1b_delta0_0.5": rule["0.5"], "rows": rows,
       "distances_vs_LCDM": {"delta0=0.3, r=1": {c: shifts(g["r1", 0.3, c], 0.3, g["lcdm", None, c]) for c in H.COMBOS},
                             "post hoc delta0, r=1": {f["data"]: shifts(f, f["delta0"], g["lcdm", None, f["data"]]) for f in ph}},
       "post_hoc": [{"data": f["data"], "delta0": f["delta0"], "chi2": f["chi2"], "minus_LCDM": f["chi2"] - g["lcdm", None, f["data"]]["chi2"],
                     "minus_no_screening": f["chi2"] - more["quint", 0.3, f["data"]]["chi2"], "dAIC_two_extra": f["chi2"] - g["lcdm", None, f["data"]]["chi2"] + 4} for f in ph],
       "post_hoc_delta0_0.1": [{"data": c, "r1_minus_free": more["r1", 0.1, c]["chi2"] - more["free", 0.1, c]["chi2"], "r1_minus_LCDM": more["r1", 0.1, c]["chi2"] - g["lcdm", None, c]["chi2"]} for c in H.COMBOS],
       "V9_control": {f"{f['model']} {f['delta0']} {f['data']}": round(f["minus_V9"], 3) for f in F if "minus_V9" in f}}
(HERE / "summary.json").write_text(json.dumps(out, indent=1))
print(verdict, rule)
for r in rows:
    print(r["delta0"], r["data"], {k: round(v, 2) for k, v in r.items() if isinstance(v, float) and k != "delta0"})
print(json.dumps(out["post_hoc"]), json.dumps(out["post_hoc_delta0_0.1"]))
print(json.dumps(out["distances_vs_LCDM"], indent=0)[:6000]); print(out["V9_control"])
