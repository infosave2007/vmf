#!/usr/bin/env python3
"""Task J: compare the numerically extracted G_T, F_T of action A (j4) with the closed forms
G_T = h'(H^2), F_T = h' + 2 Hdot h''  (h = psi/(1-psi) - psi^2, ell = 1).  These are the formulas of the
scalar-tensor realisation of round 3 (there with an overall factor 2)."""
import json
import mpmath as mp
mp.mp.dps = 30
j4 = json.load(open("j4_tensor_A.json"))
out = {}
worst = 0
for x, r in j4["radiation_scan"].items():
    y = mp.mpf(r["ell^2*H^2"]); Hd = mp.mpf(r["ell^2*Hdot"])
    hp = 1 / (1 - y) ** 2 - 2 * y
    hpp = 2 / (1 - y) ** 3 - 2
    GT, FT = mp.mpf(r["G_T"]), mp.mpf(r["F_T"])
    dG = abs(GT - hp) / abs(hp)
    dF = abs(FT - (hp + 2 * Hd * hpp)) / max(abs(FT), mp.mpf("1e-3"))
    out[x] = {"G_T": r["G_T"], "h'": mp.nstr(hp, 10), "F_T": r["F_T"], "h'+2*Hdot*h''": mp.nstr(hp + 2 * Hd * hpp, 10),
              "rel_dev_G": mp.nstr(dG, 3), "rel_dev_F": mp.nstr(dF, 3)}
    worst = max(worst, dG, dF)
    print(x, out[x])
res = {"script": "j7_formula_check.py", "table": out, "worst_rel_dev": mp.nstr(worst, 3),
       "note": "inputs are the 10-digit values printed in j4_tensor_A.json, so agreement is limited to ~1e-9",
       "consequence_if_the_same_formula_held_for_GH_with_psi^2": "c_T^2 = 1 - 4 h h''/h'^2 = (1 - 7x)/(1 + x) on radiation, negative for x > 1/7 (same as the scalar realisation); NOT computed for a 4D metric action, because the only action with the psi^2 term has no quadratic form"}
json.dump(res, open("j7_formula_check.json", "w"), indent=1)
print("worst", res["worst_rel_dev"])
