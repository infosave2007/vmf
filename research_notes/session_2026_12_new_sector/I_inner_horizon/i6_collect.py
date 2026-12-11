#!/usr/bin/env python3
"""I step 6: collect.  Growth-law fits of the two-flux runs, layer scaling, observer integrals, constraint levels -> summary.json"""
import json
from pathlib import Path
import numpy as np
from i_lib import *

H = Path(__file__).resolve().parent
S = {}
P_EXP = 12
# ---------------------------------------------------------------- dust
d4 = json.loads((H / "i4_dust_twoflux.json").read_text())
km3, kp3 = kappas(3 * MSUN)
dust = []
for run in d4["runs"]:
    fin = run["resolutions"][-1]
    med = run["resolutions"][-2]
    sm = fin["samples"]
    ks = sorted(int(k) for k in sm)
    tab = {k: {"K fine": sm[str(k)]["max K ell^4"], "K medium": med["samples"][str(k)]["max K ell^4"], "K coarse": run["resolutions"][0]["samples"][str(k)]["max K ell^4"],
               "u at max": sm[str(k)]["u at max K"], "min eps": sm[str(k)]["min eps"], "max psi": sm[str(k)]["max psi ell^2"],
               "Cuu": sm[str(k)]["max Cuu"], "Cvv": sm[str(k)]["max Cvv"]} for k in ks}
    rate = (np.log(sm["35"]["max K ell^4"]) - np.log(sm["20"]["max K ell^4"])) / 15
    kvm = 27.5
    pred = 4 - 2 * P_EXP / (km3 / kp3 + kvm)
    # layer scaling: peak K vs [Eu v_s^p / e^2]^2 for layers that peaked before the end
    lay = []
    for l in fin["layers"]:
        if l["kappa_minus (v - v_i) at peak"] < 45.5 and l["peak K ell^4 on this line"] > 1e3:
            vs = 1 + l["kappa_minus (v - v_i) at peak"] / (km3 / kp3)          # v_s/v_i
            est = (l["Eu(u)"] * vs ** P_EXP / l["e(u) = cumulative outgoing mass"] ** 2) ** 2
            lay.append({"u": l["u"], "e(u)": l["e(u) = cumulative outgoing mass"], "peak K": l["peak K ell^4 on this line"], "kv at peak": l["kappa_minus (v - v_i) at peak"],
                        "estimate [Eu (v_s/v_i)^p/e^2]^2": est, "log10 ratio peak/estimate": float(np.log10(l["peak K ell^4 on this line"] / est)),
                        "M/M0 at end": l["M/M0 at end"], "psi at end": l["psi ell^2 at end"], "K at end": l["K ell^4 at end"]})
    dust.append({"eta_in": run["eta_in"], "A_out": run["A_out"], "max K by kappa_minus (v - v_i)": tab,
                 "growth rate d ln K_max / d(kappa_minus v), kv 20..35": float(rate), "predicted 4 - 2p/(kappa_minus v)": float(pred),
                 "global max K ell^4 (finest)": fin["global max K ell^4"], "layers peaked": lay})
S["dust_3Msun"] = dust
# ---------------------------------------------------------------- scalar
d5 = json.loads((H / "i5_scalar.json").read_text())
sc = []
for run in d5["runs"]:
    ms = run["M_sun"]
    km, kp = kappas(ms * MSUN)
    rs = run["resolutions"]
    fin = rs[-1]
    sm = fin["samples"]
    ks = sorted(int(k) for k in sm)
    tab = {k: {"K by resolution (coarse -> fine)": [r["samples"][str(k)]["max K ell^4"] for r in rs], "Ric2 fine": sm[str(k)]["max R_mn R^mn ell^4"],
               "max |(grad phi)^2| fine": sm[str(k)]["max |(grad phi)^2|"], "max eps^2 |(grad phi)^2| fine": sm[str(k)]["max eps^2 |(grad phi)^2|"],
               "min eps": sm[str(k)]["min eps"], "max psi": sm[str(k)]["max psi ell^2"], "Cuu": sm[str(k)]["max Cuu"], "Cvv": sm[str(k)]["max Cvv"],
               "r mismatch": sm[str(k)]["max r mismatch"]} for k in ks}
    k1, k2 = (20, 35) if ms == 3.0 else (15, 25)
    rate = (np.log(sm[str(k2)]["max K ell^4"]) - np.log(sm[str(k1)]["max K ell^4"])) / (k2 - k1)
    pred = 4 - 2 * P_EXP / (km / kp + 0.5 * (k1 + k2))
    conv = run.get("convergence", {})
    cs = None
    if conv:
        oo = np.array([c["order [r, phi, M, psi, ln K]"] for key, c in conv.items() if int(key.split("kv=")[1]) <= 35])
        oo_all = np.array([c["order [r, phi, M, psi, ln K]"] for c in conv.values()])
        cs = {"median order, kv <= 35 [r, phi, M, psi, ln K]": [float(x) for x in np.nanmedian(oo, axis=0)],
              "fraction of (point, variable) with order in [1.5, 2.5], kv <= 35": float(np.mean((oo > 1.5) & (oo < 2.5))),
              "median order, all points": [float(x) for x in np.nanmedian(oo_all, axis=0)],
              "max |medium - fine| of ln K at kv <= 35": float(max(c["|medium - fine|"][4] for key, c in conv.items() if int(key.split("kv=")[1]) <= 35)),
              "max |medium - fine| of psi at kv <= 35": float(max(c["|medium - fine|"][3] for key, c in conv.items() if int(key.split("kv=")[1]) <= 35)),
              "max |medium - fine| of ln K at kv = 40": float(max(c["|medium - fine|"][4] for key, c in conv.items() if int(key.split("kv=")[1]) == 40))}
    sc.append({"M_sun": ms, "a_in": run["a_in"], "a_out": run["a_out"], "kappa_minus*ell": km, "max K etc by kappa_minus (v - v_i)": tab,
               "growth rate d ln K_max / d(kappa_minus v), kv %d..%d" % (k1, k2): float(rate), "predicted 4 - 2p/(kappa_minus v)": float(pred),
               "global max K ell^4 by resolution": [r["global max K ell^4"] for r in rs], "global max psi ell^2 by resolution": [r["global max psi ell^2"] for r in rs],
               "global min eps by resolution": [r["global min eps"] for r in rs], "return codes (0 = ok, else NaN at that v-step)": [r["rc"] for r in rs],
               "convergence": cs,
               "observer lines (finest)": [{k: l[k] for k in ("u", "peak K ell^4", "kv at peak K", "peak |K2| ell^2", "M/M0 at end", "psi ell^2 at end", "max psi ell^2 on line", "K ell^4 at end",
                                                               "affine length to the last point", "affine length gained over the last 10 e-folds", "max |Int K2 dlam|", "radial second integral",
                                                               "angular Int R_ll dlam", "angular second integral", "max R_ll", "max T_ll", "fluence Int T_ll dlam", "fluence gained over the last 10 e-folds")}
                                           for l in fin["layers"]]})
S["scalar"] = sc
S["units"] = "ell = 2.2017 km; K in 1/ell^4; kappa_minus v in e-folds of the inner-horizon blueshift (15.75 us for 3 Msun, 8.65 us for 10 Msun); phi = sqrt(4 pi G) phi"
S["constraint_check_dust"] = json.loads((H / "i4b_constraint_check.json").read_text())
S["trusted_domain"] = {"3 Msun scalar": "all 35 (line, time) points converge up to kv = 40 (|ln K_medium - ln K_fine| <= 0.05, <= 0.008 for kv <= 35); max K sits at u ~ 0.10 up to kv = 35; later it moves to u < 0.08 where the truncation error (fake outgoing flux) is not negligible",
                       "10 Msun scalar": "converged for kv <= 30 on all lines; NOT converged at kv >= 35 (coarsest run produces NaN at v-step 5090); max K sits at u ~ 0.09-0.10 up to kv = 25",
                       "dust 3 Msun": "integrated uu-constraint: median error 1e-4 (kv <= 38), 2e-2 at kv = 44, second order; zone u <= 0.05 is dominated by the fake flux for kv >= 25"}
S["verdict"] = {"C10": "FAIL",
                "reason": "With two smooth crossing fluxes the Kretschmann scalar is not bounded by O(100)/ell^4: in the zone where the outgoing flux has not yet saturated, "
                          "K ell^4 ~ 4 [16 ell^2 eps^3 e^{-4 sigma} T_uu T_vv]^2 grows like exp(4 kappa_minus v) v^(-2p); measured d ln K_max/d(kappa_minus v) = 3.07-3.43 "
                          "against 4 - 2p/(kappa_minus v) = 3.25-3.44. K_max ell^4 reaches 6.7e28 (3 Msun, 35 e-folds) and 1.5e23 (10 Msun, 25 e-folds) in converged runs.",
                "what_is_bounded": "psi ell^2 < 1 in all converged runs (max 0.9994); the region behind two THIN shells or behind a thin outgoing shell (Ori model) has K ell^4 < 24",
                "flags": {"F1 mass function": "diverges: linear in v behind a thin shell, dM_2/dv -> kappa_minus r_minus^5/(2 |1 - r_minus^2|) (exponential until u ~ 1)",
                          "F2 matter energy": "T_ll and the fluence grow without bound (fluence = mass function)",
                          "F3 frame curvature": "radial tidal impulse Int K2 d lam finite on each ray (2.5 - 360 /ell in the runs), second integrals finite; Ori model: R_v2v2 ~ v^(p-2), integrable",
                          "F4 derivative invariants": "not computed separately",
                          "F5 psi ell^2 through 1": "no (pole of h is reached only for M = infinity)",
                          "F6 extension": "C^0 only; fluence infinite, M = infinity on the Cauchy horizon, extension not determined by the equations"}}
(H / "summary.json").write_text(json.dumps(S, indent=1))
# compact print
for d in dust:
    print("DUST", d["eta_in"], d["A_out"], "rate %.3f pred %.3f" % (d["growth rate d ln K_max / d(kappa_minus v), kv 20..35"], d["predicted 4 - 2p/(kappa_minus v)"]),
          "Cuu/Cvv max", max(v["Cuu"] for v in d["max K by kappa_minus (v - v_i)"].values()), max(v["Cvv"] for v in d["max K by kappa_minus (v - v_i)"].values()),
          "max psi", max(v["max psi"] for v in d["max K by kappa_minus (v - v_i)"].values()))
    print("   layers:", [(l["u"], "%.2g" % l["peak K"], l["kv at peak"], round(l["log10 ratio peak/estimate"], 2), "Kend %.3g" % l["K at end"], "psi %.4f" % l["psi at end"]) for l in d["layers peaked"]])
for s in sc:
    key = [k for k in s if k.startswith("growth rate")][0]
    t = s["max K etc by kappa_minus (v - v_i)"]
    print("SCALAR", s["M_sun"], s["a_in"], s["a_out"], "rate %.3f pred %.3f" % (s[key], s["predicted 4 - 2p/(kappa_minus v)"]), "rc", s["return codes (0 = ok, else NaN at that v-step)"],
          "maxpsi", ["%.5f" % x for x in s["global max psi ell^2 by resolution"]], "Cuu", "%.2g" % max(v["Cuu"] for v in t.values()), "Cvv", "%.2g" % max(v["Cvv"] for v in t.values()),
          "rmis %.2g" % max(v["r mismatch"] for v in t.values()))
    print("   gradphi2 / eps2gradphi2 / Ric2 at kv:", {k: ("%.2g" % v["max |(grad phi)^2| fine"], "%.2g" % v["max eps^2 |(grad phi)^2| fine"], "%.2g" % v["Ric2 fine"]) for k, v in t.items() if k in (10, 20, 30, 40)})
    if s["convergence"]:
        print("   conv:", {k: (np.round(v, 2).tolist() if isinstance(v, list) else round(v, 4)) for k, v in s["convergence"].items()})
    print("   obs:", [(l["u"], "dlam10 %.1e" % l["affine length gained over the last 10 e-folds"], "flu10 %.2g" % l["fluence gained over the last 10 e-folds"], "pkK2 %.2g" % l["peak |K2| ell^2"], "maxRll %.2g" % l["max R_ll"], "I2a %.3g" % l["angular second integral"]) for l in s["observer lines (finest)"]])
