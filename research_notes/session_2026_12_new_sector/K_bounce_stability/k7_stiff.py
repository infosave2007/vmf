#!/usr/bin/env python3
"""K step 7 (supplementary, declared as optional): stiff fluid p = rho, equivalent in spherical symmetry to a
massless scalar field with timelike gradient; its perturbations propagate on the light cone (null fluxes).
Bounce condition x_b > 2; e-folds from x = 1 to the bounce = (1/6) ln x_b; lapse N = (C/x)^(1/2).
Analytic local law: d ln|q-1|/d ln a = 3x/(1+x) (k1_derive.py), i.e. growth ~ a^3 = x_b^(1/2) after the bounce.
Does not enter the verdict unless it contradicts the primary outcome.
"""
import json
import warnings
from pathlib import Path

import numpy as np

import k_lib as kl

warnings.filterwarnings("ignore")
OUT = Path(__file__).with_suffix(".json")
W = 1.0
res = {"homogeneous": [], "perturbed": []}
for xb in (10.0, 1e2, 1e4, 1e6):
    bg = kl.background(xb, W)
    r = kl.evolve(xb, "H0", 0.0, Nc=8, rtol=1e-12, w=W, max_step=0.002 * bg["a0"] ** -2 if False else 0.01 / bg["a0"] ** 2)
    s = kl.summarize(r)
    Kex = 12 * ((xb * (xb - 2) / (1 + xb) ** 2) ** 2 + (xb / (1 + xb)) ** 2)
    res["homogeneous"].append({"x_b": xb, "status": s["status"], "a_b_num": s["a_c_at_bounce"], "a_b_exact": bg["ab"], "x_b_num": s["x_c_at_bounce"],
                               "K_at_bounce": s["K_at_bounce"], "K_exact": Kex, "Kmax_window": s["Kmax_window"]})
    print("hom w=1 x_b=%g %s a_b %.10f (exact %.10f) x_b num %.8g K_b %.8f (exact %.8f) Kmax %.6f" % (xb, s["status"], s["a_c_at_bounce"], bg["ab"], s["x_c_at_bounce"], s["K_at_bounce"], Kex, s["Kmax_window"]))
for prof in ("P1", "P2"):
    for xb in (10.0, 1e2, 1e3, 1e4, 1e6):
        for A in (1e-2, 1e-5, -1e-2):
            row = {"prof": prof, "x_b": xb, "A": A, "efolds": np.log(xb) / 6, "A_x_b^(1/2)": abs(A) * xb ** 0.5, "runs": []}
            bg = kl.background(xb, W)
            for Nc, rtol in ((64, 1e-11), (128, 1e-11), (64, 1e-13)):
                r = kl.evolve(xb, prof, A, Nc=Nc, rtol=rtol, w=W, max_step=0.01 / bg["a0"] ** 2, t_wall=120)
                s = kl.summarize(r)
                row["runs"].append({"Nc": Nc, "rtol": rtol, "status": s["status"], "Kmax_window": s["Kmax_window"], "Kmax_pre_bounce": s["Kmax_pre_bounce"],
                                    "contrast_at_bounce": s["contrast_at_bounce"], "qdev_at_bounce": s["qdev_at_bounce"],
                                    "contrast_end": s.get("contrast_end") if s["status"] == "done" else None,
                                    "qdev_end": s.get("qdev_end") if s["status"] == "done" else None, "qmin_window": s["qmin_window"],
                                    "cM": s["cM_max"], "cP": s["cP_max"]})
            res["perturbed"].append(row)
            a = row["runs"]
            print("w=1 %s x_b=%-6g A=%-6g  %s  K %.6g/%.6g/%.6g  Kpre %.6g  contrast_b %.4g  qdev_b %.4g  qdev_end %s  qmin %.3g  cM %.1e" % (
                prof, xb, A, ",".join(x_["status"][:6] for x_ in a), a[0]["Kmax_window"], a[1]["Kmax_window"], a[2]["Kmax_window"], a[1]["Kmax_pre_bounce"],
                a[1]["contrast_at_bounce"] or float("nan"), a[1]["qdev_at_bounce"] or float("nan"), a[1]["qdev_end"], a[1]["qmin_window"], a[1]["cM"]))
OUT.write_text(json.dumps(res, indent=1, default=float))
