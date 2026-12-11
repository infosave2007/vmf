#!/usr/bin/env python3
"""K step 2: validation of the evolution code on the exact homogeneous closed radiation solution of GH.

Exact (task H): ell^2 H^2 = x/(1+x) - ell^2/a^2, x a^4 = C = (1+x_b)^2/x_b, bounce at a_b = ell sqrt((1+x_b)/x_b),
ell^4 K = 12[(addot/a)^2 + psi^2] with ell^2 addot/a = x(x-1)/(1+x)^2, ell^2 psi = x/(1+x); K < 24.
Independent check of the dynamics: conformal time from x = 1 to the bounce by quadrature of the Friedmann equation.
Convergence: tolerance 1e-9, 1e-11, 1e-13; max step 0.01 and 0.005; Nc = 8 and 32.
"""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad

import k_lib as kl

ELL_KM = 2.2017
OUT = Path(__file__).with_suffix(".json")
res = {"rows": []}


def Kexact(x):
    add = x * (x - 1) / (1 + x) ** 2
    return 12 * (add ** 2 + (x / (1 + x)) ** 2)


def eta_bounce_quad(xb):
    bg = kl.background(xb)
    C, ab, a0 = bg["C"], bg["ab"], bg["a0"]
    # eta = int_{ab}^{a0} da/(a^2 H);  a = ab + z^2 removes the square-root singularity at the bounce
    def f(z):
        a = ab + z * z
        x = C / a ** 4
        H2 = x / (1 + x) - 1 / a ** 2
        return 2 * z / (a * a * np.sqrt(max(H2, 1e-300)))
    val, err = quad(f, 0.0, np.sqrt(a0 - ab), epsabs=1e-13, epsrel=1e-13, limit=400)
    return val, err


for xb in (10.0, 1e2, 1e3, 1e4, 1e6, 1e8, 1e10, 1e12):
    bg = kl.background(xb)
    eta_q, eta_err = eta_bounce_quad(xb)
    xs = np.logspace(0, np.log10(xb), 4001)
    Ksup_exact = float(np.max(Kexact(xs)))
    row = {"x_b": xb, "a_b_exact": bg["ab"], "a_b_exact_km": bg["ab"] * ELL_KM, "efolds_exact": 0.25 * np.log(xb),
           "K_at_bounce_exact": float(Kexact(xb)), "K_sup_window_exact": Ksup_exact,
           "eta_bounce_quadrature": eta_q, "runs": []}
    for (Nc, rtol, ms) in ((8, 1e-9, 0.01), (8, 1e-11, 0.01), (8, 1e-13, 0.01), (8, 1e-11, 0.005), (32, 1e-11, 0.01)):
        r = kl.evolve(xb, "H0", 0.0, Nc=Nc, rtol=rtol, max_step=ms)
        s = kl.summarize(r)
        row["runs"].append({
            "Nc": Nc, "rtol": rtol, "max_step": ms, "status": s["status"], "nstep": s["nstep"],
            "a_b": s["a_c_at_bounce"], "a_b_km": s["a_c_at_bounce"] * ELL_KM, "a_b_rel_err": s["a_c_at_bounce"] / bg["ab"] - 1,
            "x_b_num": s["x_c_at_bounce"], "x_b_rel_err": s["x_c_at_bounce"] / xb - 1,
            "K_at_bounce": s["K_at_bounce"], "K_at_bounce_err": s["K_at_bounce"] - float(Kexact(xb)),
            "Kmax_window": s["Kmax_window"], "Kmax_minus_exact_sup": s["Kmax_window"] - Ksup_exact,
            "eta_bounce": s["t_bounce"], "eta_bounce_err": s["t_bounce"] - eta_q,
            "eta_end": s["t_end"], "eta_end_minus_2eta_b": s["t_end"] - 2 * s["t_bounce"],
            "x_end": r["end"]["xmax"], "inhomogeneity_generated": s["contrast_max_post"],
            "cM": s["cM_max"], "cP": s["cP_max"], "cH": s["cH_max"]})
    ref = row["runs"][2]
    row["convergence"] = {
        "a_b: |rtol 1e-9 - 1e-13|, |1e-11 - 1e-13|": [abs(row["runs"][0]["a_b"] - ref["a_b"]), abs(row["runs"][1]["a_b"] - ref["a_b"])],
        "x_b/x_b_exact: same": [abs(row["runs"][0]["x_b_num"] - ref["x_b_num"]) / xb, abs(row["runs"][1]["x_b_num"] - ref["x_b_num"]) / xb],
        "eta_b: same": [abs(row["runs"][0]["eta_bounce"] - ref["eta_bounce"]), abs(row["runs"][1]["eta_bounce"] - ref["eta_bounce"])],
        "Kmax: same": [abs(row["runs"][0]["Kmax_window"] - ref["Kmax_window"]), abs(row["runs"][1]["Kmax_window"] - ref["Kmax_window"])],
    }
    res["rows"].append(row)
    print(f"x_b={xb:g}: a_b exact {bg['ab']:.12f}  num {ref['a_b']:.12f}  rel err {ref['a_b_rel_err']:.2e} | x_b num/exact-1 {ref['x_b_rel_err']:.2e}"
          f" | K_b {ref['K_at_bounce']:.10f} (exact {Kexact(xb):.10f}) | Kmax {ref['Kmax_window']:.10f} (sup exact {Ksup_exact:.10f})"
          f" | eta_b {ref['eta_bounce']:.10f} (quad {eta_q:.10f}) | time symmetry {ref['eta_end_minus_2eta_b']:.1e} | cH {ref['cH']:.1e}")
res["all_K_below_24"] = bool(all(r_["Kmax_window"] < 24 + 1e-9 for row in res["rows"] for r_ in row["runs"]))
res["max_rel_err_a_b"] = max(abs(r_["a_b_rel_err"]) for row in res["rows"] for r_ in row["runs"])
res["max_rel_err_x_b"] = max(abs(r_["x_b_rel_err"]) for row in res["rows"] for r_ in row["runs"])
res["max_err_eta_b"] = max(abs(r_["eta_bounce_err"]) for row in res["rows"] for r_ in row["runs"])
OUT.write_text(json.dumps(res, indent=1))
print({k: v for k, v in res.items() if k != "rows"})
