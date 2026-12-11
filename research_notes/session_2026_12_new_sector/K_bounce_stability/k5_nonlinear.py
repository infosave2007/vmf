#!/usr/bin/env python3
"""K step 5: the nonlinear regime on the expanding side (after the bounce).

Control variable s = |A| x_b^(1/4) (amplitude at the bounce times the growth of the tilt mode during the expanding
quasi-de Sitter phase).  Cases are chosen so that the same s is reached with different (A, x_b): if the outcome
depends on s only, the extrapolation in x_b at fixed s is supported.  A = 1e-1 and 1e-3 are extra amplitudes
(flagged; the declared ones are 1e-2, 1e-5, 1e-8).  Every case: (Nc, rtol) = (128, 1e-11), (256, 1e-11), (128, 1e-13).
Analytic expectation (paper, before the runs): q = u/x reaches 0 on some shell at x = x_*; there
K2 ~ 9 eps^3 x y = 3 eps^3 x_*^2 with eps = 1/(1+u) of order one, so K ell^4 ~ 36 eps^6 x_*^4.
"""
import json
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import k_lib as kl

warnings.filterwarnings("ignore")
OUT = Path(__file__).with_suffix(".json")
SETTINGS = [(128, 1e-11), (256, 1e-11), (128, 1e-13)]
CASES = []
for A, xbs in ((1e-2, (1e8, 1e9, 1e10, 1e11, 1e12, 1e13)), (1e-1, (1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10)), (1e-3, (1e12, 1e14))):
    for xb in xbs:
        CASES.append(("P1", A, xb))
for prof in ("P2", "P3"):
    for A, xbs in ((1e-2, (1e10, 1e11, 1e12, 1e13)), (1e-1, (1e6, 1e7, 1e8, 1e9))):
        for xb in xbs:
            CASES.append((prof, A, xb))
for A, xbs in ((-1e-2, (1e10, 1e12)), (-1e-1, (1e6, 1e8))):
    for xb in xbs:
        CASES.append(("P1", A, xb))
        CASES.append(("P3", A, xb))
# expansion-type data: beta = 2 A a0^2 H0^2 (curvature perturbation of the closed universe)
for A, xb in ((-1e-2, 1e3), (-5e-3, 1e4), (-1e-5, 1e6), (-1e-5, 1e8), (-1e-8, 1e10), (-1e-8, 1e12), (-1e-6, 1e8), (-1e-7, 1e10),
              (1e-2, 1e4), (1e-2, 1e6), (1e-2, 1e8), (1e-5, 1e8), (1e-5, 1e10), (1e-8, 1e12)):
    CASES.append(("V1", A, xb))


def one(args):
    prof, A, xb, Nc, rtol = args
    bg = kl.background(xb)
    out = {"prof": prof, "A": A, "xb": xb, "Nc": Nc, "rtol": rtol, "s": abs(A) * xb ** 0.25}
    if prof == "V1":
        out["beta"] = 2 * A * bg["a0"] ** 2 * bg["H0"] ** 2
        out["s"] = abs(out["beta"]) * xb ** 0.25
    try:
        r = kl.evolve(xb, prof, A, Nc=Nc, rtol=rtol, t_wall=240, nsub=5)
        sm = kl.summarize(r)
        S = r["series"]
        t = np.array(S["t"]); K = np.array(S["Kmax"])
        i = int(np.argmax(K))
        tb = r["t_bounce"]
        out.update({k: sm[k] for k in ("status", "t_bounce", "t_end", "Kmax_window", "Kmax_pre_bounce", "Kmax_post_bounce", "contrast_at_bounce",
                                         "qdev_at_bounce", "qmin_window", "qmax_window", "umin_window", "Gam_sign_changes_max", "tail_max",
                                         "cM_max", "cP_max", "cH_max", "contrast_max_post", "eps_ratio_max")})
        out["contrast_end"] = sm.get("contrast_end") if sm["status"] == "done" else None
        out["K_peak"] = {"t_minus_tb": float(t[i] - tb) if tb else None, "chi": float(S["chi_K"][i]), "x": float(S["x_K"][i]), "u": float(S["u_K"][i]),
                         "K2": float(S["K2_K"][i]), "a_c": float(S["a_c"][i]), "tail_at_peak": float(S["tail"][i]), "cM_at_peak": float(S["cM"][i]),
                         "after_bounce": bool(tb is not None and t[i] > tb)}
        # first time K exceeds 100 and the state there
        j = np.where(K > 100)[0]
        if len(j):
            j = int(j[0])
            out["first_K_gt_100"] = {"t_minus_tb": float(t[j] - tb) if tb else None, "x_at_K": float(S["x_K"][j]), "u_at_K": float(S["u_K"][j]),
                                     "a_c": float(S["a_c"][j]), "tail": float(S["tail"][j]), "cM": float(S["cM"][j]),
                                     "efolds_after_bounce": float(np.log(S["a_c"][j] / sm["a_c_at_bounce"])) if tb and t[j] > tb else None,
                                     "after_bounce": bool(tb is not None and t[j] > tb)}
        # largest K reached while the run is still resolved (spectral tail < 1e-3 and mass constraint < 1e-3)
        ok = (np.array(S["tail"]) < 1e-3) & (np.array(S["cM"]) < 1e-3)
        first_bad = int(np.argmin(ok)) if not ok.all() else len(ok)
        out["Kmax_while_resolved"] = float(np.max(K[:first_bad])) if first_bad > 0 else None
        out["resolved_until_t"] = float(t[first_bad - 1]) if first_bad > 0 else None
        out["resolved_to_the_end"] = bool(ok.all())
    except Exception as ex:      # noqa
        out["status"] = f"exception {ex}"
    return out


if __name__ == "__main__":
    jobs = [(p, A, xb, Nc, rt) for (p, A, xb) in CASES for (Nc, rt) in SETTINGS]
    with Pool(4) as pool:
        res = pool.map(one, jobs, chunksize=1)
    tab = {}
    for o in res:
        tab.setdefault(f"{o['prof']}|A={o['A']:g}|xb={o['xb']:g}", []).append(o)
    summary = []
    for key, runs in tab.items():
        K = np.array([r_.get("Kmax_window", np.nan) for r_ in runs], dtype=float)
        Kr = np.array([r_.get("Kmax_while_resolved") or np.nan for r_ in runs], dtype=float)
        ref = runs[1]
        row = {"case": key, "s": ref["s"], "beta": ref.get("beta"), "status": [r_["status"] for r_ in runs],
               "Kmax_window (128/256/128 tight)": K.tolist(),
               "Kmax_rel_spread": float((np.nanmax(K) - np.nanmin(K)) / np.nanmax(K)) if np.all(np.isfinite(K)) else None,
               "Kmax_while_resolved": Kr.tolist(), "resolved_to_the_end": [r_.get("resolved_to_the_end") for r_ in runs],
               "Kmax_pre_bounce": ref.get("Kmax_pre_bounce"), "K_peak": ref.get("K_peak"), "first_K_gt_100": ref.get("first_K_gt_100"),
               "qmin_window": ref.get("qmin_window"), "contrast_at_bounce": ref.get("contrast_at_bounce"), "contrast_end": ref.get("contrast_end"),
               "Gam_sign_changes_max": ref.get("Gam_sign_changes_max"), "tail_max": [r_.get("tail_max") for r_ in runs],
               "cM_max": [r_.get("cM_max") for r_ in runs]}
        kp = ref.get("K_peak")
        if kp and ref.get("Kmax_window", 0) > 100:
            eps = 1 / (1 + kp["u"])
            row["K/(36 eps^6 x^4) at the peak"] = ref["Kmax_window"] / (36 * eps ** 6 * kp["x"] ** 4)
            row["x_peak/s^4"] = kp["x"] / ref["s"] ** 4
        summary.append(row)
    OUT.write_text(json.dumps({"runs": tab, "summary": summary}, indent=1, default=float))
    for row in sorted(summary, key=lambda r_: (r_["case"].split("|")[0], r_["s"])):
        kp = row["K_peak"] or {}
        print("%-22s s=%-8.3g %s K=%.4g/%.4g/%.4g spread %s Kpre %.6g | peak: x %.3g u %.3g after_bounce %s | ratio %s x/s^4 %s | qmin %.3g gsc %s | resolved %s Kres %.3g/%.3g/%.3g" % (
            row["case"], row["s"], ",".join(s_[:6] for s_ in row["status"]), *row["Kmax_window (128/256/128 tight)"],
            ("%.1e" % row["Kmax_rel_spread"]) if row["Kmax_rel_spread"] is not None else "-", row["Kmax_pre_bounce"] or float("nan"),
            kp.get("x", float("nan")), kp.get("u", float("nan")), kp.get("after_bounce"),
            ("%.3f" % row["K/(36 eps^6 x^4) at the peak"]) if "K/(36 eps^6 x^4) at the peak" in row else "-",
            ("%.4f" % row["x_peak/s^4"]) if "x_peak/s^4" in row else "-",
            row["qmin_window"] or float("nan"), row["Gam_sign_changes_max"], row["resolved_to_the_end"], *[v if v == v else float("nan") for v in row["Kmax_while_resolved"]]))
