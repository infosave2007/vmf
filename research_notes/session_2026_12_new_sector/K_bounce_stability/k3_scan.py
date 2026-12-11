#!/usr/bin/env python3
"""K step 3: scan of perturbed closed universes through the bounce (radiation fluid, comoving gauge).

Declared set: x_b = 10, 1e2, 1e3, 1e4 (required) and 1e6, 1e8, 1e10, 1e12 (larger); A = 1e-2, 1e-5, 1e-8;
profiles P1, P2, P3 (density type) and V1 (expansion type).  Added after the declaration and flagged as such:
the opposite sign of A (the declaration lists positive A only).
Every case is run at three settings: (Nc, rtol) = (64, 1e-11), (128, 1e-11), (64, 1e-13).
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import k_lib as kl

OUT = Path(__file__).with_suffix(".json")
XB = [10.0, 1e2, 1e3, 1e4, 1e6, 1e8, 1e10, 1e12]
AMP = [1e-2, 1e-5, 1e-8]
PROF = ["P1", "P2", "P3", "V1"]
SETTINGS = [(64, 1e-11), (128, 1e-11), (64, 1e-13)]
KEYS = ["Kmax_window", "Kmax_pre_bounce", "contrast_at_bounce", "contrast_end", "qdev_at_bounce", "qdev_end", "x_c_at_bounce"]


def one(args):
    xb, prof, A, Nc, rtol = args
    bg = kl.background(xb)
    if prof == "V1":
        beta = 2 * A * bg["a0"] ** 2 * bg["H0"] ** 2
        if beta <= -1:
            return {"xb": xb, "prof": prof, "A": A, "Nc": Nc, "rtol": rtol, "status": "no_data (beta <= -1)", "beta": beta}
    try:
        r = kl.evolve(xb, prof, A, Nc=Nc, rtol=rtol, t_wall=90)
        s = kl.summarize(r)
        S = r["series"]
        i = int(np.argmax(S["Kmax"]))
        s["K_peak"] = {"t_minus_tb": float(S["t"][i] - (r["t_bounce"] or 0)), "chi": float(S["chi_K"][i]), "x": float(S["x_K"][i]), "u": float(S["u_K"][i])}
        s["end_xmin"] = r["end"]["xmin"]
        s["Lam_min_rel"] = float(np.min(S["Lam_min_rel"]))
    except Exception as ex:      # noqa
        s = {"xb": xb, "prof": prof, "A": A, "Nc": Nc, "rtol": rtol, "status": f"exception {ex}"}
    if prof == "V1":
        s["beta"] = 2 * A * bg["a0"] ** 2 * bg["H0"] ** 2
    s["A_x_b^(1/4)"] = abs(A) * xb ** 0.25
    return s


if __name__ == "__main__":
    cases = [(xb, p, sg * A, Nc, rt) for xb in XB for p in PROF for A in AMP for sg in (1, -1) for (Nc, rt) in SETTINGS]
    with Pool(4) as pool:
        out = pool.map(one, cases, chunksize=4)
    table = {}
    for s in out:
        key = f"xb={s['xb']:g}|{s['prof']}|A={s['A']:g}"
        table.setdefault(key, {})[f"Nc={s['Nc']},rtol={s['rtol']:g}"] = s
    conv = {}
    for key, d in table.items():
        ss = list(d.values())
        if not all(s_["status"] == "done" for s_ in ss):
            conv[key] = {"status": [s_["status"] for s_ in ss]}
            continue
        c = {}
        for k in KEYS:
            v = np.array([s_[k] for s_ in ss], dtype=float)
            c[k] = {"values": v.tolist(), "rel_spread": float((np.max(v) - np.min(v)) / (np.max(np.abs(v)) + 1e-300))}
        conv[key] = c
    OUT.write_text(json.dumps({"runs": table, "convergence": conv}, indent=1, default=float))
    # console digest
    for key, c in conv.items():
        if "status" in c:
            print(key, c["status"]); continue
        print(f"{key:28s} K {c['Kmax_window']['values'][1]:.6g} ({c['Kmax_window']['rel_spread']:.1e})  contrast b {c['contrast_at_bounce']['values'][1]:.4g} ({c['contrast_at_bounce']['rel_spread']:.1e})"
              f" end {c['contrast_end']['values'][1]:.4g} ({c['contrast_end']['rel_spread']:.1e})  qdev b {c['qdev_at_bounce']['values'][1]:.4g} end {c['qdev_end']['values'][1]:.4g} ({c['qdev_end']['rel_spread']:.1e})")
