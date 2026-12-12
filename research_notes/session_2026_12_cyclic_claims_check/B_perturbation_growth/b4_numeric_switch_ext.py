#!/usr/bin/env python3
"""EXTENSION of b4_numeric_switch.py: more x_b (1e6..1e12) and V1 amplitude chosen so that beta = 1e-5 (the first V1 runs with beta ~ 1e-9 were at round-off level for w_c = 10).
B4, scenario S1 tested directly (added after the declared runs; the pass/fail rule is unchanged):
contraction with a fluid p = w_c rho from x = 1 to the bounce, instantaneous conversion to radiation on the comoving
slice of the centre bounce (energy density continuous, pressure jumps), expansion with p = rho/3 back to x = 1.
The switch is a valid set of initial data: the three constraints (mass, momentum, Hamiltonian) do not contain the pressure.
Uses the unmodified copy of the task K library.  Profiles: P1 (density type) and V1 (expansion-rate / curvature type).
Control: w_c = 1/3 must reproduce the single-fluid run.
"""
import json, time, warnings
from pathlib import Path
import numpy as np
from scipy.integrate import DOP853
import k_lib_copy as kl

warnings.filterwarnings("ignore")
OUT = Path(__file__).with_suffix(".json")
WR = 1.0 / 3.0
res = {"runs": []}

def qdev_fine(mod, G, Y):
    a_ = mod.aux(Y)
    lnx, lnu = a_[5], a_[4]
    _, lnqf = G.fine(lnu - lnx)
    qf = np.exp(lnqf)
    _, lnxf = G.fine(lnx)
    return float(max(abs(qf.min() - 1), abs(qf.max() - 1))), float(np.ptp(np.exp(lnxf)) / np.mean(np.exp(lnxf)))

def run(wc, xb, prof, A, Nc, rtol=1e-12):
    t0 = time.time()
    r1 = kl.evolve(xb, prof, A, Nc=Nc, rtol=rtol, w=wc, max_step=0.01, t_wall=600)
    row = {"w_contraction": wc, "x_b": xb, "prof": prof, "A": A, "Nc": Nc, "stage1_status": r1["status"]}
    if r1["bounce"] is None:
        return row
    G, mod1 = r1["G"], r1["mod"]
    Yb = r1["bounce"]["Y"]
    S = r1["series"]
    q_init = max(abs(S["qmin"][0] - 1), abs(S["qmax"][0] - 1))
    qb, cb = qdev_fine(mod1, G, Yb)
    a1 = mod1.aux(Yb)
    b, lam, lnx = a1[0], a1[1], a1[5]
    # same-fluid end state for reference
    s1 = kl.summarize(r1)
    row.update({"efolds_contraction": r1["bg"]["efolds"], "qdev_initial": float(q_init), "qdev_at_bounce": qb, "contrast_at_bounce": cb,
                "G_pre": qb / q_init if q_init > 0 else None, "single_fluid_qdev_end": s1.get("qdev_end"), "x_centre_at_bounce": float(np.exp(lnx[0]))})
    if prof == "V1":
        row["beta"] = float(2 * A * r1["bg"]["a0"] ** 2 * r1["bg"]["H0"] ** 2)
    # ---- stage 2: radiation from the bounce slice
    bg2 = kl.background(xb, WR)
    lnft2 = lnx / (1 + WR) + lam + 2 * b
    mod2 = kl.Model(G, bg2, lnft2)
    sol = DOP853(mod2.rhs, 0.0, Yb.copy(), t_bound=np.inf, rtol=rtol, atol=rtol * 1e-2, max_step=0.01)
    status = "running"; n = 0; Kmax = 0.0; cM = 0.0; prev = Yb.copy()
    while True:
        try:
            sol.step()
        except Exception as ex:      # noqa
            status = f"exception: {ex}"; break
        n += 1
        if sol.status == "failed" or not np.all(np.isfinite(sol.y)):
            status = "solver_failed"; break
        d = mod2.diag(sol.y)
        Kmax = max(Kmax, d["Kmax"]); cM = max(cM, d["cM"])
        if d["Hr_min"] > 0 and d["xmax"] <= 1.0:
            dense = sol.dense_output(); ta, tb = sol.t_old, sol.t
            for _ in range(40):
                tm = 0.5 * (ta + tb)
                if mod2.diag(dense(tm))["xmax"] > 1.0:
                    ta = tm
                else:
                    tb = tm
            Yend = dense(tb); status = "done"; break
        if n > 400000 or time.time() - t0 > 900:
            status = "limit"; Yend = prev; break
        prev = sol.y.copy()
    if status != "done":
        Yend = prev
    qe, ce = qdev_fine(mod2, G, Yend)
    row.update({"stage2_status": status, "efolds_expansion": bg2["efolds"], "qdev_end": qe, "contrast_end": ce, "G_post": qe / qb, "G_total": qe / q_init if q_init > 0 else None,
                "Kmax_stage2": Kmax, "cM_stage2": cM, "x_b^(1/4)": xb ** 0.25, "qdev_end/(amp x_b^(1/4))": qe / (abs(row.get("beta", A)) * xb ** 0.25),
                "wall_s": round(time.time() - t0, 1)})
    return row

cases = []
import math
for xb in (1e6, 1e8, 1e10, 1e12):
    for wc in (WR, 1.0, 10.0):
        cases.append((wc, xb, "P1", 1e-6))
        _bg = kl.background(xb, wc); cases.append((wc, xb, "V1", 1e-5 / (2 * _bg["a0"] ** 2 * _bg["H0"] ** 2)))
for wc, xb, prof, A in cases:
    for Nc in (64, 128):
        try:
            row = run(wc, xb, prof, A, Nc)
        except Exception as ex:      # noqa
            row = {"w_contraction": wc, "x_b": xb, "prof": prof, "A": A, "Nc": Nc, "stage1_status": f"exception: {ex}"}
        res["runs"].append(row)
        print({k: (float("%.5g" % v) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float))
