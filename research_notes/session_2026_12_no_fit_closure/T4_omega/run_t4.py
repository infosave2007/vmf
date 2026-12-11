#!/usr/bin/env python3
"""T4 runner: dip curves D(x), beta-pressure diagnostics, joint test (repository producer, unchanged) for R0, R2, R3,
R1 (reported), the TW99 host (validation) and the round-3 target point a = -0.04 (validation of the pipeline)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t4_core as T  # noqa: E402

JL, FB, HC3 = T.JL, T.JL.FB, T.HC3
XS = (1.0, 1.5, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 5.0, 6.0)
ENVELOPE = {2.0: (0.378, 1.133), 2.8: (0.581, 1.742), 4.0: (0.364, 1.092)}


def compact(res):
    lk = (res.get("likelihood") or {}).get("primary_rotation") or {}
    st = res.get("stars") or {}
    so = res.get("spin_orbit") or {}
    jv = res.get("joint_verdict") or {}
    return {"status": res.get("status"), "M_max": st.get("M_max"), "R_eq_144": (lk.get("predictions") or {}).get("R144"),
            "chi2": lk.get("chi2"), "nu": lk.get("nu"), "p_chi2_nu": lk.get("p_chi2_nu"), "max_abs_z_PIT": lk.get("max_abs_z_PIT"),
            "z_PIT": lk.get("z_PIT"), "passes_S": lk.get("passes_S"), "predictions": lk.get("predictions"),
            "split_16O_1p": so.get("split_16O_1p_LDA_MeV"), "passes_O": so.get("passes_O"),
            "crust_match": res.get("crust_match"), "joint_verdict": jv, "ground_state": res.get("ground_state"), "wall_s": res.get("wall_s")}


def eval_host_like(model, label, n0_label):
    sat = model.saturation()
    tab = model.build_table(0.1, 12.0, 250)
    Sg, Vg = model.snm_fields(JL.N_GRID)
    res = JL.evaluate_table(tab["n_fm3"], tab["eps"], tab["P_cons"], S2_0p10=sat["S2_0p10"], EPNM_0p10=sat["EPNM_0p10"],
                            fields=(JL.N_GRID, Sg, Vg), n0_fm3=sat["n0"], rotation=True, vacuum_applicable=False, label=label)
    gs = None
    if res.get("status") == "ok":
        nc = res["stars"]["n_c_Mmax_fm3"]
        dens = np.logspace(math.log10(0.02 * sat["n0"]), math.log10(nc), 60)
        pts = [(float(x), 0.5, "snm") for x in dens] + [(float(x), model.beta_point(float(x))["y_p"], "beta") for x in dens[::2]]
        gs = model.ground_state_2d(pts) if hasattr(model, "ground_state_2d") else model.ground_state(pts, sat["EA"])
        res["ground_state"] = gs
        res["joint_verdict"] = JL.joint_verdict(res, bool(gs["valid"]), None, vacuum_applicable=False)
    out = compact(res)
    out["saturation"] = sat
    out["max_gibbs_rel"] = float(np.max(np.abs(tab["gibbs_rel"])))
    return out, tab


def eval_bare(model):
    model.n0 = 0.16
    n10 = 0.10 * HC3
    S2 = model.esym(0.10)
    EPNM = model.E_PNM(0.10)
    tab = model.build_table(0.1, 12.0, 250)
    Sg, Vg = model.snm_fields(JL.N_GRID)
    res = JL.evaluate_table(tab["n_fm3"], tab["eps"], tab["P_cons"], S2_0p10=S2, EPNM_0p10=EPNM, fields=(JL.N_GRID, Sg, Vg),
                            n0_fm3=0.16, rotation=True, vacuum_ok=True, vacuum_applicable=True, label="R0_bare_action")
    if res.get("status") == "ok":
        nc = res["stars"]["n_c_Mmax_fm3"]
        dens = np.logspace(math.log10(0.02 * 0.16), math.log10(nc), 60)
        pts = [(float(x), 0.5, "snm") for x in dens] + [(float(x), model.beta_point(float(x))["y_p"], "beta") for x in dens[::2]]
        gs = model.ground_state_1d(pts)
        res["ground_state"] = gs
        res["joint_verdict"] = JL.joint_verdict(res, bool(gs["valid"]), True, vacuum_applicable=True)
    out = compact(res)
    out["nuclear"] = {"S2_0p10": S2, "EPNM_0p10": EPNM, "E_over_A_at_0p16": model.EA(0.16), "P_snm_0p16": model.P_snm(0.16),
                      "saturates": False}
    out["max_gibbs_rel"] = float(np.max(np.abs(tab["gibbs_rel"])))
    return out, tab


def r1_dips():
    out = {}
    for name, p in JL.NVG_MEMBERS.items():
        sm = FB.scalar_model(p, p["scalar"])
        jet = sm["jet"]
        iso = FB.isovector(jet, p["J"], p["L"], p["form"])
        Mt = JL.Matter(jet, iso)
        n0 = jet["n0_nat"]
        y1 = Mt.fixed_delta(n0, 0.0)["y"]
        row = {}
        for x in XS:
            y = Mt.fixed_delta(n0 * x, 0.0)["y"]
            row[str(x)] = {"y": y, "D_percent": 100.0 * (1.0 - y1 / y), "strength_ratio_vs_n0": (y1 / y) ** 2}
        out[name] = row
    return out


def pbeta(model, n_fm3):
    return model.beta_point(n_fm3)["P_cons"]


def dip_pass(d):
    if d is None:
        return None
    pos = all(d[str(x)]["D_percent"] > 0 for x in XS if 2.0 <= x <= 4.0)
    inside = {str(x): bool(lo <= d[str(x)]["D_percent"] <= hi) for x, (lo, hi) in ENVELOPE.items()}
    return {"positive_on_2_4": pos, "inside_envelope": inside, "PASS_dip": bool(pos and all(inside.values()))}


def main():
    t0 = time.time()
    R = {"task": "T4_omega", "declared": "declared.json (written before any number below)"}
    host = T.TW99W("host")
    models = {"R2": T.TW99W("R2"), "R3": T.TW99W("R3"), "TGT_a-0.04": T.TW99W("tgt", tgt=(-0.04, 0.6, 0.0))}
    bare = T.BareNVG()
    bare.n0 = 0.16
    n0h = host.saturation()["n0"]

    # ---- dip curves
    dips = {"R0": T.dip_curve(bare, XS, 0.16), "R2": T.dip_curve(models["R2"], XS, n0h), "R3": T.dip_curve(models["R3"], XS, n0h)}
    # target family D(x) = 1 - h(x)
    tg = {}
    for a in (-0.02, -0.04, -0.06):
        tg[str(a)] = {str(x): 100.0 * (-a * max(x - 1, 0) ** 3 * math.exp(-max(x - 1, 0) / 0.6)) for x in XS}
    R["dip_curves_snm"] = dips
    R["dip_target_family_percent"] = tg
    R["dip_R1_forward_chain"] = r1_dips()
    R["dip_criterion"] = {k: dip_pass(v) for k, v in dips.items()}
    print("dips done", time.time() - t0, flush=True)

    # ---- beta pressure diagnostics vs host at the same n (x = n / n0_host)
    diag = {}
    for lab, m in list(models.items()):
        row = {}
        for x in (1.5, 2.0, 3.0, 4.0):
            ph, pm = pbeta(host, x * n0h), pbeta(m, x * n0h)
            row[str(x)] = {"P_host": ph, "P_model": pm, "dP_rel_percent": 100 * (pm / ph - 1)}
        diag[lab] = row
    R["beta_pressure_vs_host"] = diag
    R["thermo_check_max_rel"] = {"R0": T.thermo_check(bare), "R2": T.thermo_check(models["R2"], n0=n0h),
                                 "R3": T.thermo_check(models["R3"], n0=n0h), "R3_delta0.6": T.thermo_check(models["R3"], n0=n0h, delta=0.6)}
    print("diag done", time.time() - t0, flush=True)

    # ---- joint tests
    J = {}
    J["TW99_host_validation"], _ = eval_host_like(host, "TW99_host", n0h)
    print("host", J["TW99_host_validation"]["chi2"], time.time() - t0, flush=True)
    for lab, m in models.items():
        J[lab], _ = eval_host_like(m, lab, n0h)
        print(lab, J[lab]["chi2"], J[lab]["max_abs_z_PIT"], time.time() - t0, flush=True)
    J["R0"], _ = eval_bare(bare)
    print("R0", J["R0"]["status"], J["R0"].get("chi2"), time.time() - t0, flush=True)
    for name in JL.NVG_MEMBERS:
        J["R1_" + name] = compact(JL.evaluate_nvg(name))
        print(name, J["R1_" + name]["chi2"], time.time() - t0, flush=True)
    R["joint"] = J
    R["PASS_joint"] = {k: J[k].get("passes_S") for k in ("R0", "R2", "R3")}
    R["wall_s"] = time.time() - t0
    (HERE / "t4_results_main.json").write_text(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("written", R["wall_s"])


if __name__ == "__main__":
    main()
