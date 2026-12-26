#!/usr/bin/env python3
"""F4: conversion of delta chi_0 into curvature by separate universes; ratio R=N'(today)/N'(radiation) and its origin."""
import json
import math

import numpy as np

from common import DNEFF, MAIN, PHASE, Q1, build, calibrate, deltaN, hbar, save  # sets the path to the project modules
import research_lqc_cuscuton_v6_full_cycle as v6
import research_lqc_cuscuton_v7_origin_structure as v7


def inflation(M, info):
    """e-folds with -Hdot/H^2<1 before the chi field starts to oscillate."""
    c = M.cycle(info["phase"], M.p.chi0, stop_H=info["H0"], dense=True)
    sol = c["segments"][0][1]
    N = np.arange(sol.t[0], sol.t[-1], 0.01)
    n = 0
    for q in N:
        rho, H, _, _, (v, w, F, W, _) = M.full_rates(q, sol.sol(q))
        if -M.Hdot(rho, v * v + F * w * w + 4 / 3 * sol.sol(q)[4] * math.exp(-4 * q)) / H**2 < 1:
            n += 0.01
        elif n > 0.3:
            break
    return n


def v7_reference():
    """The same numbers for the V7 source (d ln c_r) on the V4 benchmark."""
    ref = v6.reference_cycle()
    frz = []
    for s in (-0.1, 0.1):
        m = v7.Background(ref, s, 0.75 * s)
        y, _ = m.leave_bounce()
        y, _ = m.run(y, "density", lambda q, _b: q[5] - 40.0, 1)
        frz.append(y[0])
    d = (frz[1] - frz[0]) / 0.2
    return {"dphi_freeze_dlnc": d, "dphi_freeze_dzeta": d / 0.25, "analytic_-2sqrt6": -2 * math.sqrt(6)}


def main():
    out = {"V7": v7_reference(), "analytic": "component rho~a^-n ends kination: dphi_freeze/dzeta=-sqrt6 n/(6-n): n=3 -2.449, n=4 -4.899"}
    print(out["V7"])
    for var in "AC":
        for name in MAIN:
            M, info = build(name, var)
            d = deltaN(M, info)
            d["dN_today_dphi_freeze"] = (d["R_today"] - 1) / d["dphi_freeze_dzeta"]
            out[f"{var}:{name}"] = d
            print(var, name, d["R_today"], d["today"]["fNL"], d["radiation"]["fNL"], d["dN_today_dphi_freeze"], d["S_mr_over_zeta"], flush=True)
    out["C_dlnV_note"] = "R-1 for C is dominated by the residual shift of phi and by S"
    # step-size convergence of the derivatives
    M, info = build("pd_dovekie_d1", "A")
    out["step_check"] = {h: deltaN(M, info, ("radiation", "today"), h) for h in (0.02, 0.08)}
    # chi_0 scan, quadratic W
    out["A_scan_chi0"] = []
    for c0 in (0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.4):
        M, info = build("pd_dovekie_d1", "A", chi0=c0)
        d = deltaN(M, info, ("radiation", "today"), 0.02 if c0 > 1 else 0.04)
        r = {"chi0": c0, "m": M.p.m, "R_today": d["R_today"], "N1_radiation": d["radiation"]["N1"], "fNL_radiation": d["radiation"]["fNL"],
             "fNL_today": d["today"]["fNL"], "dphi_freeze_dzeta": d["dphi_freeze_dzeta"], "inflation_efolds": inflation(M, info)}
        out["A_scan_chi0"].append(r)
        print(r, flush=True)
    # B: axion-like W near the top
    out["B_scan"] = []
    for f, ths in ((0.1, (1.5, 2.5, 3.0, 3.1, 3.14)), (0.2, (2.5, 3.0, 3.1, 3.13)), (0.3, (2.5, 3.0, 3.1, 3.13)), (0.5, (2.0, 2.8, 3.0, 3.1)), (1.0, (1.0, 2.0, 2.8, 3.0))):
        for th in ths:
            try:
                kw = {"m": 3.6e-12 / f} if f >= 0.5 else {}
                M, info = build("pd_dovekie_d1", "B", chi0=f * th, f=f, **kw)
                d = deltaN(M, info, ("radiation", "today"), 0.1 * (math.pi - th) / th if th > 2.4 else 0.04)
            except (AssertionError, ArithmeticError, ValueError, OverflowError, ZeroDivisionError) as e:
                print("fail", f, th, type(e).__name__, e)
                out["B_scan"].append({"f": f, "theta0": th, "failed": f"{type(e).__name__}: {e}"})
                continue
            r = {"f": f, "theta0": th, "chi0": f * th, "m": M.p.m, "R_today": d["R_today"], "N1_radiation": d["radiation"]["N1"],
                 "fNL_radiation": d["radiation"]["fNL"], "fNL_today": d["today"]["fNL"], "dphi_freeze_dzeta": d["dphi_freeze_dzeta"],
                 "inflation_efolds": inflation(M, info)}
            out["B_scan"].append(r)
            print(r, flush=True)
    # C: windows in m and alpha
    out["C_scan"] = []
    for m, al in ((1e-13, 1e-6), (1e-14, 1e-6), (1e-15, 1e-6), (1e-16, 1e-6), (1e-17, 1e-6), (1e-18, 1e-6), (1e-19, 1e-6), (1e-15, 1e-8), (1e-17, 1e-5), (1e-17, 1e-7), (1e-17, 1e-8)):
        M, info = build("pd_dovekie_d1", "C", m=m, alpha=al)
        d = deltaN(M, info)
        c = M.cycle(info["phase"], 0.5, stop_H=info["H0"])
        T = (3 * (al * m)**2 * 30 / (math.pi**2 * 106.75))**0.25 * M.p.E_b
        r = {"m": m, "alpha": al, "P": M.p.P, "R_today": d["R_today"], "R_matter": d["R_matter"], "fNL_today": d["today"]["fNL"], "S_mr_over_zeta": d["S_mr_over_zeta"],
             "dphi_freeze_dzeta": d["dphi_freeze_dzeta"], "old_radiation_fraction": M.p.R0 / c["R"], "T_reh_GeV_from_3Gamma2": T,
             "delta_N_eff_gravitons": DNEFF * 2 * hbar(M.p.E_b) * Q1 / c["R"]}
        out["C_scan"].append(r)
        print(r, flush=True)
    # window of the fitted period in C against the number of scalars
    out["C_P_window"] = []
    for n in (1, 2, 4, 8, 16):
        for name in MAIN:
            M, info = calibrate(name, fit_P=True, phi_b=PHASE, R0=n * hbar(2.2e16) * Q1, chi0=0.5, m=1e-17,
                                P=50.82 - 1.22474 * math.log(n / 4) * 40 / 23.646)
            try:
                closed = M.cycle(PHASE, 0.5)["N_end"]
            except AssertionError as e:
                closed = str(e)
            out["C_P_window"].append({"n_scalars": n, "set": name, "P": M.p.P, "dN_cycle_or_failure": closed})
            print(out["C_P_window"][-1], flush=True)
    print(out["C_P_window"])
    save("f4_deltaN.json", out)


if __name__ == "__main__":
    main()
