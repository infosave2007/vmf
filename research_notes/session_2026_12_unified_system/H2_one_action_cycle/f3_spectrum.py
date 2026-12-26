#!/usr/bin/env python3
"""F3: vacuum spectrum of chi with the V7 mode solver on this background; amplitude, tilt and the chi_0 window."""
import math
from contextlib import contextmanager

import numpy as np
from scipy.optimize import brentq

from common import A_S, K_PIVOT, N_S, build, deltaN, hbar, save  # sets the path
import research_lqc_cuscuton_v6_full_cycle as v6
import research_lqc_cuscuton_v7_origin_structure as v7


@contextmanager
def contraction(M, info):
    """V7 background object and the contraction trace that starts from this model's turnaround."""
    keep = v6.POTENTIAL, v6.DELTA0, v7.PERIOD, v7.WELL, v7.RESET, v7.HBAR
    try:
        v6.POTENTIAL, v6.DELTA0 = M.V, M.p.delta0
        v7.PERIOD, v7.WELL, v7.RESET, v7.HBAR = M.p.P, M.well / 2, M.z_F, hbar(M.p.E_b)
        c = M.cycle(info["phase"], M.p.chi0)
        phi, v, H, N, R, Mm = (float(q) for q in c["turn_state"])
        model = v7.Background({"x_s": M.p.x_s, "phi": info["phase"]})
        y = np.array([phi, v, math.log(R) - 4 * N, math.log(Mm) - 3 * N, H, N])
        trace = [("density", -1.0, y.copy())]
        y, pts = model.run(y, "density", lambda _s, b: b["rho"] - 0.9, 1, -1.0)
        trace += [("density", -1.0, p.copy()) for p in pts]
        y[4] = model.background(y, "density", -1.0)["H"]
        y[2:4] = np.exp(y[2:4])
        end, pts = model.run(y, "bounce", lambda s, _b: s[4], 1, -1.0)
        yield model, trace, end
    finally:
        v6.POTENTIAL, v6.DELTA0, v7.PERIOD, v7.WELL, v7.RESET, v7.HBAR = keep


def pivot(M, info):
    """k_pivot in units of the bounce that opens the cycle (a=1)."""
    N0 = M.cycle(info["phase"], M.p.chi0, stop_H=info["H0"])["N_stop"]
    return info["H0"] * math.exp(N0) * K_PIVOT / (info["set"]["h"] / 2997.92458), N0


def spectrum(M, info, fit=True):
    kp, N0 = pivot(M, info)
    with contraction(M, info) as (model, trace, end):
        P = lambda d, q=0.0: v7.chi_power(kp * math.exp(q), d, trace, end, model)  # noqa: E731
        tilt = lambda d: 1 + math.log(P(d, 1.0)[1] / P(d, -1.0)[1]) / 2  # noqa: E731
        p0 = P(0.0)
        out = {"k_pivot": kp, "N_today": N0, "P_chi_delta0": p0[1], "n_s_delta0": tilt(0.0), "bounce_change": p0[1] / p0[0] - 1}
        if fit:
            d = brentq(lambda q: tilt(q) - N_S, 0.0, 0.03, xtol=1e-6)
            out.update(delta_for_ns=d, P_chi_fitted=P(d)[1], dns_ddelta=(tilt(d + 1e-3) - tilt(d - 1e-3)) / 2e-3)
    return out


def main():
    out = {"sets": {}, "E_b_scan": []}
    for var, name in (("A", "v4_weak"), ("A", "pd_dovekie_d1"), ("A", "pd_d1"), ("A", "pd_dovekie_d03"), ("C", "pd_dovekie_d1"), ("C", "pd_d1")):
        M, info = build(name, var)
        s = spectrum(M, info)
        d = deltaN(M, info, ("radiation",))
        g = d["dN_dlnchi0_radiation"]
        s["dN_dlnchi0"] = g
        for lab, P in (("delta0", s["P_chi_delta0"]), ("fitted", s["P_chi_fitted"])):
            s[f"chi0_required_C1_constant_slope_{lab}"] = g * math.sqrt(P / A_S)      # with F normalisation of V7
            s[f"C_required_chi0_{M.p.chi0}_{lab}"] = g**2 * P / A_S / M.p.chi0**2
            s[f"C_min_for_chi0_1_{lab}"] = g**2 * P / A_S
        out["sets"][f"{var}:{name}"] = s
        print(var, name, s, flush=True)
    for var, scan in (("A", (2e15, 4e15, 5e15, 6e15, 7e15, 8e15, 1e16, 1.5e16, 2.2e16)), ("C", (1e16, 1.5e16, 2.2e16))):
        for E in scan:
            # In C the freeze-out rate scales as hbar^(3/2)~E_b^6; m keeps its distance from it.
            kw = {"P": 50.8 + 6.62 * math.log(2.2e16 / E), "m": 1e-17 * (E / 2.2e16)**6} if var == "C" else {}
            try:
                M, info = build("pd_dovekie_d1", var, E_b=E, **kw)
            except AssertionError as e:
                out["E_b_scan"].append({"variant": var, "E_b_GeV": E, "failed": str(e)})
                print(out["E_b_scan"][-1], flush=True)
                continue
            s = spectrum(M, info)
            r = {"variant": var, "E_b_GeV": E, "P_chi": s["P_chi_fitted"], "P_chi_delta0": s["P_chi_delta0"], "n_s_delta0": s["n_s_delta0"],
                 "delta": s["delta_for_ns"], "m": M.p.m, "P": M.p.P}
            out["E_b_scan"].append(r)
            print(r, flush=True)
            save("f3_spectrum.json", out)
    # Self-consistent windows: P_zeta = N'(chi_0)^2 P_chi(E_b)/C = A_s with N'(chi_0) of the full background (variant A).
    grid = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.4, 1.7, 2.0, 3.0, 5.0, 7.4)
    slope = []
    for c0 in grid:
        M, info = build("pd_dovekie_d1", "A", chi0=c0)
        slope.append(deltaN(M, info, ("radiation",), 0.02)["radiation"]["N1"])
    A = [r for r in out["E_b_scan"] if r["variant"] == "A"]
    lE, lP = np.log([r["E_b_GeV"] for r in A]), np.log([r["P_chi"] for r in A])
    out["window_A"] = [{"chi0": c0, "N1": n1, "C_at_E_b_2.2e16": n1**2 * A[-1]["P_chi"] / A_S,
                        "E_b_GeV_at_C1": float(np.exp(np.interp(math.log(A_S / n1**2), lP, lE)))} for c0, n1 in zip(grid, slope)]
    i = int(np.argmin(slope))
    out["window_A_note"] = {"min_N1": slope[i], "at_chi0": grid[i], "C_min_at_2.2e16_for_any_chi0": slope[i]**2 * A[-1]["P_chi"] / A_S}
    for r in out["window_A"]:
        print(r)
    print(out["window_A_note"])
    # Weaker decay: perturbative regime T_reh<m
    M, info = build("pd_dovekie_d1", "A", alpha=1e-14)
    s, d = spectrum(M, info), deltaN(M, info)
    c = M.cycle(info["phase"], 0.5, stop_H=info["H0"])
    out["A_alpha_1e-14"] = {**s, "R_today": d["R_today"], "fNL": d["radiation"]["fNL"], "m": M.p.m, "R_charge": c["R"], "B": M.p.B}
    print(out["A_alpha_1e-14"])
    save("f3_spectrum.json", out)


if __name__ == "__main__":
    main()
