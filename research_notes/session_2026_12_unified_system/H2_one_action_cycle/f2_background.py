#!/usr/bin/env python3
"""F2: consecutive cycles, eras, attractor test, switch convergence, direct test of the pinned phase."""
import math
import sys
from dataclasses import replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from common import (MAIN, G_STAR, HERE, M_PL_GEV, PHI_FREEZE_40, Model, build, save, step)  # noqa: F401


def eras(M, info, phase, chi0):
    """Lengths in N of the eras by the largest density, reheating, equality and today (T=2.7255 K)."""
    p = M.p
    c = M.cycle(phase, chi0, dense=True)
    rows = []
    for kind, sol in c["segments"]:
        if kind in ("turn", "contraction"):
            continue
        for N in np.arange(math.ceil(sol.t[0] * 100) / 100, sol.t[-1], 0.01):
            y = sol.sol(N)
            a3 = math.exp(3 * N)
            V = M.V(y[0])[0]
            if kind == "field":
                _, _, _, _, (v, w, F, W, _) = M.full_rates(N, y)
                r = (v * v / 2, F * w * w / 2 + W, y[4] * math.exp(-4 * N), y[5] / a3, V)
            elif kind == "fluid":
                r = (y[1]**2 / a3**2 / 2, math.exp(y[2]) / a3, y[3] * math.exp(-4 * N), y[4] / a3, V)
            else:
                r = (M.valley_rates(N, y, c["R"], c["M"])[4], 0.0, c["R"] * math.exp(-4 * N), c["M"] / a3, V)
            rows.append((N, *r))
    t = np.array(rows)
    names = ["kination", "chi", "radiation", "matter", "dark_energy"]
    lead = np.argmax(t[:, 1:], axis=1)
    out, i = [], 0
    while i < len(lead):
        j = i
        while j < len(lead) and lead[j] == lead[i]:
            j += 1
        if (j - i) * 0.01 > 0.05:
            out.append({"era": names[lead[i]], "dN": round((j - i) * 0.01, 2)})
        i = j
    tot = t[:, 1:].sum(axis=1)
    # last moment before N=45 with rho_r below one half: end of the (last) reheating
    half = np.nonzero((t[:, 3] < 0.5 * tot) & (t[:, 0] < 45))[0][-1]
    T = lambda rr: (rr * 30 / (math.pi**2 * G_STAR))**0.25 * p.E_b  # noqa: E731
    om_r = info["late"]["omega_r"] * info["x0"]
    N0 = 0.25 * math.log(c["R"] / om_r)
    y = c["segments"][2][1].sol(N0)
    H = M.valley_rates(N0, y, c["R"], c["M"])[1]
    rm = c["M"] * math.exp(-3 * N0)
    # physical time from today to the turnaround
    sol = c["segments"][2][1]
    Ns = np.linspace(N0, sol.t[-1] - 1e-9, 20000)
    inv = np.array([1 / M.valley_rates(n, sol.sol(n), c["R"], c["M"])[1] for n in Ns])
    turn = c["segments"][3][1]
    kin = np.sqrt(turn.y[1]**2 + turn.y[2]**2)
    dT = np.diff(turn.t)
    upto = turn.y[2][1:] > 0
    H_in = 1 / inv[-1]
    t_turn = np.sum((dT / kin[1:])[upto]) / H_in
    gyr = (np.trapezoid(inv, Ns) + t_turn) * info["H0"] * 977.792 / (100 * info["set"]["h"])
    return c, {"eras": out, "T_reh_GeV": T(t[half, 3]), "N_reh": t[half, 0],
               "H0_km_s_Mpc": 100 * info["set"]["h"] * H / info["H0"], "Omega_m": rm / (3 * H * H),
               "z_eq": rm / om_r - 1, "z_eq_target": info["set"]["omega_m"] / info["late"]["omega_r"] - 1,
               "phi_today": float(y[0]), "N_today": N0, "Gyr_today_to_turnaround": gyr}


def chain(M, info, phase0, chi_start, n=6):
    """n consecutive cycles; every cycle starts from the end of the previous one."""
    phi, chi, R, Mm, w = phase0, chi_start, 0.0, 0.0, 0.0
    rows = []
    for _ in range(n):
        c = M.cycle(phi, chi, R, Mm, w)
        rows.append({"phase_minus_attractor": c["phase_end"] - info["phase"], "phi_freeze": c["phi_freeze"], "dN": c["N_end"],
                     "chi_end_minus_chi0": c["chi_end"] - M.p.chi0, "constraint_at_bounce": c["constraint_at_bounce"],
                     "H_residual_turnaround": c["H_residual_turnaround"], "H_residual_bounce": c["H_residual_bounce_exit"],
                     "R": c["R"], "rho_r_carried": c["R_end"]})
        phi, chi, R, Mm, w = c["phase_end"], c["chi_end"], c["R_end"], c["M_end"], c["w_end"]
    return rows


def pinned_direct(M, info, ratio, alpha, F_on=True):
    """chi resolved in the pinned phase with canonical mass m=ratio*H_today and Gamma=alpha*m, from phi=24.5 to 33 (P=40).

    Units: time 1/H_today, densities in H_today^2. The background phi(N) is the valley solution.
    Returns the largest |chi-A| while A moves and |chi-chi_0| at the release.
    """
    c = M.cycle(info["phase"], M.p.chi0, stop_H=None, dense=True)
    sol = c["segments"][2][1]
    H0 = info["H0"]
    s = M.s
    a = brentq(lambda N: sol.sol(N)[0] - 25.0 * s, sol.t[0], sol.t[-1])
    b = brentq(lambda N: sol.sol(N)[0] - 32.9 * s, sol.t[0], sol.t[-1])
    ma, mb = M.z_off

    def rhs(N, y):
        phi, _ = sol.sol(N)
        _, H, d, _, K = M.valley_rates(N, sol.sol(N), c["R"], c["M"])
        F, Fp = M.F(phi)
        if not F_on:
            F, Fp = 1.0, 0.0
        S = 1 - step((phi - ma) / (mb - ma))[0]
        m = ratio * H0 * S
        A = M.A(phi)[0]
        return [y[1], -(3 + alpha * m / H + Fp / F * d[0] + dlnH(N)) * y[1] - (m / H)**2 * (y[0] - A)]

    grid = np.linspace(a, b, 4000)
    lnH = np.log([M.valley_rates(n, sol.sol(n), c["R"], c["M"])[1] for n in grid])
    from scipy.interpolate import CubicSpline
    dlnH = CubicSpline(grid, lnH).derivative()
    r = solve_ivp(rhs, (a, b), [0.0, 0.0], method="Radau" if ratio > 1e4 else "DOP853", rtol=1e-10, atol=1e-14, dense_output=True)
    N = np.linspace(a, b, 20000)
    phi = np.array([sol.sol(n)[0] for n in N])
    A = np.array([M.A(q)[0] for q in phi])
    dev = np.abs(r.sol(N)[0] - A)
    return {"m_over_H0": ratio, "alpha": alpha, "max_deviation": float(dev.max()), "deviation_at_release": float(dev[-1]),
            "chi_velocity_at_release": float(abs(r.sol(N[-1])[1]))}


def main():
    out = {"sets": {}, "pinned_phase_direct": []}
    for var, kw in (("A", {}), ("B", {"f": 0.2, "chi0": 0.6}), ("C", {})):
        for name in MAIN:
            M, info = build(name, var, **kw)
            c, era = eras(M, info, info["phase"], M.p.chi0)
            exact = chain(M, info, info["phase"], M.p.chi0)
            tests = {}
            for label, dphi, fchi in (("phi+0.5", 0.5, 1.0), ("phi-0.5", -0.5, 1.0), ("chi*0.6", 0.0, 0.6), ("chi*1.5", 0.0, 1.04 if var == "B" else 1.5)):
                rows = chain(M, info, info["phase"] + dphi, fchi * M.p.chi0, 3)
                tests[label] = {"phi_freeze_first": rows[0]["phi_freeze"], "phase_error_after_cycles": [r["phase_minus_attractor"] for r in rows],
                                "phi_freeze_last_minus_reference": rows[-1]["phi_freeze"] - c["phi_freeze"]}
            conv = {}
            for n in (30, 100, 300, 1000):
                q = Model(replace(M.p, n_sw=float(n)))
                e = q.cycle(info["phase"], M.p.chi0, stop_H=info["H0"])
                conv[n] = {"phi_freeze": e["phi_freeze"], "N_today": e["N_stop"], "lnR": math.log(e["R"]), "lnM": math.log(e["M"])}
            out["sets"][f"{var}:{name}"] = {
                "parameters": M.p.__dict__ | {"phase": info["phase"], "x0": info["x0"]}, **era,
                "phi_freeze": c["phi_freeze"], "phi_turn": c["phi_turn"], "dN_cycle": c["N_end"],
                "N_field_to_fluid": c["N_switch"], "six_cycles": exact, "displaced": tests, "switch_convergence": conv,
                "max_phase_error": max(abs(r["phase_minus_attractor"]) for r in exact)}
            r = out["sets"][f"{var}:{name}"]
            print(var, name, {k: r[k] for k in ("eras", "T_reh_GeV", "H0_km_s_Mpc", "Omega_m", "z_eq", "z_eq_target", "phi_today", "phi_turn",
                                               "dN_cycle", "max_phase_error", "Gyr_today_to_turnaround")}, flush=True)
            print("   ", {k: (v["phi_freeze_first"], v["phase_error_after_cycles"]) for k, v in tests.items()}, flush=True)
    M, info = build("pd_dovekie_d1", "A")
    for ratio, al in ((50, 0.3), (100, 0.3), (200, 0.3), (400, 0.3), (400, 1e-6)):
        q = pinned_direct(M, info, ratio, al)
        out["pinned_phase_direct"].append(q)
        print(q, flush=True)
    save("f2_background.json", out)


if __name__ == "__main__":
    main()
