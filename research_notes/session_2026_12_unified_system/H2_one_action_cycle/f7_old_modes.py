#!/usr/bin/env python3
"""F7: fate of old chi modes, new noise at the release of the pinned field, trans-Planckian check, loop price of m(phi)."""
import math

import numpy as np

from common import A_S, DNEFF, K_PIVOT, M_PL_GEV, Q1, build, deltaN, hbar, save
import research_lqc_cuscuton_v6_full_cycle as v6
import research_lqc_cuscuton_v7_origin_structure as v7
import research_lqc_cuscuton_v8_data_comparison as v8
from scipy.integrate import solve_ivp
from h2core import SETS, step


def release_spectrum(name, ratio, ks):
    """P_chi (F normalised to 1 at the bounce) for modes that start in the vacuum of the heavy field at phi=24.

    Canonical mass m=ratio*H_today up to phi=31.5, off at 33. ks: k/(a H_today) at the turnaround.
    The heavy vacuum has no oscillation in the Riccati variable, so the start is the adiabatic state.
    """
    d = SETS[name]
    rows = []
    with v8.variant({"omega_m": d["omega_m"], "h": d["h"], "c_de": d["c_de"], "x_s_over_x0": d["xs"]}) as case:
        ref, model = case["ref"], case["model"]
        trace, end = model.full()
        H0 = math.sqrt(case["x0"] / 3)
        Nta = next(y[5] for br, sg, y in trace if br == "hubble" and y[4] < 0)
        start = next(y for br, sg, y in trace if br == "density" and sg > 0 and y[0] > 24.0)
        for kk in ks:
            k = kk * H0 * math.exp(Nta)

            def K(phi, N):
                S = 1 - step((phi - 31.5) / 1.5)[0]
                return (k * math.exp(-N))**2 + (ratio * H0 * S)**2

            b = model.background(start, "density")
            W = math.sqrt(b["W2"])
            w0 = math.sqrt(K(start[0], start[5]))
            beta, bp, _ = v7.kinetic_factor(start[0], 0.0)
            y = [*start, -beta - 1.5 * start[5] - 0.5 * math.log(2 * w0), -1.5 * b["H"] / W, -w0 / W]

            def extra(s, b, W, wd):  # noqa: B023
                w = complex(s[7], s[8])
                dw = -w * w * W - (3 * b["H"] + 2 * v7.kinetic_factor(s[0], 0.0)[1] * b["v"] + wd) * w - K(s[0], s[5]) / W
                return [w.real * W, dw.real, dw.imag]
            tol = (1e-8, 1e-9, 1e-9)
            y, _ = model.run(np.array(y), "density", lambda _s, b: 1.0 if b["V"] >= 0 else b["rho"] + 0.1 * b["V"], -1, 1.0, extra, tol)
            y[4] = Hin = model.background(y, "density")["H"]
            y, _ = model.run(y, "hubble", lambda s, _b: s[4] / Hin + 1, -1, 1.0, extra, tol, H_in=Hin)  # noqa: B023
            y, _ = model.run(y, "density", lambda _s, b: b["rho"] - 0.9, 1, -1.0, extra, tol)
            kb = k * math.exp(-y[5])
            print(ratio, rows[-1:] , flush=True)
            rows.append({"k_over_aH0_turnaround": kk, "k_over_a_bounce": kb, "P_chi": v7.HBAR * k**3 / (2 * math.pi**2) * math.exp(2 * y[6])})
    return rows


def main():
    out = {}
    for var, kw in (("A", {}), ("C", {"alpha": 1e-7})):
        M, info = build("pd_dovekie_d1", var, **kw)
        p, h = M.p, hbar(M.p.E_b)
        c = M.cycle(info["phase"], p.chi0)
        N0 = M.cycle(info["phase"], p.chi0, stop_H=info["H0"])["N_stop"]
        G = p.alpha * p.m
        unit = p.E_b**2 / M_PL_GEV  # GeV
        kp = info["H0"] * math.exp(N0) * K_PIVOT / (info["set"]["h"] / 2997.92458)
        kprev = kp * math.exp(c["N_end"])  # the same comoving scale of the NEXT cycle's pivot seen in this one (a=1 at this bounce)
        # decay of a moving quantum: Gamma m a/k > H in the radiation era, H=sqrt(R/3)/a^2
        a_rel = (math.sqrt(c["R"] / 3) * kprev / (G * p.m))**(1 / 3)
        a_nr = kprev / p.m
        T = lambda a: (c["R"] * 30 / (math.pi**2 * 106.75))**0.25 / a * p.E_b  # noqa: E731
        d = deltaN(M, info, ("radiation",))
        g = d["radiation"]["N1"]
        Pchi = A_S / g**2  # required
        N_modes = math.log(kp / (info["H0"] * 1.0)) + 0.0
        tilt = 1 - 0.965
        var_all = Pchi * (math.exp(tilt * N_modes) - 1) / tilt
        out[var] = {
            "m_GeV": p.m * unit, "Gamma_GeV": G * unit, "ln_amplitude_after_decay_today": -0.5 * G * 2 / 3 / info["H0"],
            "m_over_T_today": p.m * unit / 2.35e-13,
            "next_pivot_k_over_a_at_this_bounce_in_MPl": kprev * math.sqrt(h),
            "next_pivot_a_when_decay_beats_H": a_rel, "next_pivot_nonrelativistic_at_a": a_nr,
            "k_over_a_then_in_MPl": kprev / a_rel * math.sqrt(h), "T_then_GeV": T(a_rel),
            "required_P_chi": Pchi, "chi0_rms_from_all_longer_modes": math.sqrt(var_all), "relative_to_chi0": math.sqrt(var_all) / p.chi0,
            "heavy_field_noise_rms": math.sqrt(h) * info["H0"]**1.5 / math.sqrt(p.m) / (2 * math.pi),
            "loop_m4_over_64pi2_over_rho_DE": h * p.m**4 / (64 * math.pi**2) / p.V_DE,
            "m_max_for_loop_below_V_DE_over_H0": (64 * math.pi**2 * p.V_DE / h)**0.25 / info["H0"],
        }
        print(var, out[var], flush=True)
    ks = [1e-3, 1e-2, 0.1, 1.0, 10.0, 30.0, 100.0]
    save("f7_old_modes.json", out)
    for ratio in (300.0, 600.0):
        r = release_spectrum("pd_dovekie_d1", ratio, ks)
        out[f"release_spectrum_m_{ratio:.0f}H0"] = r
        print(ratio, [(q["k_over_aH0_turnaround"], q["P_chi"]) for q in r], flush=True)
    save("f7_old_modes.json", out)


if __name__ == "__main__":
    main()
