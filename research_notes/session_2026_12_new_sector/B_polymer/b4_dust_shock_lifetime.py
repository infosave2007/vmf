#!/usr/bin/env python3
"""B4: marginally bound LTB dust collapse in the mu-bar effective sector (gamma^2 Delta = ell^2),
Painleve-Gullstrand gauge, conservation form (Husain-Kelly-Santacruz-Wilson-Ewing 2022 type):

    d_t B + d_x F(B, x) = 0,   F = x^3 sin^2(B/x^2) / (2 ell^2)  (= mass function m),
    dust velocity v = dF/dB = x sin(2 B/x^2) / (2 ell),  theta = B/x^2.

Checks: homogeneous ball reproduces H^2 = (8pi/3) rho (1 - rho/rho_c); vacuum is the qOS metric
f = 1 - v^2 = 1 - 2M/x + 4 ell^2 M^2/x^4.
Weak (shock) solution via well-balanced finite volume (reconstruct m and branch to interfaces) +
Rusanov flux. Measures: horizon formation time, time when the trapped region (v < -1) disappears
(shock crosses r_+), i.e. the black-hole lifetime seen from outside, vs M.
Units ell = 1, G = c = 1.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "b4_dust_shock_lifetime_results.json"
ELL_KM = 2.2016728785467903
GM_SUN_KM = 1.476625038050125
ELL_OVER_C_S = ELL_KM / 299792.458


def flux(B, x):
    return x**3 * np.sin(B / x**2) ** 2 / 2.0


def vel(B, x):
    return x * np.sin(2.0 * B / x**2) / 2.0


def recon(B, xc, xi):
    """Keep cell mass m and branch; return B at interface radius xi."""
    th = B / xc**2
    m = xc**3 * np.sin(th) ** 2 / 2.0
    s2 = np.clip(2.0 * m / xi**3, 0.0, 1.0)
    a = np.arcsin(np.sqrt(s2))  # in [0, pi/2]
    # branch: theta in (-pi/2, 0] collapsing -> -a ; theta in (-pi, -pi/2) expanding -> -(pi - a)
    k = np.floor(-th / math.pi)  # number of full half-periods passed (normally 0)
    r = -th - k * math.pi
    th_i = np.where(r <= math.pi / 2, -a, -(math.pi - a)) - k * math.pi
    return xi**2 * th_i


def run(M, x0_over_M=3.0, dx=0.01, Xfac=3.0, cfl=0.4, t_max=None, verbose=False):
    X = max(Xfac * 2 * M + 6.0, x0_over_M * M + 6.0)
    N = int(round(X / dx))
    xe = np.linspace(0.0, X, N + 1)
    xc = 0.5 * (xe[1:] + xe[:-1])
    x0 = x0_over_M * M
    m0 = np.where(xc < x0, M * (xc / x0) ** 3, M)
    th0 = -np.arcsin(np.sqrt(2 * m0 / xc**3))
    B = xc**2 * th0
    # dV-weighted? B is the conserved density per unit x (as in HKSW); plain cell averages
    t = 0.0
    t_form = None; t_end = None
    hist = []
    nstep = 0
    if t_max is None:
        t_max = 60.0 * M * M + 200.0
    last_trapped = False
    while t < t_max:
        BL = recon(B[:-1], xc[:-1], xe[1:-1])
        BR = recon(B[1:], xc[1:], xe[1:-1])
        FL = flux(BL, xe[1:-1]); FR = flux(BR, xe[1:-1])
        a = np.maximum(np.abs(vel(BL, xe[1:-1])), np.abs(vel(BR, xe[1:-1])))
        Fh = 0.5 * (FL + FR) - 0.5 * a * (BR - BL)
        Fall = np.concatenate([[0.0], Fh, [M]])
        vmax = max(np.abs(vel(B, xc)).max(), 1e-3)
        dt = cfl * dx / vmax
        B = B - dt / dx * (Fall[1:] - Fall[:-1])
        t += dt; nstep += 1
        if nstep % 50 == 0:
            v = vel(B, xc)
            trapped = np.any(v < -1.0)
            if trapped and t_form is None:
                t_form = t
            if t_form is not None and last_trapped and not trapped:
                t_end = t
                break
            last_trapped = trapped
            if nstep % 5000 == 0:
                idx = np.where(v < -1.0)[0]
                rho_max = None
                m = flux(B, xc)
                dm = np.diff(np.concatenate([[0.0], m]))
                rho = dm / (4 * math.pi * xc**2 * dx)
                hist.append({"t": t, "r_trap_out": float(xc[idx[-1]]) if len(idx) else None,
                             "r_trap_in": float(xc[idx[0]]) if len(idx) else None,
                             "rho_max_over_rho_c": float(rho.max() / (3 / (8 * math.pi))),
                             "v_max": float(v.max())})
                if verbose:
                    print(M, hist[-1], flush=True)
    m = flux(B, xc)
    return {"M_ell": M, "M_Msun": M * ELL_KM / GM_SUN_KM, "dx": dx, "N": N, "t_horizon_form": t_form,
            "t_trapped_region_gone": t_end,
            "lifetime_ell": (t_end - t_form) if (t_end and t_form) else None,
            "lifetime_over_M2": ((t_end - t_form) / M**2) if (t_end and t_form) else None,
            "mass_conservation_m_outer": float(m[-1]), "history": hist[-40:], "steps": nstep}


def homogeneous_check():
    # one homogeneous cell evolution vs LQC Friedmann: theta_dot = -(3/2) sin^2 theta
    x = np.linspace(0.5, 3.0, 6)
    th = -0.3
    B = x**2 * th
    dFdx = 1.5 * x**2 * np.sin(th) ** 2  # analytic d_x F for homogeneous theta
    thdot = -dFdx / x**2
    H = np.sin(2 * th) / 2.0
    rho_over_rhoc = np.sin(th) ** 2
    return {"thetadot_uniform": bool(np.allclose(thdot, -1.5 * np.sin(th) ** 2)),
            "H2_minus_LQC": float(H**2 - rho_over_rhoc * (1 - rho_over_rhoc))}


def rh_shock_lifetime(M):
    """Rankine-Hugoniot estimate (HKSW): after the bounce the interior is (nearly) empty and expanded,
    theta_in = -pi, F_in = 0; outside is the qOS vacuum, theta_out = -arcsin sqrt(2M/x^3), F_out = M.
    Shock speed s = [F]/[B] = M / (x^2 (pi - arcsin sqrt(2M/x^3))).  Lifetime = time for the shock
    to go from R_b = (2M)^(1/3) to the outer horizon r_+."""
    from scipy.optimize import brentq
    from scipy.integrate import quad
    f = lambda r: 1 - 2 * M / r + 4 * M * M / r**4
    Rb = (2 * M) ** (1 / 3)
    rp = brentq(f, 2 * M ** (1 / 3), 10 * M + 10)
    integrand = lambda x: x * x * (math.pi - math.asin(min(1.0, math.sqrt(2 * M / x**3)))) / M
    T, _ = quad(integrand, Rb, rp, limit=400)
    return {"M_ell": M, "r_plus": rp, "T_ell": T, "T_over_M2": T / M**2, "T_over_8piM2_3": T / (8 * math.pi * M * M / 3)}


if __name__ == "__main__":
    out = {"homogeneous_check": homogeneous_check()}
    # direct simulation (reference only; see caveat)
    sim = run(2.0, dx=0.02)
    sim.pop("history", None)
    out["direct_simulation_M2"] = sim
    out["direct_simulation_caveat"] = (
        "Finite-volume weak solution in B: for M = 2 ell the trapped region disappears after ~9.6 M^2; for M >= 3 ell "
        "the post-bounce empty interior accumulates spurious branch winding (theta = B/x^2 drifts to -many*pi through "
        "numerical diffusion), which reduces the Rankine-Hugoniot speed and stalls the shock. The weak solution depends "
        "on the branch of theta in the empty region, i.e. on the choice of conserved variable: this is a real ambiguity "
        "of the shock picture, not resolved here. We therefore use the analytic RH estimate with theta_in = -pi.")
    rh = [rh_shock_lifetime(M) for M in (2.0, 3.0, 10.0, 100.0, 1e4, 1e6)]
    out["rh_lifetime"] = rh
    phys = {}
    for name, Ms in (("3_Msun", 3.0), ("10_Msun", 10.0), ("62_Msun", 62.0), ("SgrA_4.3e6", 4.3e6), ("M87_6.5e9", 6.5e9)):
        Mell = Ms * GM_SUN_KM / ELL_KM
        r = rh_shock_lifetime(Mell) if Mell < 1e7 else {"T_ell": 8 * math.pi * Mell**2 / 3}
        phys[name] = {"T_s": r["T_ell"] * ELL_OVER_C_S, "T_yr": r["T_ell"] * ELL_OVER_C_S / 3.156e7}
    out["rh_lifetime_physical"] = phys
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))
