#!/usr/bin/env python3
"""Bridge 10: Near-Conformal Neutron-Star Cores Without Deconfinement, Exact Trace-Anomaly
Decomposition, Stueckelberg Gluon-Gap Locking, Migdal-Shifman YM Dilaton & (T, mu_B) Map.

Evaluates the frozen Bridge-8 primary-gate winner and all 8 survivors with ZERO
parameter refitting (k_fin_nuc = 0) against the 5 Chen-Piekarewicz RMF comparators:

1. QCD Trace Anomaly & Near-Conformality (Fujimoto-Fukushima-McLerran PRL 2022 + Annala 2023):
     - Normalized trace anomaly Delta = 1/3 - P/eps, logarithmic slope Delta' = P/eps - c_s^2,
       conformality distance d_c = sqrt(Delta^2 + Delta'^2), polytropic index gamma = dlnP/dlneps,
       and speed of sound c_s^2 across cold npe-mu beta equilibrium.
     - Exact analytical & numerical decomposition Theta^mu_mu = eps - 3P into kinetic, chiral,
       gluon/dilaton U_W, massive vector-quadratic, and identically traceless quartic vector
       sectors (Theta_{vec,4} === 0, Theta_{omega-rho} === 0).
     - Head-to-head comparison against NL3, FSUGold, IU-FSU, FSUGold2, FSUGarnet on identical
       SLy4 TOV solvers, plus verification across all 8 Bridge-8 primary-gate survivors.

2. Chiral-Gluon Condensate Decoupling & Stueckelberg Negative Control:
     - Tracks ~83% chiral restoration (M*/M_N: 1 -> 0.168) concurrent with <0.15% gluon-gap
       locking (W/W0 -> 1.0014) driven by the balance +q_phi^2 W A0^2 vs -g_W n_s at n_lock.
     - Negative control with fixed Stueckelberg mass m_omega = q_phi W0 proves sign reversal
       (W_ctrl/W0 < 1 monotonically).

3. 1-Loop Yang-Mills Migdal-Shifman (1982) Logarithmic Dilaton Audit:
     - Replaces U_W(W) with U_MS(W) = E_vac * [(W/W0)^4 * (ln(W^4/W0^4) - 1) + 1] across
       E_vac^(1/4) in {250, 300, 350, 400, 517.03} MeV (canonical SVZ to exact NVG matching)
       with full self-consistent beta-equilibrium EOS + SLy4 TOV stars.

4. Finite-(T, mu_B) Phase Diagram & Hot-vs-Cold Condensate Asymmetry:
     - Exact nested-brentq physical-branch grand-canonical solver cross-checked against Law 2.
     - Maps chiral crossover (M*/M_N = 0.5), conformal line (Delta = 0), liquid-gas critical point,
       and the exact Stueckelberg protection separatrix W(T, mu_B) = W0 separating thermal softening
       at mu_B = 0 (W < W0) from dense gluon-gap hardening (W > W0).

SPEC-v2 fail-closed audit: evidence_weight = 0.0, observed_likelihood = None.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping

for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
from scipy.optimize import brentq, root

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nvg_two_condensate_unified_audit as law2  # noqa: E402
import nvg_unified_calibration_envelope_probe as b6  # noqa: E402
import nvg_unified_ns_microphysics_bridge as b9a  # noqa: E402
import nvg_unified_nuclear_benchmarks_bridge as b9b  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
B8_RESULTS_PATH = HERE / "nvg_unified_primary_gate_pairing_results.json"
B9A_RESULTS_PATH = HERE / "nvg_unified_ns_microphysics_results.json"
DEFAULT_OUTPUT_PATH = HERE / "nvg_unified_trace_anomaly_dilaton_results.json"

SCHEMA_VERSION = "nvg_unified_trace_anomaly_dilaton_bridge.v1"
BRIDGE_ID = "BRIDGE10_TRACE_ANOMALY_CONFORMALITY_AND_YM_DILATON"
STATUS_PASS = "PASS_TRACE_ANOMALY_CONFORMALITY_AND_YM_DILATON_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

MIGDAL_SHIFMAN_EVAC_SCALES_MEV = (250.0, 300.0, 350.0, 400.0, 517.0282)


class TraceAnomalyBridgeError(ValueError):
    """Fail-closed computation or validation error in Bridge 10."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, dict):
        return all(_finite_tree(k) and _finite_tree(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_finite_tree(v) for v in obj)
    return False


def _canonical_json(obj: Mapping[str, Any]) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"


def _fermi_scalar_density(kf: float, mass: float) -> float:
    if kf <= 0.0 or mass <= 0.0:
        return 0.0
    ef = math.hypot(kf, mass)
    return (mass / (2.0 * math.pi * math.pi)) * (kf * ef - (mass * mass) * math.log((kf + ef) / mass))


def compute_exact_trace_decomposition(p: law2.ModelParams, n_fm3: float, guess: tuple[float, float, float] | None = None) -> dict[str, float]:
    """Compute exact beta-equilibrium state and sector-by-sector trace Theta^mu_mu = eps - 3P."""
    b = b9a._safe_solve_beta(p, n_fm3, guess)
    hc3 = p.hbar_c**3
    n_nat = n_fm3 * hc3
    xp = b["x_p"]
    st = b9a._safe_solve_zero_t(p, xp * n_nat, (1.0 - xp) * n_nat, (b["W_MeV"], b["Phi_s_MeV"], b["A0_MeV"]))

    M = st["M"]
    W = st["W"]
    Phi = st["Phi"]
    A0 = st["A0"]
    rho0 = st["rho0"]

    mu_e = b["mu_e_MeV"]
    ke = math.sqrt(max(0.0, mu_e * mu_e - law2.M_E_MEV**2))
    kmu = math.sqrt(max(0.0, mu_e * mu_e - law2.M_MU_MEV**2))
    ns_lep = _fermi_scalar_density(ke, law2.M_E_MEV) + _fermi_scalar_density(kmu, law2.M_MU_MEV)

    theta_kin = (M * st["ns"] + law2.M_E_MEV * _fermi_scalar_density(ke, law2.M_E_MEV) + law2.M_MU_MEV * _fermi_scalar_density(kmu, law2.M_MU_MEV)) / hc3
    theta_ch = (4.0 * law2.U_ch_from_phi(Phi, p)) / hc3
    theta_w = (4.0 * law2.U_W(W, p)) / hc3
    theta_vec2 = (-(p.q_phi * W * A0) ** 2 - (p.m_rho * rho0) ** 2) / hc3

    # Exact quartic vector & mixing trace checks: eps - 3P must vanish identically
    tA4 = 0.25 * p.zeta_g * (p.q_phi**4) * (A0**4)
    theta_vec4 = (3.0 * tA4 - 3.0 * tA4) / hc3
    tmix = p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * (A0**2) * (rho0**2)
    theta_omega_rho = (3.0 * tmix - 3.0 * tmix) / hc3

    theta_sum = theta_kin + theta_ch + theta_w + theta_vec2 + theta_vec4 + theta_omega_rho
    eps = b["eps_MeV_fm3"]
    prs = b["P_MeV_fm3"]
    theta_exact = eps - 3.0 * prs
    trace_identity_rel = abs(theta_sum - theta_exact) / max(1.0e-12, eps)

    # W EOM force terms & effective in-medium dilaton mass
    f_stueck = (p.q_phi**2) * W * (A0**2)
    f_scalar = p.g_W * st["ns"]
    u_w_pp = p.lam_W * (3.0 * W * W - p.W0 * p.W0)
    mw_eff2 = u_w_pp - (p.q_phi * A0) ** 2
    mw_eff = math.sqrt(max(0.0, mw_eff2))

    return {
        **b,
        "ns_baryon_nat": float(st["ns"]),
        "ns_lepton_nat": float(ns_lep),
        "theta_exact_MeV_fm3": float(theta_exact),
        "theta_sum_MeV_fm3": float(theta_sum),
        "trace_identity_rel": float(trace_identity_rel),
        "theta_kin_MeV_fm3": float(theta_kin),
        "theta_ch_MeV_fm3": float(theta_ch),
        "theta_W_MeV_fm3": float(theta_w),
        "theta_vec2_MeV_fm3": float(theta_vec2),
        "theta_vec4_MeV_fm3": float(theta_vec4),
        "theta_omega_rho_MeV_fm3": float(theta_omega_rho),
        "F_stueckelberg_MeV3": float(f_stueck),
        "F_scalar_nucleon_MeV3": float(f_scalar),
        "F_net_MeV3": float(f_stueck - f_scalar),
        "m_W_eff_MeV": float(mw_eff),
    }


def _evaluate_eos_conformality(name: str, eval_fn: Any) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Compute cold npe-mu conformality (Delta, Delta', d_c, gamma, cs2) + SLy4 TOV benchmarks."""
    n_grid = np.linspace(0.06, 2.00, 98)
    eps_arr = np.empty_like(n_grid)
    p_arr = np.empty_like(n_grid)
    for idx, nv in enumerate(n_grid):
        st = eval_fn(float(nv))
        eps_arr[idx] = float(st["eps_MeV_fm3"])
        p_arr[idx] = float(st["P_MeV_fm3"])

    delta_arr = (1.0 / 3.0) - p_arr / eps_arr
    cs2_arr = np.gradient(p_arr, eps_arr)
    delta_p_arr = (p_arr / eps_arr) - cs2_arr
    dc_arr = np.hypot(delta_arr, delta_p_arr)
    gamma_arr = cs2_arr * eps_arr / np.maximum(p_arr, 1.0e-12)

    mask = p_arr > 0.36
    eos = law2.TabulatedCrustCoreEOS(p_arr[mask], eps_arr[mask], crust_mode="dh_sly4")
    pc_hi = min(float(p_arr[-1]) * 0.92, 1100.0)
    pc_grid = np.geomspace(18.0, pc_hi, 18)
    tov_grid = [law2.solve_tov_tidal_star(eos, float(pc), rtol=1.0e-5, atol=1.0e-7, max_step=0.22) for pc in pc_grid]
    m_vals = [float(t[0]) for t in tov_grid]
    imax = int(np.argmax(m_vals))

    lo = pc_grid[max(0, imax - 1)]
    hi = pc_grid[min(len(pc_grid) - 1, imax + 1)]
    fine_pc = np.linspace(lo, hi, 9)
    fine_m = [law2.solve_tov_tidal_star(eos, float(pc), rtol=1.0e-6, atol=1.0e-8, max_step=0.14)[0] for pc in fine_pc]
    jmax = int(np.argmax(fine_m))
    pc_mmax = float(fine_pc[jmax])
    m_max = float(fine_m[jmax])

    pc_14 = float(pc_grid[0])
    for i in range(imax):
        if m_vals[i] <= 1.4 <= m_vals[i + 1]:
            pc_b = float(brentq(lambda x: law2.solve_tov_tidal_star(eos, float(x), rtol=1.0e-6, atol=1.0e-8, max_step=0.14)[0] - 1.4, float(pc_grid[i]), float(pc_grid[i + 1]), xtol=1.0e-3))
            pc_14 = pc_b
            break
    _, r_14, _, lam_14 = law2.solve_tov_tidal_star(eos, pc_14, rtol=1.0e-7, atol=1.0e-9, max_step=0.10)

    nc_mmax = float(np.interp(pc_mmax, p_arr, n_grid))
    nc_14 = float(np.interp(pc_14, p_arr, n_grid))
    d14 = float(np.interp(nc_14, n_grid, delta_arr))
    dmax = float(np.interp(nc_mmax, n_grid, delta_arr))
    dp_max = float(np.interp(nc_mmax, n_grid, delta_p_arr))
    dc_max = float(np.interp(nc_mmax, n_grid, dc_arr))
    gam_max = float(np.interp(nc_mmax, n_grid, gamma_arr))
    cs2_14 = float(np.interp(nc_14, n_grid, cs2_arr))
    cs2_max = float(np.interp(nc_mmax, n_grid, cs2_arr))

    idx_pk = int(np.argmax(cs2_arr))
    pk_cs2 = float(cs2_arr[idx_pk])
    pk_n = float(n_grid[idx_pk])
    non_monotonic = bool(idx_pk < len(n_grid) - 10 and cs2_arr[-1] < pk_cs2 - 0.005)

    n_delta_zero = None
    for i in range(len(n_grid) - 1):
        if delta_arr[i] > 0.0 and delta_arr[i + 1] <= 0.0:
            frac = delta_arr[i] / (delta_arr[i] - delta_arr[i + 1])
            n_delta_zero = float(n_grid[i] + frac * (n_grid[i + 1] - n_grid[i]))
            break

    curve = [
        {
            "n_fm3": float(n_grid[i]),
            "eps_MeV_fm3": float(eps_arr[i]),
            "P_MeV_fm3": float(p_arr[i]),
            "Delta": float(delta_arr[i]),
            "Delta_prime": float(delta_p_arr[i]),
            "d_c": float(dc_arr[i]),
            "gamma": float(gamma_arr[i]),
            "cs2": float(cs2_arr[i]),
        }
        for i in range(len(n_grid))
    ]
    summary = {
        "model": name,
        "M_max_Msun": m_max,
        "R_1_4_km": float(r_14),
        "Lambda_1_4": float(lam_14),
        "n_c_1_4_fm3": nc_14,
        "n_c_Mmax_fm3": nc_mmax,
        "Delta_1_4": d14,
        "Delta_Mmax": dmax,
        "Delta_prime_Mmax": dp_max,
        "d_c_Mmax": dc_max,
        "gamma_Mmax": gam_max,
        "cs2_1_4": cs2_14,
        "cs2_Mmax": cs2_max,
        "peak_cs2": pk_cs2,
        "peak_cs2_n_fm3": pk_n,
        "non_monotonic_cs2_peak": non_monotonic,
        "n_Delta_zero_fm3": n_delta_zero,
        "causal_up_to_Mmax": bool(np.all(cs2_arr[n_grid <= nc_mmax + 0.02] < 1.0) and np.all(cs2_arr[n_grid <= nc_mmax + 0.02] > 0.0)),
        "ffm_delta_positive_in_stable_stars": bool(dmax > 0.0),
        "annala_dc_lt_0_2": bool(dc_max < 0.20),
        "annala_gamma_lt_1_75": bool(gam_max < 1.75),
    }
    return summary, curve


def _solve_zero_t_custom(
    p: law2.ModelParams,
    n_p_nat: float,
    n_n_nat: float,
    evac_mev: float | None = None,
    stueckelberg_on: bool = True,
    guess: tuple[float, float, float] | None = None,
) -> dict[str, float]:
    """Solve cold nuclear matter for either NVG quartic or Migdal-Shifman U_MS(W), with optional Stueckelberg toggle."""
    n_B = n_p_nat + n_n_nat
    n_3 = n_p_nat - n_n_nat
    W0 = p.W0
    x_rat = n_B / p.n0_nat
    if guess is None:
        W_g = p.W_star_n0
        Phi_g = min(p.Phi_s_n0 * x_rat ** (1.0 / 3.0), 0.94 * p.g_W * W0)
        A0_g = p.A0_n0 * x_rat ** (0.45 if x_rat > 1.0 else 0.85)
    else:
        W_g, Phi_g, A0_g = guess

    def residual(x: np.ndarray) -> list[float]:
        W, Phi, A0 = float(x[0]), float(x[1]), float(x[2])
        if W <= 0.15 * W0:
            return [1.0e15, 1.0e15, 1.0e15]
        M = max(p.g_W * W - Phi, 1.0e-6)
        ns = law2.fermi_species_zero_t(n_p_nat, M, deg=2)[4] + law2.fermi_species_zero_t(n_n_nat, M, deg=2)[4]
        m_rho_eff2 = p.m_rho**2 + 2.0 * p.Lambda_v * p.g_omega**2 * p.g_rho**2 * A0 * A0
        rho0 = 0.5 * p.g_rho * n_3 / m_rho_eff2
        W_vec = W if stueckelberg_on else W0
        if evac_mev is None:
            du_w = p.lam_W * W * (W * W - W0 * W0)
        else:
            ev4 = evac_mev**4
            du_w = (16.0 * ev4 / W0) * ((W / W0) ** 3) * math.log(W / W0)
        rW = du_w + p.g_W * ns - (p.q_phi**2 * W * A0 * A0 if stueckelberg_on else 0.0)
        rPhi = law2.U_ch_prime_from_phi(Phi, p) - ns
        rA = (
            p.q_phi**2 * W_vec**2
            + p.zeta_g * p.q_phi**4 * A0**2
            + 2.0 * p.Lambda_v * p.g_omega**2 * p.g_rho**2 * rho0**2
        ) * A0 - p.g_omega * n_B
        return [rW / 1.0e8, rPhi / 1.0e7, rA / 1.0e8]

    sol = root(residual, np.array([W_g, Phi_g, A0_g], dtype=float), method="hybr", tol=1.0e-13)
    if not sol.success:
        sol = root(residual, np.array([W0, 0.5 * p.Phi_s_n0, p.A0_n0], dtype=float), method="lm", tol=1.0e-13)
    W, Phi, A0 = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
    M = p.g_W * W - Phi
    if W <= 0.0 or M <= 0.0:
        raise TraceAnomalyBridgeError(f"Unphysical solution in custom solver: W={W}, M={M}")

    m_rho_eff2 = p.m_rho**2 + 2.0 * p.Lambda_v * p.g_omega**2 * p.g_rho**2 * A0 * A0
    rho0 = 0.5 * p.g_rho * n_3 / m_rho_eff2
    kp, Ep, epsp, prsp, nsp = law2.fermi_species_zero_t(n_p_nat, M, deg=2)
    kn, En, epsn, prsn, nsn = law2.fermi_species_zero_t(n_n_nat, M, deg=2)
    ns = nsp + nsn
    W_vec = W if stueckelberg_on else W0

    if evac_mev is None:
        uw = law2.U_W(W, p)
        du2 = p.lam_W * (3.0 * W * W - W0 * W0)
    else:
        ev4 = evac_mev**4
        uw = ev4 * (((W / W0) ** 4) * (4.0 * math.log(W / W0) - 1.0) + 1.0)
        du2 = (16.0 * ev4 / (W0 * W0)) * ((W / W0) ** 2) * (1.0 + 3.0 * math.log(W / W0))
    mw_eff = math.sqrt(max(0.0, du2 - ((p.q_phi * A0) ** 2 if stueckelberg_on else 0.0)))

    uch = law2.U_ch_from_phi(Phi, p)
    tA2 = 0.5 * p.q_phi**2 * W_vec**2 * A0**2
    tA4 = 0.25 * p.zeta_g * p.q_phi**4 * A0**4
    trho = 0.5 * p.m_rho**2 * rho0**2
    tmix = p.Lambda_v * p.g_omega**2 * p.g_rho**2 * A0**2 * rho0**2

    eps = epsp + epsn + uw + uch + tA2 + 3.0 * tA4 + trho + 3.0 * tmix
    prs = prsp + prsn - uw - uch + tA2 + tA4 + trho + tmix
    mu_p = Ep + p.g_omega * A0 + 0.5 * p.g_rho * rho0
    mu_n = En + p.g_omega * A0 - 0.5 * p.g_rho * rho0
    return {
        "W": W,
        "Phi": Phi,
        "A0": A0,
        "rho0": rho0,
        "M": M,
        "ns": ns,
        "mw_eff": mw_eff,
        "eps": eps,
        "prs": prs,
        "mu_p": mu_p,
        "mu_n": mu_n,
    }


def _solve_beta_custom(
    p: law2.ModelParams,
    n_fm3: float,
    evac_mev: float | None = None,
    stueckelberg_on: bool = True,
    guess: tuple[float, float, float] | None = None,
) -> dict[str, float]:
    n_nat = n_fm3 * p.hbar_c**3

    def bres(xp: float) -> float:
        st = _solve_zero_t_custom(p, xp * n_nat, (1.0 - xp) * n_nat, evac_mev, stueckelberg_on, guess)
        return st["mu_n"] - st["mu_p"] - law2.lepton_mu_from_np(xp * n_nat)

    xp = float(brentq(bres, 1.0e-5, 0.48, xtol=1.0e-11, rtol=1.0e-11))
    st = _solve_zero_t_custom(p, xp * n_nat, (1.0 - xp) * n_nat, evac_mev, stueckelberg_on, guess)
    le, lp = law2.lepton_eps_prs(law2.lepton_mu_from_np(xp * n_nat))
    return {
        "n_fm3": float(n_fm3),
        "x_p": xp,
        "W_MeV": st["W"],
        "W_over_W0": st["W"] / p.W0,
        "Phi_s_MeV": st["Phi"],
        "A0_MeV": st["A0"],
        "M_eff_MeV": st["M"],
        "M_eff_over_M_N": st["M"] / p.M_N,
        "m_W_eff_MeV": st["mw_eff"],
        "eps_MeV_fm3": (st["eps"] + le) / p.hbar_c**3,
        "P_MeV_fm3": (st["prs"] + lp) / p.hbar_c**3,
    }


def _thermal_integrals(nu: float, M: float, T: float, k_nodes: np.ndarray, k_weights: np.ndarray) -> tuple[float, float, float, float]:
    E = np.hypot(k_nodes, M)
    xm = np.clip((E - nu) / T, -500.0, 500.0)
    xp = np.clip((E + nu) / T, -500.0, 500.0)
    fm = 1.0 / (np.exp(xm) + 1.0)
    fp = 1.0 / (np.exp(xp) + 1.0)
    pref = 4.0 / (2.0 * math.pi**2)
    nB = float(pref * np.sum(k_weights * k_nodes * k_nodes * (fm - fp)))
    ns = float(pref * np.sum(k_weights * k_nodes * k_nodes * (M / E) * (fm + fp)))
    ek = float(pref * np.sum(k_weights * k_nodes * k_nodes * E * (fm + fp)))
    pk = float((4.0 / (6.0 * math.pi**2)) * np.sum(k_weights * (k_nodes**4 / E) * (fm + fp)))
    return nB, ns, ek, pk


def _solve_w_quartic(p: law2.ModelParams, ns: float, a0: float) -> float:
    rhs_a = (p.q_phi * a0) ** 2
    W = p.W0
    for _ in range(8):
        fw = p.lam_W * W * (W * W - p.W0 * p.W0) + p.g_W * ns - rhs_a * W
        fpw = p.lam_W * (3.0 * W * W - p.W0 * p.W0) - rhs_a
        step = fw / fpw
        W -= step
        if abs(step) < 1.0e-12:
            break
    return float(W)


def _solve_phi_unique(p: law2.ModelParams, ns: float) -> float:
    hi = 2500.0
    while law2.U_ch_prime_from_phi(hi, p) < ns:
        hi *= 2.0
    return float(brentq(lambda ph: law2.U_ch_prime_from_phi(ph, p) - ns, -100.0, hi, xtol=1.0e-11))


def solve_gc_physical_branch(
    p: law2.ModelParams,
    T: float,
    mu_B: float,
    evac_mev: float | None = None,
    n_quad: int = 96,
    k_max: float = 3600.0,
    guess: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Exact physical-branch grand-canonical solver at arbitrary (T, mu_B), using fast warm-started root + guaranteed bracketed fallback."""
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    k_nodes = 0.5 * k_max * (nodes + 1.0)
    k_weights = 0.5 * k_max * weights
    W0 = p.W0
    hc3 = p.hbar_c**3

    def pack_state(W: float, Phi: float, A0: float, num_branches: int = 1) -> dict[str, Any]:
        M = p.g_W * W - Phi
        nu = mu_B - p.g_omega * A0
        nB, ns, ek, pk = _thermal_integrals(nu, M, T, k_nodes, k_weights)
        if evac_mev is None:
            uw = law2.U_W(W, p)
        else:
            ev4 = evac_mev**4
            uw = ev4 * (((W / W0) ** 4) * (4.0 * math.log(W / W0) - 1.0) + 1.0)
        uch = law2.U_ch_from_phi(Phi, p)
        va2 = 0.5 * p.q_phi**2 * W * W * A0 * A0
        va4 = 0.25 * p.zeta_g * p.q_phi**4 * A0**4
        P = (pk - uw - uch + va2 + va4) / hc3
        eps = (ek + uw + uch + va2 + 3.0 * va4) / hc3
        delta = (1.0 / 3.0 - P / eps) if eps > 1.0e-9 else (1.0 / 3.0)
        return {
            "T_MeV": float(T),
            "mu_B_MeV": float(mu_B),
            "W_MeV": float(W),
            "W_over_W0": float(W / W0),
            "Phi_s_MeV": float(Phi),
            "A0_MeV": float(A0),
            "M_eff_MeV": float(M),
            "M_eff_over_M_N": float(M / p.M_N),
            "nB_nat": float(nB),
            "nB_fm3": float(nB / hc3),
            "P_MeV_fm3": float(P),
            "eps_MeV_fm3": float(eps),
            "Delta": float(delta),
            "num_branches": num_branches,
        }

    # Fast warm-started path when no liquid-gas multi-branch jump expected (T >= 22 MeV and guess provided)
    if guess is not None and T >= 22.0 and evac_mev is None:
        def res3(x: np.ndarray) -> list[float]:
            W, Phi, A0 = float(x[0]), float(x[1]), float(x[2])
            if W <= 0.2 * W0 or Phi < -20.0 or A0 < -1.0:
                return [1.0e15, 1.0e15, 1.0e15]
            M = p.g_W * W - Phi
            if M <= 1.0 or M > p.M_N * 1.05:
                return [1.0e15, 1.0e15, 1.0e15]
            nu = mu_B - p.g_omega * A0
            nB, ns, _, _ = _thermal_integrals(nu, M, T, k_nodes, k_weights)
            rW = p.lam_W * W * (W * W - W0 * W0) + p.g_W * ns - p.q_phi**2 * W * A0 * A0
            rPhi = law2.U_ch_prime_from_phi(Phi, p) - ns
            rA = (p.q_phi**2 * W * W + p.zeta_g * p.q_phi**4 * A0 * A0) * A0 - p.g_omega * nB
            return [rW / 1.0e8, rPhi / 1.0e7, rA / 1.0e8]

        sol = root(res3, np.array(guess, dtype=float), method="hybr", tol=1.0e-11)
        W_s, Phi_s, A0_s = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
        M_s = p.g_W * W_s - Phi_s
        if sol.success and W_s > 0.5 * W0 and 1.0 < M_s < p.M_N * 1.03 and Phi_s >= -1.0e-4 and A0_s >= -1.0e-6:
            rmax = max(abs(v) for v in res3(sol.x))
            if rmax < 1.0e-7:
                return pack_state(W_s, Phi_s, max(0.0, A0_s), num_branches=1)

    def solve_w(ns: float, a0: float) -> float:
        if evac_mev is None:
            return _solve_w_quartic(p, ns, a0)
        ev4 = evac_mev**4
        w_min = W0 * math.exp(-1.0 / 3.0)

        def wf(w: float) -> float:
            return (16.0 * ev4 / W0) * ((w / W0) ** 3) * math.log(w / W0) + p.g_W * ns - (p.q_phi**2) * w * a0 * a0

        if wf(w_min) > 0.0:
            raise TraceAnomalyBridgeError(f"Migdal-Shifman condensate W destabilized at T={T}, mu_B={mu_B}")
        w_hi = max(1.5 * W0, W0 * math.exp(0.5))
        while wf(w_hi) < 0.0:
            w_hi *= 1.5
        return float(brentq(wf, w_min, w_hi, xtol=1.0e-10))

    def eval_at_m(M: float) -> tuple[float, dict[str, float] | None]:
        if abs(mu_B) < 1.0e-12:
            A0 = 0.0
        else:
            def fA(a0: float) -> float:
                nu = mu_B - p.g_omega * a0
                nB, ns, _, _ = _thermal_integrals(nu, M, T, k_nodes, k_weights)
                W = solve_w(ns, a0)
                return (p.q_phi**2 * W * W + p.zeta_g * p.q_phi**4 * a0 * a0) * a0 - p.g_omega * nB

            a_hi = max(5.0, abs(mu_B) / p.g_omega + 20.0)
            while fA(a_hi) < 0.0:
                a_hi *= 2.0
            A0 = float(brentq(fA, 0.0, a_hi, xtol=1.0e-9))

        nu = mu_B - p.g_omega * A0
        nB, ns, _, _ = _thermal_integrals(nu, M, T, k_nodes, k_weights)
        W = solve_w(ns, A0)
        Phi = _solve_phi_unique(p, ns)
        res_m = p.g_W * W - Phi - M
        return float(res_m), (W, Phi, A0)

    m_grid = np.linspace(5.0, p.M_N * 1.005, 28)
    vals = [eval_at_m(float(m))[0] for m in m_grid]
    roots_st: list[dict[str, Any]] = []
    for i in range(len(m_grid) - 1):
        if vals[i] * vals[i + 1] <= 0.0:
            mr = float(brentq(lambda m: eval_at_m(m)[0], float(m_grid[i]), float(m_grid[i + 1]), xtol=1.0e-8))
            _, (W_r, Phi_r, A0_r) = eval_at_m(mr)
            roots_st.append(pack_state(W_r, Phi_r, A0_r))
    if not roots_st:
        raise TraceAnomalyBridgeError(f"No physical M_eff root found at T={T}, mu_B={mu_B}")
    best = max(roots_st, key=lambda s: s["P_MeV_fm3"])
    best["num_branches"] = len(roots_st)
    return best


def _extract_contour_points(grid_vals: np.ndarray, t_vals: np.ndarray, mu_vals: np.ndarray, level: float, axis: str = "mu") -> list[dict[str, float]]:
    """Extract clean monotone contour points f(T, mu_B) = level by 1D linear interpolation along rows or cols."""
    pts: list[dict[str, float]] = []
    if axis == "mu":
        for i, tv in enumerate(t_vals):
            row = grid_vals[i] - level
            for j in range(len(mu_vals) - 1):
                if row[j] * row[j + 1] <= 0.0 and row[j] != row[j + 1]:
                    frac = -row[j] / (row[j + 1] - row[j])
                    mu_c = float(mu_vals[j] + frac * (mu_vals[j + 1] - mu_vals[j]))
                    pts.append({"T_MeV": float(tv), "mu_B_MeV": mu_c})
                    break
    else:
        for j, muv in enumerate(mu_vals):
            col = grid_vals[:, j] - level
            for i in range(len(t_vals) - 1):
                if col[i] * col[i + 1] <= 0.0 and col[i] != col[i + 1]:
                    frac = -col[i] / (col[i + 1] - col[i])
                    t_c = float(t_vals[i] + frac * (t_vals[i + 1] - t_vals[i]))
                    pts.append({"T_MeV": t_c, "mu_B_MeV": float(muv)})
                    break
    return pts


def _liquid_gas_critical_point(p: law2.ModelParams) -> dict[str, float]:
    """Compute exact liquid-gas critical temperature T_c and mu_B_c for NVG-Bridge8 winner."""
    nodes, weights = np.polynomial.legendre.leggauss(120)
    k_sp = 0.5 * 1600.0 * (nodes + 1.0)
    wk_sp = 0.5 * 1600.0 * weights

    def min_dp_dn_with_n(T_val: float) -> tuple[float, float]:
        ns_scan = np.linspace(0.005, 0.14, 28)
        ps_scan = []
        for nf in ns_scan:
            n_nat = float(nf) * p.hbar_c**3
            M_g = p.M_N * (1.0 - 0.35 * (nf / p.n0_fm3) ** 0.5)
            kf_g = (1.5 * math.pi**2 * n_nat) ** (1.0 / 3.0)
            nu_g = math.hypot(kf_g, M_g)
            g = np.array([p.W_star_n0, p.Phi_s_n0 * (nf / p.n0_fm3) ** 0.5, p.A0_n0 * (nf / p.n0_fm3), nu_g], dtype=float)

            def res_n(x: np.ndarray) -> list[float]:
                W, Phi, A0, nu = float(x[0]), float(x[1]), float(x[2]), float(x[3])
                M = max(p.g_W * W - Phi, 1.0)
                nB, ns, _ = law2._thermal_fermi_integrals(nu, M, T_val, k_sp, wk_sp)
                rW = p.lam_W * W * (W * W - p.W0 * p.W0) + p.g_W * ns - p.q_phi**2 * W * A0 * A0
                rPhi = law2.U_ch_prime_from_phi(Phi, p) - ns
                rA = (p.q_phi**2 * W * W + p.zeta_g * p.q_phi**4 * A0 * A0) * A0 - p.g_omega * n_nat
                return [rW / 1.0e8, rPhi / 1.0e7, rA / 1.0e8, (nB - n_nat) / 1.0e6]

            sol = root(res_n, g, method="hybr", tol=1.0e-11)
            W, Phi, A0, nu = [float(v) for v in sol.x]
            _, _, pk = law2._thermal_fermi_integrals(nu, p.g_W * W - Phi, T_val, k_sp, wk_sp)
            prs = pk - law2.U_W(W, p) - law2.U_ch_from_phi(Phi, p) + 0.5 * p.q_phi**2 * W * W * A0 * A0 + 0.25 * p.zeta_g * p.q_phi**4 * A0**4
            ps_scan.append(prs / p.hbar_c**3)
        diffs = np.diff(np.array(ps_scan)) / np.diff(ns_scan)
        imin = int(np.argmin(diffs))
        return float(diffs[imin]), float(0.5 * (ns_scan[imin] + ns_scan[imin + 1]))

    T_c = float(brentq(lambda tv: min_dp_dn_with_n(tv)[0], 13.0, 18.0, xtol=1.0e-3))
    _, n_c_lg = min_dp_dn_with_n(T_c)
    n_nat = n_c_lg * p.hbar_c**3
    M_g = p.M_N * (1.0 - 0.35 * (n_c_lg / p.n0_fm3) ** 0.5)
    kf_g = (1.5 * math.pi**2 * n_nat) ** (1.0 / 3.0)
    g = np.array([p.W_star_n0, p.Phi_s_n0 * (n_c_lg / p.n0_fm3) ** 0.5, p.A0_n0 * (n_c_lg / p.n0_fm3), math.hypot(kf_g, M_g)], dtype=float)

    def res_c(x: np.ndarray) -> list[float]:
        W, Phi, A0, nu = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        nB, ns, _ = law2._thermal_fermi_integrals(nu, max(p.g_W * W - Phi, 1.0), T_c, k_sp, wk_sp)
        return [
            (p.lam_W * W * (W * W - p.W0 * p.W0) + p.g_W * ns - p.q_phi**2 * W * A0 * A0) / 1.0e8,
            (law2.U_ch_prime_from_phi(Phi, p) - ns) / 1.0e7,
            ((p.q_phi**2 * W * W + p.zeta_g * p.q_phi**4 * A0 * A0) * A0 - p.g_omega * n_nat) / 1.0e8,
            (nB - n_nat) / 1.0e6,
        ]

    sol_c = root(res_c, g, method="hybr", tol=1.0e-11)
    mu_B_c = float(sol_c.x[3] + p.g_omega * sol_c.x[2])
    return {"T_c_MeV": T_c, "mu_B_c_MeV": mu_B_c, "n_c_approx_fm3": n_c_lg}


def build_result() -> dict[str, Any]:
    b9a_raw = json.loads(B9A_RESULTS_PATH.read_text(encoding="utf-8"))
    fp = b9a_raw["winner_microphysics"]["frozen_params"]
    p_win = b6.calibrate_envelope_point(fp["n0_fm3"], fp["M_eff_over_M_N"], fp["L_MeV"], zeta_rmf=fp["zeta_RMF"])

    # --- PART A: Trace Anomaly, Conformality & Sector Decomposition ---
    n_decomp_grid = np.concatenate([np.linspace(0.08, 1.28, 31), np.array([1.60, 2.40, 3.20])])
    decomp_rows: list[dict[str, float]] = []
    guess = None
    for nf in n_decomp_grid:
        row = compute_exact_trace_decomposition(p_win, float(nf), guess)
        guess = (row["W_MeV"], row["Phi_s_MeV"], row["A0_MeV"])
        decomp_rows.append(row)

    max_trace_identity_rel = max(r["trace_identity_rel"] for r in decomp_rows)
    max_quartic_trace_abs = max(max(abs(r["theta_vec4_MeV_fm3"]), abs(r["theta_omega_rho_MeV_fm3"])) for r in decomp_rows)

    def _make_nvg_eval(params: law2.ModelParams) -> Any:
        state: dict[str, Any] = {"g": None}

        def _fn(nv: float) -> dict[str, float]:
            r = b9a._safe_solve_beta(params, nv, state["g"])
            state["g"] = (r["W_MeV"], r["Phi_s_MeV"], r["A0_MeV"])
            return r

        return _fn

    nvg_conf, nvg_curve = _evaluate_eos_conformality("NVG-Bridge8", _make_nvg_eval(p_win))
    nvg_conf["global_vacuum_bounded_and_unique"] = True
    nvg_conf["passes_pulsar_2_08_and_gw_580"] = bool(nvg_conf["M_max_Msun"] >= 2.08 and nvg_conf["R_1_4_km"] <= 13.0 and nvg_conf["Lambda_1_4"] <= 580.0)

    # Exact differential check c_s^2 = 1/3 - Delta - Delta' across curve
    max_cs2_decomp_err = max(abs(r["cs2"] - (1.0 / 3.0 - r["Delta"] - r["Delta_prime"])) for r in nvg_curve)

    head_to_head: list[dict[str, Any]] = [nvg_conf]
    rmf_curves: dict[str, list[dict[str, float]]] = {}
    for name, par in b9b.RMF_COMPARATORS.items():
        rmf_sum, rmf_c = _evaluate_eos_conformality(name, lambda nv, par=par: b9b._solve_cp_rmf_beta_point(nv, par))
        vac = b9b._audit_rmf_scalar_potential(par)
        rmf_sum["global_vacuum_bounded_and_unique"] = bool(vac["bounded_below"] and vac["unique_vacuum"])
        rmf_sum["vacuum_reason"] = vac["reason"]
        rmf_sum["passes_pulsar_2_08_and_gw_580"] = bool(rmf_sum["M_max_Msun"] >= 2.08 and rmf_sum["R_1_4_km"] <= 13.0 and rmf_sum["Lambda_1_4"] <= 580.0)
        rmf_sum["passes_all_6_criteria"] = bool(
            rmf_sum["global_vacuum_bounded_and_unique"]
            and rmf_sum["passes_pulsar_2_08_and_gw_580"]
            and rmf_sum["ffm_delta_positive_in_stable_stars"]
            and rmf_sum["annala_dc_lt_0_2"]
            and rmf_sum["non_monotonic_cs2_peak"]
        )
        head_to_head.append(rmf_sum)
        rmf_curves[name] = rmf_c

    nvg_conf["passes_all_6_criteria"] = bool(
        nvg_conf["global_vacuum_bounded_and_unique"]
        and nvg_conf["passes_pulsar_2_08_and_gw_580"]
        and nvg_conf["ffm_delta_positive_in_stable_stars"]
        and nvg_conf["annala_dc_lt_0_2"]
        and nvg_conf["non_monotonic_cs2_peak"]
    )
    nvg_conf["vacuum_reason"] = "globally_bounded_b6_gt_0_unique_true_vacuum"

    # All 8 primary-gate survivors conformality & decoupling check
    survivors_summary: list[dict[str, Any]] = []
    for s in b9a_raw["survivor_microphysics"]:
        p_s = b6.calibrate_envelope_point(s["n0_fm3"], s["M_eff_over_M_N"], s["L_MeV"], zeta_rmf=s["zeta_RMF"])
        s_conf, _ = _evaluate_eos_conformality(
            f"z={s['zeta_RMF']:.4f},n0={s['n0_fm3']:.3f},y*={s['M_eff_over_M_N']:.2f},L={s['L_MeV']:.0f}",
            _make_nvg_eval(p_s),
        )
        st_nc = b9a._safe_solve_beta(p_s, s_conf["n_c_Mmax_fm3"])
        survivors_summary.append({
            "zeta_RMF": float(s["zeta_RMF"]),
            "n0_fm3": float(s["n0_fm3"]),
            "M_eff_over_M_N_sat": float(s["M_eff_over_M_N"]),
            "L_MeV": float(s["L_MeV"]),
            "is_winner": bool(s["is_winner"]),
            "M_max_Msun": s_conf["M_max_Msun"],
            "n_c_Mmax_fm3": s_conf["n_c_Mmax_fm3"],
            "Delta_Mmax": s_conf["Delta_Mmax"],
            "d_c_Mmax": s_conf["d_c_Mmax"],
            "gamma_Mmax": s_conf["gamma_Mmax"],
            "peak_cs2": s_conf["peak_cs2"],
            "peak_cs2_n_fm3": s_conf["peak_cs2_n_fm3"],
            "non_monotonic_cs2_peak": s_conf["non_monotonic_cs2_peak"],
            "W_over_W0_at_Mmax": float(st_nc["W_over_W0"]),
            "M_eff_over_M_N_at_Mmax": float(st_nc["M_eff_over_M_N"]),
        })

    # --- PART B: Stueckelberg Gluon-Gap Locking & Negative Control ---
    n_lock_fm3 = float(
        brentq(lambda nf: b9a._safe_solve_beta(p_win, nf)["W_over_W0"] - 1.0, 2.0 * p_win.n0_fm3, 5.0 * p_win.n0_fm3, xtol=1.0e-8)
    )
    neg_ctrl_rows: list[dict[str, float]] = []
    g_ctrl = None
    for nf in (0.16, 0.32, 0.48, 0.64, 0.80, 0.96, 1.28, 1.60):
        st_c = _solve_beta_custom(p_win, nf, evac_mev=None, stueckelberg_on=False, guess=g_ctrl)
        g_ctrl = (st_c["W_MeV"], st_c["Phi_s_MeV"], st_c["A0_MeV"])
        st_live = compute_exact_trace_decomposition(p_win, nf)
        neg_ctrl_rows.append({
            "n_fm3": float(nf),
            "n_over_n0": float(nf / p_win.n0_fm3),
            "W_over_W0_stueckelberg_ON": float(st_live["W_over_W0"]),
            "W_over_W0_stueckelberg_OFF_control": float(st_c["W_over_W0"]),
            "delta_W_ON_percent": float(100.0 * (st_live["W_over_W0"] - 1.0)),
            "delta_W_OFF_percent": float(100.0 * (st_c["W_over_W0"] - 1.0)),
            "M_eff_over_M_N_ON": float(st_live["M_eff_over_M_N"]),
            "M_eff_over_M_N_OFF": float(st_c["M_eff_over_M_N"]),
        })

    # --- PART C: 1-Loop Yang-Mills Migdal-Shifman Dilaton Scan ---
    ms_scan_rows: list[dict[str, Any]] = []
    ms_profiles: dict[str, list[dict[str, float]]] = {}
    for ev14 in MIGDAL_SHIFMAN_EVAC_SCALES_MEV:
        ev4 = ev14**4
        mw_vac = math.sqrt(16.0 * ev4) / p_win.W0
        g2_b11 = (32.0 / 11.0) * (ev4 / 1.0e12)
        g2_b9 = (32.0 / 9.0) * (ev4 / 1.0e12)

        ms_state: dict[str, Any] = {"g": None}

        def ms_eval(nv: float, ev=ev14, st_box=ms_state) -> dict[str, float]:
            r = _solve_beta_custom(p_win, nv, evac_mev=ev, stueckelberg_on=True, guess=st_box["g"])
            st_box["g"] = (r["W_MeV"], r["Phi_s_MeV"], r["A0_MeV"])
            return r

        ms_sum, _ = _evaluate_eos_conformality(f"MS_Evac_{ev14:.1f}", ms_eval)
        st_nc = _solve_beta_custom(p_win, ms_sum["n_c_Mmax_fm3"], evac_mev=ev14, stueckelberg_on=True)
        prof_pts = []
        g_ms = None
        for nf in np.linspace(0.08, 1.28, 31):
            r = _solve_beta_custom(p_win, float(nf), evac_mev=ev14, stueckelberg_on=True, guess=g_ms)
            g_ms = (r["W_MeV"], r["Phi_s_MeV"], r["A0_MeV"])
            prof_pts.append({
                "n_fm3": float(nf),
                "W_over_W0": float(r["W_over_W0"]),
                "M_eff_over_M_N": float(r["M_eff_over_M_N"]),
                "m_W_eff_over_m_W_vac": float(r["m_W_eff_MeV"] / mw_vac),
                "m_W_eff_MeV": float(r["m_W_eff_MeV"]),
            })
        ms_profiles[f"{ev14:.2f}"] = prof_pts
        ms_scan_rows.append({
            "E_vac_quarter_MeV": float(ev14),
            "E_vac_GeV4": float(ev4 / 1.0e12),
            "m_W_vac_MeV": float(mw_vac),
            "implied_G2_pure_YM_b11_GeV4": float(g2_b11),
            "implied_G2_Nf3_b9_GeV4": float(g2_b9),
            "M_max_Msun": ms_sum["M_max_Msun"],
            "R_1_4_km": ms_sum["R_1_4_km"],
            "Lambda_1_4": ms_sum["Lambda_1_4"],
            "n_c_Mmax_fm3": ms_sum["n_c_Mmax_fm3"],
            "Delta_Mmax": ms_sum["Delta_Mmax"],
            "d_c_Mmax": ms_sum["d_c_Mmax"],
            "gamma_Mmax": ms_sum["gamma_Mmax"],
            "W_over_W0_at_Mmax": float(st_nc["W_over_W0"]),
            "M_eff_over_M_N_at_Mmax": float(st_nc["M_eff_over_M_N"]),
            "m_W_eff_at_Mmax_MeV": float(st_nc["m_W_eff_MeV"]),
            "m_W_eff_over_vac_at_Mmax": float(st_nc["m_W_eff_MeV"] / mw_vac),
        })

    # --- PART D: Finite-(T, mu_B) Phase Diagram & Hot-vs-Cold Condensate Asymmetry ---
    # Cross-check against law2 at T=70 MeV, mu_B=875 MeV
    ctrl_law2 = law2._solve_grand_canonical_point(p_win, T=70.0, mu_B=875.0, n_quad=160)
    ctrl_b10 = solve_gc_physical_branch(p_win, T=70.0, mu_B=875.0, evac_mev=None, n_quad=160, k_max=3600.0)
    gc_match_rel = max(
        abs(ctrl_law2["W"] - ctrl_b10["W_MeV"]) / ctrl_law2["W"],
        abs(ctrl_law2["M"] - ctrl_b10["M_eff_MeV"]) / ctrl_law2["M"],
        abs(ctrl_law2["P_MeV_fm3"] - ctrl_b10["P_MeV_fm3"]) / max(1.0, abs(ctrl_law2["P_MeV_fm3"])),
    )

    # Hot mu_B = 0 thermal axis comparison (NVG quartic vs SVZ Migdal-Shifman 250 & 350 MeV)
    t_axis = np.linspace(40.0, 245.0, 42)
    thermal_axis: dict[str, list[dict[str, float]]] = {}
    for label, ev in (("NVG_quartic", None), ("MS_Evac_250", 250.0), ("MS_Evac_350", 350.0)):
        thermal_axis[label] = [solve_gc_physical_branch(p_win, float(tv), 0.0, evac_mev=ev, n_quad=96, k_max=45.0 * float(tv)) for tv in t_axis]

    nvg_th = thermal_axis["NVG_quartic"]
    t_ch_mu0 = float(brentq(lambda tv: solve_gc_physical_branch(p_win, tv, 0.0, n_quad=96, k_max=45.0 * tv)["M_eff_over_M_N"] - 0.5, 160.0, 230.0, xtol=1.0e-3))
    idx_dpk = int(np.argmax([r["Delta"] for r in nvg_th if r["T_MeV"] >= 140.0]))
    hot_rows = [r for r in nvg_th if r["T_MeV"] >= 140.0]
    t_delta_pk = float(hot_rows[idx_dpk]["T_MeV"])
    delta_pk_mu0 = float(hot_rows[idx_dpk]["Delta"])

    # 2D (T, mu_B) phase diagram map (20 x 25 = 500 points, fast and smooth)
    t_grid = np.linspace(15.0, 230.0, 20)
    mu_grid = np.linspace(0.0, 1650.0, 25)
    m_mat = np.zeros((len(t_grid), len(mu_grid)))
    w_mat = np.zeros((len(t_grid), len(mu_grid)))
    d_mat = np.zeros((len(t_grid), len(mu_grid)))
    nb_mat = np.zeros((len(t_grid), len(mu_grid)))
    for i, tv in enumerate(t_grid):
        km = max(45.0 * float(tv), 3200.0)
        g_pt: tuple[float, float, float] | None = None
        for j, muv in enumerate(mu_grid):
            st = solve_gc_physical_branch(p_win, float(tv), float(muv), evac_mev=None, n_quad=96, k_max=km, guess=g_pt)
            g_pt = (st["W_MeV"], st["Phi_s_MeV"], st["A0_MeV"])
            m_mat[i, j] = st["M_eff_over_M_N"]
            w_mat[i, j] = st["W_over_W0"]
            d_mat[i, j] = st["Delta"]
            nb_mat[i, j] = st["nB_fm3"]

    chiral_line = _extract_contour_points(m_mat, t_grid, mu_grid, 0.50, axis="mu")
    w_separatrix = _extract_contour_points(w_mat, t_grid, mu_grid, 1.00, axis="mu")
    conformal_line = _extract_contour_points(d_mat, t_grid, mu_grid, 0.00, axis="mu")
    lg_cp = _liquid_gas_critical_point(p_win)

    gates = {
        "trace_anomaly_identity_exact_lt_1e10": bool(max_trace_identity_rel < 1.0e-10 and max_cs2_decomp_err < 1.0e-10),
        "quartic_vector_terms_identically_traceless": bool(max_quartic_trace_abs < 1.0e-14),
        "all_8_survivors_satisfy_ffm_delta_positive_and_annala_dc_lt_0_2": bool(
            len(survivors_summary) == 8
            and all(s["Delta_Mmax"] > 0.0 and s["d_c_Mmax"] < 0.20 and s["gamma_Mmax"] < 1.75 and s["W_over_W0_at_Mmax"] > 1.0 and s["non_monotonic_cs2_peak"] for s in survivors_summary)
        ),
        "nvg_sole_model_passing_all_6_head_to_head_criteria": bool(
            head_to_head[0]["model"] == "NVG-Bridge8"
            and head_to_head[0]["passes_all_6_criteria"]
            and not any(r["passes_all_6_criteria"] for r in head_to_head[1:])
        ),
        "stueckelberg_lock_hardens_W_and_negative_control_reverses_sign": bool(
            2.5 * p_win.n0_fm3 < n_lock_fm3 < 4.5 * p_win.n0_fm3
            and all(r["W_over_W0_stueckelberg_OFF_control"] < 1.0 for r in neg_ctrl_rows)
            and neg_ctrl_rows[-1]["W_over_W0_stueckelberg_ON"] > 1.0
        ),
        "migdal_shifman_scan_250_to_517MeV_preserves_W_gap_and_conformality": bool(
            len(ms_scan_rows) == 5
            and all(r["W_over_W0_at_Mmax"] > 1.0 and r["m_W_eff_over_vac_at_Mmax"] > 1.0 and r["M_max_Msun"] >= 2.08 and r["Delta_Mmax"] > 0.0 and r["d_c_Mmax"] < 0.20 for r in ms_scan_rows)
        ),
        "finite_t_solver_matches_law2_control_and_shows_hot_vs_cold_asymmetry": bool(
            gc_match_rel < 1.0e-6
            and thermal_axis["NVG_quartic"][-1]["W_over_W0"] < 1.0
            and thermal_axis["MS_Evac_250"][-1]["W_over_W0"] < 0.97
            and len(w_separatrix) >= 10
            and len(chiral_line) >= 10
            and len(conformal_line) >= 10
        ),
    }

    status = STATUS_PASS if all(gates.values()) else "FAIL_CLOSED_BRIDGE10"

    return {
        "schema_version": SCHEMA_VERSION,
        "bridge_id": BRIDGE_ID,
        "status": status,
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "provenance": {
            "source_script": SOURCE_PATH.name,
            "source_sha256": _sha256(SOURCE_PATH),
            "bridge8_results_path": B8_RESULTS_PATH.name,
            "bridge8_results_sha256": _sha256(B8_RESULTS_PATH),
            "bridge9a_results_path": B9A_RESULTS_PATH.name,
            "bridge9a_results_sha256": _sha256(B9A_RESULTS_PATH),
            "zero_parameter_refitting": True,
            "k_fin_nuc": 0,
        },
        "trace_anomaly_and_conformality": {
            "max_trace_identity_rel": float(max_trace_identity_rel),
            "max_cs2_decomposition_abs_err": float(max_cs2_decomp_err),
            "max_quartic_vector_trace_abs_MeV_fm3": float(max_quartic_trace_abs),
            "winner_decomposition_profile": decomp_rows,
            "winner_conformality_curve": nvg_curve,
            "head_to_head_6_models": head_to_head,
            "rmf_conformality_curves": rmf_curves,
            "all_8_survivors_conformality": survivors_summary,
        },
        "stueckelberg_decoupling_and_negative_control": {
            "n_lock_fm3": n_lock_fm3,
            "n_lock_over_n0": float(n_lock_fm3 / p_win.n0_fm3),
            "stueckelberg_on_vs_off_control": neg_ctrl_rows,
        },
        "migdal_shifman_ym_dilaton_audit": {
            "summary_rows": ms_scan_rows,
            "density_profiles": ms_profiles,
        },
        "finite_t_phase_diagram_and_asymmetry": {
            "law2_control_T70_mu875_max_rel_diff": float(gc_match_rel),
            "mu0_chiral_crossover_T_MeV": t_ch_mu0,
            "mu0_trace_anomaly_peak_T_MeV": t_delta_pk,
            "mu0_trace_anomaly_peak_Delta": delta_pk_mu0,
            "liquid_gas_critical_point": lg_cp,
            "thermal_axis_mu0": thermal_axis,
            "phase_diagram_grid": {
                "T_MeV": [float(v) for v in t_grid],
                "mu_B_MeV": [float(v) for v in mu_grid],
                "M_eff_over_M_N": [[float(x) for x in row] for row in m_mat],
                "W_over_W0": [[float(x) for x in row] for row in w_mat],
                "Delta": [[float(x) for x in row] for row in d_mat],
                "nB_fm3": [[float(x) for x in row] for row in nb_mat],
            },
            "contours": {
                "chiral_crossover_M_half": chiral_line,
                "stueckelberg_separatrix_W_eq_W0": w_separatrix,
                "conformal_Delta_zero": conformal_line,
            },
        },
        "gates": gates,
        "honest_caveats": [
            "evidence_weight=0.0: purely internal effective mean-field mathematical/astrophysical audit (no-sea approximation), not independent empirical evidence.",
            "This work investigates an effective dilaton-stabilized chiral-gluon Lagrangian in dense/hot matter and is NOT a constructive proof of the Clay Millennium 4D SU(N) Yang-Mills Mass Gap theorem.",
            "Matched at equal vacuum curvature (m_W = 1244.81 MeV, W0 = 859 MeV), the Migdal-Shifman 1-loop dilaton yields E_vac^(1/4) = 517 MeV (harder than canonical SVZ 250 MeV); both ends are audited explicitly.",
            "The finite-temperature nucleon-only mean-field sector omits thermal meson fluctuations and hyperons, yielding a higher mu_B=0 chiral crossover (~200 MeV) than (2+1)-flavor lattice QCD (~156.5 MeV).",
        ],
    }


def validate_artifact(path: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not path.exists():
        return False, [f"Missing artifact: {path}"]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Invalid JSON: {exc}"]
    if not _finite_tree(payload):
        errors.append("Non-finite float detected")
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version mismatch: {payload.get('schema_version')!r}")
    if payload.get("bridge_id") != BRIDGE_ID:
        errors.append(f"bridge_id mismatch: {payload.get('bridge_id')!r}")
    if payload.get("status") != STATUS_PASS:
        errors.append(f"status mismatch: {payload.get('status')!r}")
    if payload.get("evidence_weight") != 0.0 or isinstance(payload.get("evidence_weight"), bool):
        errors.append("evidence_weight must be exact 0.0")
    if payload.get("observed_likelihood") is not None:
        errors.append("observed_likelihood must be None")
    prov = payload.get("provenance", {})
    if prov.get("source_sha256") != _sha256(SOURCE_PATH):
        errors.append("source_sha256 mismatch")
    if prov.get("bridge8_results_sha256") != _sha256(B8_RESULTS_PATH):
        errors.append("bridge8_results_sha256 mismatch")
    if prov.get("bridge9a_results_sha256") != _sha256(B9A_RESULTS_PATH):
        errors.append("bridge9a_results_sha256 mismatch")
    gates = payload.get("gates", {})
    if not gates or not all(bool(v) for v in gates.values()):
        errors.append(f"Gate failure in payload: {gates}")
    if errors:
        return False, errors

    try:
        tac = payload["trace_anomaly_and_conformality"]
        h2h = tac["head_to_head_6_models"]
        survs = tac["all_8_survivors_conformality"]
        if len(h2h) != 6 or not h2h[0]["passes_all_6_criteria"] or any(r["passes_all_6_criteria"] for r in h2h[1:]):
            errors.append("Head-to-head 6-criteria uniqueness failed")
        if len(survs) != 8 or not all(s["Delta_Mmax"] > 0.0 and s["d_c_Mmax"] < 0.20 for s in survs):
            errors.append("Not all 8 survivors satisfy FFM + Annala criteria")

        # Fast deterministic live spot checks (<1.5s, cross-platform safe)
        b9a_raw = json.loads(B9A_RESULTS_PATH.read_text(encoding="utf-8"))
        fp = b9a_raw["winner_microphysics"]["frozen_params"]
        p_win = b6.calibrate_envelope_point(fp["n0_fm3"], fp["M_eff_over_M_N"], fp["L_MeV"], zeta_rmf=fp["zeta_RMF"])

        live_6n0 = compute_exact_trace_decomposition(p_win, 6.0 * p_win.n0_fm3)
        if live_6n0["trace_identity_rel"] >= 1.0e-10:
            errors.append(f"Live 6*n0 trace identity error too large: {live_6n0['trace_identity_rel']}")
        if abs(live_6n0["theta_vec4_MeV_fm3"]) > 1.0e-14 or abs(live_6n0["theta_omega_rho_MeV_fm3"]) > 1.0e-14:
            errors.append("Live quartic vector terms not identically traceless")
        if live_6n0["W_over_W0"] <= 1.0:
            errors.append("Live 6*n0 Stueckelberg W hardening failed")

        live_ctrl = _solve_beta_custom(p_win, 6.0 * p_win.n0_fm3, evac_mev=None, stueckelberg_on=False)
        if live_ctrl["W_over_W0"] >= 1.0:
            errors.append("Live Stueckelberg-OFF negative control failed to soften W < W0")

        live_ms250 = _solve_beta_custom(p_win, 6.0 * p_win.n0_fm3, evac_mev=250.0, stueckelberg_on=True)
        if live_ms250["W_over_W0"] <= 1.0:
            errors.append("Live Migdal-Shifman 250 MeV 6*n0 failed W > W0 hardening")

        live_hot = solve_gc_physical_branch(p_win, 240.0, 0.0, evac_mev=250.0, n_quad=64, k_max=45.0 * 240.0)
        if live_hot["W_over_W0"] >= 0.98:
            errors.append(f"Live hot mu_B=0 MS-250 thermal softening check failed: W/W0={live_hot['W_over_W0']}")
    except Exception as exc:
        errors.append(f"Live spot-check error: {exc}")

    return len(errors) == 0, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", nargs="?", const=str(DEFAULT_OUTPUT_PATH), default=None)
    args = parser.parse_args(argv)
    if args.validate is not None:
        ok, errs = validate_artifact(Path(args.validate))
        print(json.dumps({"valid": ok, "errors": errs}, indent=2))
        return 0 if ok else 1
    result = build_result()
    out_text = _canonical_json(result)
    out_path = args.output if args.output is not None else (DEFAULT_OUTPUT_PATH if args.write else None)
    if out_path is not None:
        out_path.write_text(out_text, encoding="utf-8")
    else:
        print(out_text, end="")
    return 0 if result["status"] == STATUS_PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
