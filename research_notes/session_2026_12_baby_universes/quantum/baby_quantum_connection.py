#!/usr/bin/env python3
"""Quantum connection channels between NVG baby universes, their parent, and siblings.

Channels computed with frozen NVG scales only (no new continuous parameters):
  Part 1  Euclidean wormholes / Coleman alpha-parameters (Giddings-Strominger action, Gauss law,
          dilaton no-go, axion-dilaton bound b_c, massive-dilaton freezing scale).
  Part 2  Entanglement with Hawking radiation: closed-form Hayward Page curve, capacity bound,
          tripartite (radiation / black hole / baby) Haar model, island estimate.
  Part 3  Sibling babies: mutual information under bath mixing, heralded swapping, vacuum tail.
  Part 4  Observable imprint in our universe.

Run:  cd /home/user/vmf && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=verification \
      .venv-research/bin/python -B research_notes/session_2026_12_baby_universes/quantum/baby_quantum_connection.py
Writes only into this folder (partial_results.json after every part, result.json at the end).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "verification"))

import nvg_frontier4_hayward_qnm_shadow_lisa as f4  # noqa: E402  (read-only import)
import nvg_frontier15_baby_universe_israel_larged as f15  # noqa: E402
import nvg_frontier22_hayward_hawking_page_remnants as f22  # noqa: E402

PARTIAL = HERE / "partial_results.json"
LN2 = math.log(2.0)
LN10 = math.log(10.0)

# ---------------------------------------------------------------- constants
HBARC_GEV_M = 0.1973269804e-15          # GeV * m
C_M_S = f22.C_M_S
G_SI = f22.G_N_SI
HBAR = f22.HBAR_J_S
K_B = f22.K_B_J_K
M_SUN_KG = f22.M_SUN_KG
YR_S = f22.YR_S
M_PL_GEV = 1.0 / math.sqrt(f4.G_N_MEV_M2) / 1.0e3      # non-reduced Planck mass, GeV
M_P_GEV = M_PL_GEV / math.sqrt(8.0 * math.pi)            # reduced Planck mass, GeV
W0_GEV = f4.W0_MEV / 1.0e3
LAM = f4.LAM_W
M_W_GEV = math.sqrt(2.0 * LAM) * W0_GEV
RHO_C_GEV4 = 0.25 * LAM * W0_GEV**4

ELL_KM = f22._ell_nvg_km()
ELL_M = ELL_KM * 1.0e3
ELL_GEVINV = ELL_M / HBARC_GEV_M
LP_M = f22.L_PLANCK_KM * 1.0e3
S_DS = math.pi * ELL_M**2 / LP_M**2                       # Gibbons-Hawking entropy of the core
S_REM = 3.0 * S_DS                                         # extremal Hayward remnant (r_+ = sqrt3 ell)
M_CRIT = (ELL_KM / f4.EXTREMAL_L_TILDE) / f4.M_SUN_KM
F15 = json.loads((ROOT / "verification" / "nvg_frontier15_baby_universe_israel_larged_results.json").read_text())
F22 = json.loads((ROOT / "verification" / "nvg_frontier22_hayward_hawking_page_remnants_results.json").read_text())
M_BABY = F15["part_a_israel_baby_universe"]["thin_wall_QCD_benchmark"]["M_baby_Msun"]
X_PINCH = F15["part_a_israel_baby_universe"]["thin_wall_QCD_benchmark"]["x_pinch_over_ell_at_threshold"]
BETA = 4.0 / 3.0            # Frontier-22 Page factor (thermal radiation entropy per dE/T)
BETA_PAGE2013 = 1.4847      # Page (1976/2013) photons+gravitons, used only as a textbook check

RESULTS: dict = {}


def dump_partial() -> None:
    PARTIAL.write_text(json.dumps(RESULTS, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def log10_exp_minus(s: float) -> float:
    """log10 of exp(-s)."""
    return -s / LN10


# ======================================================================= PART 0
def part0_anchors() -> dict:
    ell_from_rho = math.sqrt(3.0) * M_P_GEV / math.sqrt(RHO_C_GEV4) * HBARC_GEV_M / 1.0e3
    out = {
        "W0_GeV": W0_GEV, "lambda_W": LAM, "m_W_GeV": M_W_GEV, "rho_c_GeV4": RHO_C_GEV4,
        "M_Pl_GeV_nonreduced": M_PL_GEV, "M_p_GeV_reduced": M_P_GEV,
        "ell_NVG_km": ELL_KM, "ell_NVG_km_from_sqrt3_Mp_over_sqrt_rho_c": ell_from_rho,
        "S_dS_core_nats": S_DS, "S_dS_core_bits": S_DS / LN2,
        "S_dS_core_frontier15": F15["part_b_entropy_cycle_vs_branching_tree"]["S_dS_core"],
        "S_remnant_nats": S_REM, "S_remnant_frontier22": F22["nvg_hayward_scales"]["S_BH_remnant_exact"],
        "M_crit_Msun": M_CRIT, "M_baby_threshold_Msun": M_BABY, "x_pinch_over_ell": X_PINCH,
        "Schwarzschild_radius_at_M_baby_over_ell": 2.0 * M_BABY * f4.M_SUN_KM / ELL_KM,
    }
    out["anchor_checks_pass"] = bool(
        abs(out["ell_NVG_km_from_sqrt3_Mp_over_sqrt_rho_c"] / ELL_KM - 1) < 1e-6
        and abs(out["S_dS_core_frontier15"] / S_DS - 1) < 1e-6
        and abs(out["S_remnant_frontier22"] / S_REM - 1) < 1e-9
        and abs(out["Schwarzschild_radius_at_M_baby_over_ell"] - 1.0) < 1e-9
    )
    return out


# ======================================================================= PART 1
def gs_a0(n: float, f: float, mp: float = 1.0) -> float:
    """GS throat radius: a0^4 = n^2 / (24 pi^4 f^2 M_p^2) (reduced M_p)."""
    return (n * n / (24.0 * math.pi**4 * f * f * mp * mp)) ** 0.25


def gs_full_action_task(n: float, f_gev: float) -> float:
    """Task formula S_full = sqrt(3 pi/16) n M_Pl / f with non-reduced M_Pl."""
    return math.sqrt(3.0 * math.pi / 16.0) * n * M_PL_GEV / f_gev


def part1_wormholes() -> dict:
    out: dict = {}
    # ---- V1: minisuperspace normalisation on Euclidean S^4 (M_p = 1, ell = 1)
    def s4_integrand(t: float) -> float:
        a, ap = math.sin(t), math.cos(t)
        return a * ap * ap + a - a**3
    val, _ = quad(s4_integrand, 0.0, math.pi, epsabs=0.0, epsrel=1e-13)
    s4 = -6.0 * math.pi**2 * val
    out["V1_S4_action_over_minus_S_GH"] = s4 / (-8.0 * math.pi**2)

    # ---- V2: GS half-wormhole action (M_p = f = n = 1) vs (sqrt6 pi/4)
    a0 = gs_a0(1.0, 1.0)
    big = 1.0e4 * a0
    diff, _ = quad(lambda a: a * (math.sqrt(max(0.0, 1.0 - a0**4 / a**4)) - 1.0), a0, big, epsabs=0.0, epsrel=1e-10, limit=400)
    tail = -a0**4 / (4.0 * big**2)
    bracket = diff + tail - 0.5 * a0**2             # [int a a'^2 dtau]_wh - [..]_flat
    s_half_num = -12.0 * math.pi**2 * bracket
    s_half_formula = math.sqrt(6.0) * math.pi / 4.0
    out["V2_GS_half_action_numeric"] = s_half_num
    out["V2_GS_half_action_formula_sqrt6pi_over4"] = s_half_formula
    out["V2_task_formula_equals_full_wormhole"] = math.sqrt(3 * math.pi / 16) * math.sqrt(8 * math.pi) / (math.sqrt(6) * math.pi / 2)
    # second Einstein equation consistency: a'' = 2 a0^4/a^5 must equal q^2/(3 Mp^2 f^2 a^5), q = n/(2 pi^2)
    q = 1.0 / (2.0 * math.pi**2)
    out["V2_einstein_second_eq_ratio"] = (2.0 * a0**4) / (q * q / 3.0)

    # ---- V3: geodesic length and the published axion-dilaton bound b_c = 2 sqrt(2/3)
    def len_integrand(a: float) -> float:
        return (q / a**3) / math.sqrt(max(1e-300, 1.0 - a0**4 / a**4))
    # substitution a = a0 cosh(s)^(1/2) to remove endpoint singularity
    def len_s(s: float) -> float:
        a = a0 * math.sqrt(math.cosh(s))
        da_ds = a0 * 0.5 * math.sinh(s) / math.sqrt(math.cosh(s))
        return len_integrand(a) * da_ds
    lh, _ = quad(len_s, 0.0, 60.0, epsabs=0.0, epsrel=1e-12, limit=400)
    l_geo = 2.0 * lh
    out["V3_geodesic_length_numeric_Mp"] = l_geo
    out["V3_geodesic_length_formula_sqrt6pi_over2"] = math.sqrt(6.0) * math.pi / 2.0
    b_c_from_L = 2.0 * math.pi / l_geo   # L_max(b) = pi * R_AdS2 = 2 pi / b
    out["V3_b_c_from_geodesic"] = b_c_from_L
    out["V3_b_c_published_2sqrt(2/3)"] = 2.0 * math.sqrt(2.0 / 3.0)
    out["validation_pass"] = bool(
        abs(out["V1_S4_action_over_minus_S_GH"] - 1) < 1e-10
        and abs(s_half_num / s_half_formula - 1) < 1e-6
        and abs(out["V2_task_formula_equals_full_wormhole"] - 1) < 1e-12
        and abs(out["V2_einstein_second_eq_ratio"] - 1) < 1e-12
        and abs(l_geo / out["V3_geodesic_length_formula_sqrt6pi_over2"] - 1) < 1e-6
        and abs(b_c_from_L / out["V3_b_c_published_2sqrt(2/3)"] - 1) < 1e-6
    )

    # ---- would-be axions
    f_rows = {}
    f19_f = M_P_GEV / 1.15
    cands = {
        "core_theta_if_it_were_global_f_W0": W0_GEV,
        "eta_prime_direction_f_pi_(anomalous_not_exact)": 0.0924,
        "frontier14_invisible_axion_extension": 1.0748631244186613e11,
        "frontier19_thawing_theta_extension_f_Mp_over_1.15": f19_f,
    }
    for key, f in cands.items():
        s_full = gs_full_action_task(1.0, f)
        a0_gev = gs_a0(1.0, f, M_P_GEV)
        rho_throat = 3.0 * M_P_GEV**2 / a0_gev**2
        f_rows[key] = {
            "f_GeV": f,
            "S_full_n1": s_full,
            "S_half_n1": 0.5 * s_full,
            "log10_exp_minus_S_full": log10_exp_minus(s_full),
            "log10_exp_minus_S_half": log10_exp_minus(0.5 * s_full),
            "throat_radius_a0_m_n1": a0_gev * HBARC_GEV_M,
            "throat_energy_density_over_rho_c": rho_throat / RHO_C_GEV4,
        }
    out["gs_actions"] = f_rows

    # Frontier-19 thawing branch: wormhole-induced potential vs dark energy (standard e^{-S} Mp^4 estimate)
    h0_gev = 67.18 * 1.0e3 / 3.0856775814913673e22 * 6.582119569e-25   # H0 in GeV
    rho_de = 3.0 * h0_gev**2 * M_P_GEV**2 * (1.0 - 0.319)
    s_need = math.log(M_P_GEV**4 / rho_de)
    out["frontier19_quintessence_check"] = {
        "rho_DE_GeV4": rho_de,
        "S_needed_for_deltaV_below_rho_DE": s_need,
        "S_half_available": f_rows["frontier19_thawing_theta_extension_f_Mp_over_1.15"]["S_half_n1"],
        "log10_deltaV_over_rho_DE": (math.log(M_P_GEV**4 / rho_de) - f_rows["frontier19_thawing_theta_extension_f_Mp_over_1.15"]["S_half_n1"]) / LN10,
        "max_f_over_Mp_allowed": (math.sqrt(6) * math.pi / 4.0) / s_need,
        "verdict": "adverse for the Frontier-19 thawing-theta extension if it were a global axion: S_half ~ 2.2 << 277",
    }

    # ---- dilaton reading
    a0_w = gs_a0(1.0, W0_GEV, M_P_GEV)                  # GeV^-1
    l_geo_gev = math.sqrt(6.0) * math.pi / 2.0 * M_P_GEV
    w_throat = math.sqrt(W0_GEV**2 + 0.25 * l_geo_gev**2)   # Rindler-wedge straight geodesic
    v_throat = 0.25 * LAM * (w_throat**2 - W0_GEV**2) ** 2
    a_freeze = math.sqrt(6.0) * M_P_GEV / (M_W_GEV * W0_GEV)  # dilaton frozen iff a0 >> this
    n_freeze = math.sqrt(24.0) * math.pi**2 * W0_GEV * M_P_GEV * a_freeze**2
    n_ell = math.sqrt(24.0) * math.pi**2 * W0_GEV * M_P_GEV * ELL_GEVINV**2
    s_freeze = gs_full_action_task(n_freeze, W0_GEV)
    s_ell = gs_full_action_task(n_ell, W0_GEV)
    w_grid = np.linspace(0.0, 5.0 * W0_GEV, 20001)
    out["dilaton"] = {
        "m_W_GeV": M_W_GEV,
        "potential_min_over_grid_GeV4": float(np.min(0.25 * LAM * (w_grid**2 - W0_GEV**2) ** 2)),
        "pure_dilaton_no_go": "Euclidean O(4): a'' = -(a/3Mp^2)(W'^2 + V) < 0 for V >= 0, so a(tau) has no minimum: no throat for any real scalar with V >= 0",
        "b_eff_local_2Mp_over_W0": 2.0 * M_P_GEV / W0_GEV,
        "b_c": 2.0 * math.sqrt(2.0 / 3.0),
        "m_W_times_a0_n1": M_W_GEV * a0_w,
        "required_m_W_a0_for_frozen_dilaton": math.sqrt(6.0) * M_P_GEV / W0_GEV,
        "W_throat_needed_massless_Mp_units": w_throat / M_P_GEV,
        "V_at_W_throat_over_Mp4": v_throat / M_P_GEV**4,
        "throat_condition_V_a0^2/(2Mp^2)_must_be_<1": v_throat * a0_w**2 / (2.0 * M_P_GEV**2),
        "a_freeze_km": a_freeze * HBARC_GEV_M / 1e3,
        "a_freeze_over_ell": a_freeze / ELL_GEVINV,
        "n_charge_for_a0_eq_a_freeze": n_freeze,
        "S_full_at_a0_eq_a_freeze": s_freeze,
        "S_full_at_a0_eq_a_freeze_over_S_dS": s_freeze / S_DS,
        "S_full_at_a0_eq_ell": s_ell,
        "S_full_at_a0_eq_ell_over_S_dS_(=3pi/4)": s_ell / S_DS,
    }
    out["coleman_alpha"] = {
        "NVG_core_global_U1_count": 1,
        "global_charge_identified": "baryon number B of the nucleon field N (U(1)_Phi x U(1)_N with the combination q_phi T_Phi + g_omega T_N gauged; the quotient is one unbroken global U(1) = B). Its carriers are massive fermions (939 MeV); there is no Goldstone, axion or 2-form to carry its flux, so no Giddings-Strominger saddle.",
        "selection_rule": "U(1) of Phi is local (D = d - i q A); the gauge current obeys *J = d*F, so its flux through a closed S^3 throat or a closed baby slice vanishes (Stokes on a 3-manifold without boundary). Baby universes carry zero gauge charge; a net baryon number B_baby must be compensated by condensate charge Q_Phi = -g_omega B_baby/q_phi in the W != 0 wall region (the W = 0 de Sitter core holds no condensate).",
        "formal_fractional_shift_of_W0_lambda_g_omega_per_wormhole_end_log10": f_rows["core_theta_if_it_were_global_f_W0"]["log10_exp_minus_S_half"],
        "formal_shift_if_restricted_to_NVG_EFT_validity_log10": log10_exp_minus(0.5 * s_freeze),
    }
    return out


# ======================================================================= PART 2
def hay_u(m_msun: float) -> float:
    c = m_msun * f4.M_SUN_KM / ELL_KM
    if c <= 1.0 / f4.EXTREMAL_L_TILDE:
        raise ValueError("no horizon")
    return float(brentq(lambda u: u**3 - 2.0 * c * u**2 + 2.0 * c, math.sqrt(3.0), 2.0 * c + 1.0, xtol=1e-15, rtol=1e-15))


def hay_m(u: float) -> float:
    return ELL_KM / f4.M_SUN_KM * u**3 / (2.0 * (u * u - 1.0))


def F_emit(v: float) -> float:
    return v + 2.0 * math.log(v - 1.0) - 1.0 / (v - 1.0)


def s_emit(v: float, v0: float, beta: float = BETA) -> float:
    """Closed-form emitted (thermodynamic) entropy for Hayward: dS = beta dE/T, in nats."""
    return beta * S_DS * (F_emit(v0) - F_emit(v))


def t_years_hayward(u_hi: float, u_lo: float) -> float:
    """Time to evaporate from u_hi down to u_lo with Frontier-22 Stefan-Boltzmann luminosity."""
    mass_scale_kg = ELL_M * C_M_S**2 / G_SI

    def integrand(s: float) -> float:
        u = math.exp(s)
        dm_du_kg = mass_scale_kg * u * u * (u * u - 3.0) / (2.0 * (u * u - 1.0) ** 2)
        dmdt, _, _ = f22._dM_dt_kg_s(hay_m(u), ELL_KM)
        return dm_du_kg * u / abs(dmdt)
    val, _ = quad(integrand, math.log(u_lo), math.log(u_hi), epsabs=0.0, epsrel=1e-9, limit=500)
    return val / YR_S


def tripartite(se: float, sb: float, su: float) -> dict:
    """Haar-typical pure state on R x B x U with log-dims (se, sb, su) (leading order)."""
    s_r = min(se, sb + su)
    s_u = min(su, se + sb)
    s_b = min(sb, se + su)
    return {"S_R": s_r, "S_U": s_u, "S_B": s_b, "I_RU": (s_r - s_b) + s_u, "Ic_U_to_R": s_r - s_b}


def page_mean_entropy(m: int, n: int) -> float:
    """Page (1993) mean entanglement entropy for m <= n."""
    if m > n:
        m, n = n, m
    return sum(1.0 / k for k in range(n + 1, m * n + 1)) - (m - 1) / (2.0 * n)


def part2_page() -> dict:
    out: dict = {}
    # ---- V4 Schwarzschild textbook
    def schw(beta: float) -> dict:
        fp = beta / (1.0 + beta)
        return {"S_Page_over_S0": fp, "M_Page_over_M0": math.sqrt(fp), "t_Page_over_t_evap": 1.0 - fp**1.5}
    ctrl = F22["evaporation_and_page_curve"]["Schwarzschild_negative_control"]
    out["V4_schwarzschild_beta_4/3"] = schw(BETA)
    out["V4_schwarzschild_beta_Page2013"] = schw(BETA_PAGE2013)
    out["V4_frontier22_numeric_control"] = {
        "S_Page_peak_over_S0": ctrl["S_Page_peak_over_S_BH0"],
        "M_Page_over_M0": ctrl["M_at_Page_Msun"] / 5.0,
        "tau_Page": ctrl["tau_Page_over_t_Schw0"],
    }
    v4_ok = (abs(ctrl["S_Page_peak_over_S_BH0"] / schw(BETA)["S_Page_over_S0"] - 1) < 0.01
             and abs(ctrl["tau_Page_over_t_Schw0"] / schw(BETA)["t_Page_over_t_evap"] - 1) < 0.01
             and abs(schw(BETA_PAGE2013)["t_Page_over_t_evap"] - 0.5381) < 5e-4)

    # ---- V5 closed-form Hayward emitted entropy vs Frontier-22 ODE
    hw = F22["evaporation_and_page_curve"]["NVG_Hayward"]
    s0_schw5 = math.pi * (2.0 * 5.0 * f4.M_SUN_KM) ** 2 / f22.L_PLANCK_KM**2
    u0_5 = hay_u(5.0)
    uf_5 = hay_u(hw["final_M_Msun"])
    s_em_cf = s_emit(uf_5**2, u0_5**2) / s0_schw5
    out["V5_hayward_closed_form_S_emit_final_over_S0"] = s_em_cf
    out["V5_frontier22_ODE_S_emit_final_over_S0"] = hw["final_S_emit_over_S_BH0"]
    out["V5_hayward_remnant_asymptote_over_S0_(F22 printed 0.0688 at tau=20)"] = S_REM / s0_schw5
    v5_ok = abs(s_em_cf / hw["final_S_emit_over_S_BH0"] - 1) < 1e-4

    # ---- V6 Haar tripartite validation (small qubit systems)
    rng = np.random.default_rng(20261204)
    v6_rows = []
    nu = 2
    for nb in (8, 6, 4, 2, 0):
        nr = 10 - nb
        dims = (2**nr, 2**nb, 2**nu)
        acc = {"S_R": [], "S_U": [], "S_B": []}
        for _ in range(6):
            psi = rng.normal(size=np.prod(dims)) + 1j * rng.normal(size=np.prod(dims))
            psi /= np.linalg.norm(psi)
            t = psi.reshape(dims)
            for key, axis in (("S_R", 0), ("S_B", 1), ("S_U", 2)):
                mat = np.moveaxis(t, axis, 0).reshape(dims[axis], -1)
                sv = np.linalg.svd(mat, compute_uv=False) ** 2
                sv = sv[sv > 1e-16]
                acc[key].append(float(-np.sum(sv * np.log(sv))))
        sr, sb, su = (float(np.mean(acc[k])) for k in ("S_R", "S_B", "S_U"))
        dtot = np.prod(dims)
        pr = page_mean_entropy(dims[0], dtot // dims[0])
        pb = page_mean_entropy(dims[1], dtot // dims[1])
        pu = page_mean_entropy(dims[2], dtot // dims[2])
        lead = tripartite(nr * LN2, nb * LN2, nu * LN2)
        v6_rows.append({
            "qubits_R_B_U": [nr, nb, nu],
            "numeric_I_RU": sr + su - sb, "page_exact_I_RU": pr + pu - pb, "leading_order_I_RU": lead["I_RU"],
            "numeric_Ic": sr - sb, "leading_order_Ic": lead["Ic_U_to_R"],
        })
    out["V6_haar_tripartite"] = v6_rows
    v6_ok = all(abs(r["numeric_I_RU"] - r["page_exact_I_RU"]) < 0.05 for r in v6_rows)

    out["validation_pass"] = bool(v4_ok and v5_ok and v6_ok)

    # ---- application
    s_u = S_DS   # baby capacity: A_pinch/4G at x_pinch = 1, also the dS core entropy
    mass_scale_kg = ELL_M * C_M_S**2 / G_SI
    v_min_page = brentq(lambda v0: BETA * (F_emit(v0) - F_emit(3.0)) - 3.0, 3.0 + 1e-9, 50.0)
    out["Hayward_min_M0_for_a_Page_time_Msun"] = hay_m(math.sqrt(v_min_page))

    cases = {}
    # (a) threshold, Frontier-15 Schwarzschild-exterior reading
    s0 = math.pi * (2.0 * M_BABY * f4.M_SUN_KM) ** 2 / f22.L_PLANCK_KM**2
    dmdt0, _, _ = f22._dM_dt_kg_s(M_BABY, 0.0)
    t_ev = M_BABY * M_SUN_KG / (3.0 * abs(dmdt0)) / YR_S
    sp = BETA / (1 + BETA) * s0
    se_end = BETA * s0
    t2_sb = s0 * (BETA - 1.0) / (1.0 + BETA)   # S2 turnover: beta (S0 - SB) = SB + S_U with S_U = S0
    cases["threshold_M_baby_Schwarzschild_reading"] = {
        "M0_Msun": M_BABY, "horizon": True, "S_BH0": s0, "S_BH0_over_S_U": s0 / s_u,
        "t_evap_yr": t_ev, "t_Page_yr": t_ev * (1 - (BETA / (1 + BETA)) ** 1.5),
        "S1_S_R_at_Page": sp, "S1_S_R_end": 0.0,
        "S2_at_Page": tripartite(sp, sp, s_u), "S2_end": tripartite(se_end, 0.0, s_u),
        "S2_turnover_S_R_peak": t2_sb + s_u,
        "coarse_S_emit_end": se_end, "capacity_S_U_over_S_emit_end": s_u / se_end,
        "info_fraction_baby_can_hold_S_U_over_S_BH0": s_u / s0,
    }
    # (b) threshold, Hayward reading
    lt = ELL_KM / (M_BABY * f4.M_SUN_KM)
    r_min = np.cbrt(2.0 * lt**2)
    _, _, fmin = f4.hayward_m_f(float(r_min), lt, 1.0)
    cases["threshold_M_baby_Hayward_reading"] = {
        "M0_Msun": M_BABY, "horizon": False, "f_min": float(fmin), "T_H_K": 0.0,
        "S_R_all_times": 0.0, "note": "no horizon, no Hawking radiation, no ER bridge to pinch: in the Hayward reading the effective baby threshold is M > M_crit",
    }
    cases["born_at_M_crit_extremal"] = {"M0_Msun": M_CRIT, "T_H_K": 0.0, "S_BH": S_REM, "S_R_all_times": 0.0}

    for m0 in (10.0, 1.0e6):
        u0 = hay_u(m0)
        v0 = u0 * u0
        s0 = S_DS * v0
        v_p = brentq(lambda v: s_emit(v, v0) - S_DS * v, 3.0 + 1e-12, v0 * (1 - 1e-15))
        v_t2 = brentq(lambda v: s_emit(v, v0) - S_DS * v - s_u, 3.0 + 1e-12, v0 * (1 - 1e-15))
        m_p = hay_m(math.sqrt(v_p))
        t_p = t_years_hayward(u0, math.sqrt(v_p))
        t_t2 = t_years_hayward(u0, math.sqrt(v_t2))
        th_p = f22._hayward_thermo(m_p, ELL_KM)
        dmdt_p, _, _ = f22._dM_dt_kg_s(m_p, ELL_KM)
        # dr_+/dM from u(M):  dM/du in length units
        dmdu_len = ELL_M * math.sqrt(v_p) ** 2 * (v_p - 3.0) / (2.0 * (v_p - 1.0) ** 2)
        drdm_len = ELL_M / dmdu_len
        drdv = drdm_len * (G_SI * abs(dmdt_p) / C_M_S**3)          # dimensionless |dr_+/dv|
        r_p = th_p["r_plus_km"] * 1e3
        dr_qes = 0.25 * r_p * drdv
        t_scr = HBAR / (2.0 * math.pi * K_B * th_p["T_H_K"]) * math.log(S_DS * v_p)
        se_end = s_emit(3.0, v0)
        sp = S_DS * v_p
        cases[f"M0_{m0:g}_Msun_Hayward"] = {
            "M0_Msun": m0, "S_BH0": s0, "S_U_over_S_BH0": s_u / s0,
            "M_Page_Msun": m_p, "t_Page_yr": t_p,
            "S1_S_R_at_Page": sp, "S1_S_R_end_remnant": S_REM,
            "S2_at_Page": tripartite(sp, sp, s_u),
            "S2_turnover_time_yr": t_t2, "S2_turnover_minus_t_Page_over_t_Page": (t_t2 - t_p) / t_p,
            "S2_end": tripartite(se_end, S_REM, s_u),
            "coarse_S_emit_end": se_end,
            "capacity_(S_rem+S_U)_over_S_emit_end": (S_REM + s_u) / se_end,
            "info_fraction_baby_can_hold_S_U_over_S_BH0": s_u / s0,
            "island": {
                "T_H_at_Page_K": th_p["T_H_K"],
                "scrambling_time_at_Page_s": t_scr,
                "QES_radial_offset_inside_horizon_m_(r/4 |dr/dv|, order estimate)": dr_qes,
                "QES_proper_offset_m_sqrt(r dr)": math.sqrt(r_p * dr_qes),
                "depth_of_pinch_region_below_horizon_km": th_p["r_plus_km"] - X_PINCH * ELL_KM,
                "baby_region_behind_QES": bool(th_p["r_plus_km"] * 1e3 - dr_qes > X_PINCH * ELL_M),
            },
        }
    out["cases"] = cases
    # modified Page curve samples for M0 = 10 M_sun (S1: no independent baby; S2: independent baby factor)
    u0 = hay_u(10.0); v0 = u0 * u0
    curve = []
    for frac in (0.999, 0.9, 0.8, 0.7, 0.6, 0.571, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.018, 0.0171):
        v = max(3.0 * (1 + 1e-9), frac * v0)
        se, sb = s_emit(v, v0), S_DS * v
        curve.append({"S_BH_over_S_BH0": sb / (S_DS * v0), "M_Msun": hay_m(math.sqrt(v)),
                      "t_yr": t_years_hayward(u0, math.sqrt(v)),
                      "S_R_S1": min(se, sb), "S_R_S2": min(se, sb + s_u)})
    out["page_curve_10Msun_samples"] = curve
    out["ER_EPR_throat_entropy_A_pinch_over_4G_nats"] = math.pi * (X_PINCH * ELL_M) ** 2 / LP_M**2
    out["capacity_bound_bits"] = s_u / LN2
    out["remnant_over_baby_capacity_(r_ext/ell)^2"] = S_REM / s_u
    return out


# ======================================================================= PART 3
def _entropy(rho: np.ndarray) -> float:
    w = np.linalg.eigvalsh(rho)
    w = w[w > 1e-14]
    return float(-np.sum(w * np.log(w)))


def _reduced(psi: np.ndarray, keep: list[int], nq: int) -> np.ndarray:
    t = psi.reshape([2] * nq)
    rest = [i for i in range(nq) if i not in keep]
    t = np.transpose(t, keep + rest).reshape(2 ** len(keep), -1)
    return t @ t.conj().T


def _haar_unitary(d: int, rng) -> np.ndarray:
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / math.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def part3_siblings() -> dict:
    out: dict = {}
    rng = np.random.default_rng(7)
    # qubit layout: U1=0, P1=1,2 | U2=3, P2=4,5  (P = black hole + radiation partners)
    nq = 6
    def rand_state(n):
        v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        return v / np.linalg.norm(v)
    psi = np.kron(rand_state(3), rand_state(3))
    def mi_u1u2(state):
        return _entropy(_reduced(state, [0], nq)) + _entropy(_reduced(state, [3], nq)) - _entropy(_reduced(state, [0, 3], nq))
    mi_before = mi_u1u2(psi)
    # common bath: random unitary on P1 x P2 (qubits 1,2,4,5)
    u = _haar_unitary(16, rng)
    t = psi.reshape([2] * nq)
    t = np.transpose(t, [1, 2, 4, 5, 0, 3]).reshape(16, 4)
    t = (u @ t).reshape([2, 2, 2, 2, 2, 2])
    psi_mixed = np.transpose(t, [4, 0, 1, 5, 2, 3]).reshape(-1)
    # inverse of transpose [1,2,4,5,0,3]: original axis order (0..5) sits at positions [4,0,1,5,2,3]
    mi_after = mi_u1u2(psi_mixed)
    # heralded swapping: U1-P1 and U2-P2 Bell pairs (2 qubits each), Bell measurement on P1,P2
    bell = np.array([1, 0, 0, 1]) / math.sqrt(2)
    psi_b = np.kron(bell, bell)          # qubits U1,P1,U2,P2
    t = psi_b.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)   # (U1U2) x (P1P2)
    bells = [np.array(v) / math.sqrt(2) for v in ([1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0])]
    cond = []
    for b in bells:
        phi = t @ b.conj()
        p = float(np.vdot(phi, phi).real)
        phi = phi / math.sqrt(p)
        rho1 = np.einsum("ij,kj->ik", phi.reshape(2, 2), phi.reshape(2, 2).conj())
        cond.append({"prob": p, "S_U1_given_outcome_nats": _entropy(rho1)})
    rho_avg = np.zeros((4, 4), dtype=complex)
    for b in bells:
        phi_un = t @ b.conj()                       # unnormalised conditional state, weight = prob
        rho_avg += np.outer(phi_un, phi_un.conj())
    rho_u1 = np.trace(rho_avg.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    rho_u2 = np.trace(rho_avg.reshape(2, 2, 2, 2), axis1=0, axis2=2)
    mi_avg = _entropy(rho_u1) + _entropy(rho_u2) - _entropy(rho_avg)
    out["V7_mutual_info_U1U2_before_bath_mixing"] = mi_before
    out["V7_mutual_info_U1U2_after_bath_mixing"] = mi_after
    out["V7_heralded_swap_conditional"] = cond
    out["V7_heralded_swap_unconditional_I_U1U2"] = mi_avg
    out["validation_pass"] = bool(abs(mi_before) < 1e-10 and abs(mi_after) < 1e-10 and abs(mi_avg) < 1e-10
                                  and all(abs(c["S_U1_given_outcome_nats"] - LN2) < 1e-10 for c in cond))

    # vacuum mutual-information tail between the two collapse regions (order estimate, O(1) prefactor)
    au, kpc, gpc = 1.495978707e11, 3.0856775814913673e19, 3.0856775814913673e25
    rows = []
    for label, r_reg in (("core_ell", ELL_M), ("parent_horizon_10Msun", 2 * 10 * f4.M_SUN_KM * 1e3), ("iron_core_1e7m", 1.0e7)):
        for dl, d in (("1AU", au), ("1kpc", kpc), ("1Gpc", gpc)):
            x = (r_reg * r_reg) / (d * d)
            rows.append({"region": label, "distance": dl,
                         "log10_I_massless_neutrino_Delta1.5": 3.0 * math.log10(x),
                         "log10_I_photon_Delta2": 4.0 * math.log10(x)})
    out["vacuum_MI_tail_upper_estimates"] = rows
    out["massive_NVG_fields_suppression_log10_at_1AU"] = {
        "omega_782.6MeV": -2.0 * 0.7826 / HBARC_GEV_M * au / LN10,
        "W_1245MeV": -2.0 * M_W_GEV / HBARC_GEV_M * au / LN10,
    }
    return out


# ======================================================================= PART 4
def part4_imprint(p1: dict, p2: dict) -> dict:
    s1 = S_REM
    s2 = S_REM + S_DS
    c10 = p2["cases"]["M0_10_Msun_Hayward"]
    return {
        "final_radiation_entropy_S1_no_independent_baby_nats": s1,
        "final_radiation_entropy_S2_independent_baby_nats": s2,
        "plateau_ratio_S2_over_S1": s2 / s1,
        "plateau_difference_bits": (s2 - s1) / LN2,
        "page_curve_turnover_delay_fraction_10Msun_S2": c10["S2_turnover_minus_t_Page_over_t_Page"],
        "remnant_mass_line_Msun": M_CRIT,
        "remnant_line_wormhole_width_log10_fraction_(formal, if theta were global)": math.log10(2.0) + p1["gs_actions"]["core_theta_if_it_were_global_f_W0"]["log10_exp_minus_S_half"],
        "echo_channel": "none: every object that hosts a baby (M > M_crit, Hayward) has a horizon; horizonless objects (M < M_crit) have no ER bridge to pinch",
        "time_scale_yr_10Msun_turnover": c10["S2_turnover_time_yr"],
        "baryon_number_violation_by_planck_wormholes": {
            "note": "not NVG-specific; B is NVG's only global charge; coefficient e^{-S_P} with unknown Planck action S_P >= 0",
            "tau_p_lower_estimate_yr_MPl_nonreduced": (M_PL_GEV**4 / 0.938272**5) * 6.582119569e-25 / YR_S,
            "tau_p_lower_estimate_yr_Mp_reduced": (M_P_GEV**4 / 0.938272**5) * 6.582119569e-25 / YR_S,
            "SuperK_bound_p_to_e_pi0_yr": 2.4e34,
        },
    }


def main() -> int:
    RESULTS["part0_anchors"] = part0_anchors(); dump_partial()
    RESULTS["part1_wormholes"] = part1_wormholes(); dump_partial()
    RESULTS["part2_page_island"] = part2_page(); dump_partial()
    RESULTS["part3_siblings"] = part3_siblings(); dump_partial()
    RESULTS["part4_imprint"] = part4_imprint(RESULTS["part1_wormholes"], RESULTS["part2_page_island"]); dump_partial()
    RESULTS["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    RESULTS["declared_sha256"] = hashlib.sha256((HERE / "DECLARED.md").read_bytes()).hexdigest()
    dump_partial()
    ok = all(RESULTS[k].get("validation_pass", True) for k in ("part1_wormholes", "part2_page_island", "part3_siblings")) and RESULTS["part0_anchors"]["anchor_checks_pass"]
    print("all validations pass:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
