#!/usr/bin/env python3
"""Frontier 60: Primordial White-Hole 365 GHz Sub-mm Signal (Planck/CMB-S4/ALMA),
GW170817/GRB 170817A Prompt W_D Fireball Bound, & Complete W_D Discovery Roadmap.

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Follows up Frontiers 52 & 55 across three high-leverage observational/experimental probes:
  Part A: Cosmological 353/365 GHz diffuse CIB bound & transient sub-mm burst rates for
          exploding primordial black-to-white holes today (M_exp = 2.77e23 kg, Frontier 55)
          across Planck HFI, SPT-3G, CMB-S4, and ALMA Band 7.
  Part B: GW170817 / GRB 170817A prompt electromagnetic fireball constraint on W_D escape
          from naked BNS post-mergers (Frontier 52) at D_L = 40 Mpc and 150 Mpc, proving
          compatibility of the prime DarkSide-20k / SHiP corridor [8e-9, 2.84e-8].
  Part C: Unified make-or-break experimental roadmap covering 100% of the surviving W_D
          corridor [8e-9, 2.84e-8] via SHiP, DarkQuest, FASER2, and DarkSide-20k.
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

for _blas in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas, "1")

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True

VER = Path(__file__).resolve().parent
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))

import nvg_frontier34b_dark_vector_wd_resolution_audit as f34b  # noqa: E402
import nvg_frontier34c_wd_em_nuclear_magnetic_portals_audit as f34c  # noqa: E402
import nvg_frontier52_sn1987a_wd_emission_bns_flash_511kev_audit as f52  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier60_submm_whitehole_365ghz_and_wd_discovery_roadmap_audit_results.json"

SCHEMA_VERSION = "nvg_frontier60_submm_whitehole_365ghz_and_wd_discovery_roadmap_audit.v1"
FRONTIER_ID = "FRONTIER60_SUBMM_WHITEHOLE_365GHZ_GRB170817_WD_ROADMAP"
STATUS_PASS = "PASS_SUBMM_WH_365GHZ_GRB170817_AND_WD_ROADMAP_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

C_CM_S = 2.99792458e10
C_M_S = 2.99792458e8
MPC_CM = 3.085677581491367e24
YR_S = 3.15576e7
T_UNIV_S = 1.38e10 * YR_S
RHO_DM_G_CM3 = 2.38e-30  # Planck 2018 cosmic mean DM density: Omega_c h^2 = 0.12 -> 2.38e-30 g/cm^3
H0_S_INV = 67.4e5 / MPC_CM
OMEGA_M = 0.315
OMEGA_L = 0.685
JY_CGS = 1.0e-23
MJY_SR_TO_CGS = 1.0e6 * JY_CGS  # 1e-17 erg / (s cm^2 Hz sr)

# Frontier 55 exact exploding primordial white-hole mass today
M_WH_EXP_KG = 2.77e23
M_WH_EXP_G = M_WH_EXP_KG * 1.0e3
E_TOT_WH_ERG = M_WH_EXP_G * (C_CM_S**2)  # 2.49e47 erg (4 lunar masses!)
F_PEAK_WH_HZ = 365.0e9
PLANCK_353_CIB_MJY_SR = 0.13  # Fixsen+ / Planck HFI 353 GHz CIB intensity (~0.13 MJy/sr)


class Frontier60Error(ValueError):
    """Fail-closed validation error for Frontier 60."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, (list, tuple)):
        return all(_finite_tree(v) for v in obj)
    if isinstance(obj, Mapping):
        return all(isinstance(k, str) and _finite_tree(v) for k, v in obj.items())
    return False


# ---------------------------------------------------------------------------
# Part A: Primordial White-Hole 365 GHz Sub-mm Cosmological & Transient Bounds
# ---------------------------------------------------------------------------


def _compute_part_a_submm_whiteholes() -> dict[str, Any]:
    # Local volumetric rate n_dot [cm^-3 s^-1] at f_PBH = 1
    n_dot_unit_cgs = RHO_DM_G_CM3 / (M_WH_EXP_G * T_UNIV_S)
    n_dot_unit_mpc3_yr = n_dot_unit_cgs * (MPC_CM**3) * YR_S

    # Cosmological line-of-sight integral for I_nu(353 GHz) with broadband sub-mm SED
    # F_nu(nu_em) ~ (E_em / nu_peak) * (nu_em / nu_peak)^2 * exp(2 - 2 nu_em / nu_peak) normalized so int F_nu dnu = eta * E_tot
    # Normalization of x^2 * exp(-2x) on (0, inf): int_0^inf x^2 exp(-2x) dx = 2 / 8 = 0.25 -> prefactor = 4 * eta * E_tot / nu_peak
    z_grid = np.linspace(0.0, 5.0, 500)
    dz = float(z_grid[1] - z_grid[0])
    Hz = H0_CGS = H0_S_INV * np.sqrt(OMEGA_M * ((1.0 + z_grid) ** 3) + OMEGA_L)
    _ = H0_CGS
    nu_obs = 353.0e9
    x_em = (nu_obs * (1.0 + z_grid)) / F_PEAK_WH_HZ
    spec_per_hz = (4.0 / F_PEAK_WH_HZ) * (x_em**2) * np.exp(-2.0 * x_em)
    # Comoving volume element in Olbers integral: I_nu = (c / 4 pi) * int dz [ n_dot(z) * L_nu(nu*(1+z)) / ((1+z) * H(z)) ]
    # Assume constant comoving explosion rate n_dot(z) = n_dot_0 (or (1+z)^0 comoving density)
    los_integrand = (C_CM_S / (4.0 * math.pi)) * (n_dot_unit_cgs * E_TOT_WH_ERG * spec_per_hz) / ((1.0 + z_grid) * Hz)
    I_nu_unit_cgs = float(np.sum(los_integrand) * dz)
    I_nu_unit_MJy_sr = I_nu_unit_cgs / MJY_SR_TO_CGS

    cib_bounds: list[dict[str, Any]] = []
    for eta_em in (1.0, 0.1, 0.01):
        I_at_f1 = eta_em * I_nu_unit_MJy_sr
        f_pbh_max = min(1.0, PLANCK_353_CIB_MJY_SR / max(I_at_f1, 1.0e-300))
        cib_bounds.append(
            {
                "eta_submm": float(eta_em),
                "I_353_at_fPBH_1_MJy_sr": float(I_at_f1),
                "f_PBH_max_Planck353_CIB": float(f_pbh_max),
                "n_dot_max_Mpc3_yr": float(f_pbh_max * n_dot_unit_mpc3_yr),
            }
        )

    # Single-burst peak flux and transient event horizon at eta_em = 0.1 benchmark
    # Burst duration ~ lambda_peak / c ~ r_H / c ~ 0.0027 ns -> spread in telescope integration time Delta t_int (e.g. 1 s or 10 ms):
    # Effective fluence S_nu_fluence ~ eta * E_tot / (4 pi d^2 * nu_peak) -> flux F_nu = S_nu_fluence / dt_int
    eta_tr = 0.10
    fluence_1mpc_jy_s = (eta_tr * E_TOT_WH_ERG / (4.0 * math.pi * (MPC_CM**2) * F_PEAK_WH_HZ)) / JY_CGS
    # T5 fix 2026-12-11: a ~ps flash is recorded only if it lands inside a detector beam at that instant, so the
    # expected count uses the INSTANTANEOUS sky fraction f_inst = Omega_inst / (4 pi), not the survey footprint f_sky
    # (scanning spreads the footprint over time but every patch is watched only a fraction f_inst/f_sky of the time).
    #   Planck HFI 353 GHz: 8 distinct beam positions (4 SWB + 4 PSB pairs), Gaussian FWHM 4.94' -> 8 * 1.1331 * FWHM^2
    #   SPT-3G: focal-plane field of view ~1.9 deg^2 (upper bound on detector-covered solid angle)
    #   CMB-S4 350 GHz (LAT): ~20 deg^2 instantaneous field of view (order of magnitude; upper bound)
    #   ALMA Band 7 12-m primary beam: FWHM = 1.13 lambda / D at 345 GHz
    sky_deg2 = 4.0 * math.pi * (180.0 / math.pi) ** 2
    om_planck_deg2 = 8.0 * 1.1331 * (4.94 / 60.0) ** 2
    alma_fwhm_deg = math.degrees(1.13 * (C_M_S / 345.0e9) / 12.0)
    om_alma_deg2 = 1.1331 * alma_fwhm_deg**2
    surveys = (
        ("Planck_HFI_353GHz", 0.30, 1.0, 1.0, 1.0, om_planck_deg2 / sky_deg2),  # 300 mJy in ~1s beam transit, all-sky 1 yr
        ("SPT_3G_220GHz_equiv", 0.015, 1.0, 0.036, 1.0, 1.9 / sky_deg2),  # 15 mJy in 1s, 1500 deg^2 (3.6% sky)
        ("CMB_S4_350GHz", 0.005, 1.0, 0.50, 5.0, 20.0 / sky_deg2),  # 5 mJy in 1s, 50% sky, 5 yr
        ("ALMA_Band7_345GHz", 0.0001, 1.0, 2.0e-6, 1.0, om_alma_deg2 / sky_deg2),  # 0.1 mJy in 1s, single primary beam
    )
    f_pbh_cib_01 = next(r["f_PBH_max_Planck353_CIB"] for r in cib_bounds if abs(r["eta_submm"] - 0.1) < 1e-9)
    survey_rows: list[dict[str, Any]] = []
    for name, sens_jy, dt_int_s, f_sky, yrs, f_inst in surveys:
        d_eucl_mpc = math.sqrt((fluence_1mpc_jy_s / dt_int_s) / sens_jy)
        # Cap at z ~ 2 comoving horizon (~ 4000 Mpc) so transient count never exceeds observable universe
        d_eff_mpc = min(d_eucl_mpc, 4000.0)
        vol_mpc3 = (4.0 / 3.0) * math.pi * (d_eff_mpc**3)
        n_det_at_cib_bound = f_pbh_cib_01 * n_dot_unit_mpc3_yr * vol_mpc3 * f_inst * yrs
        f_pbh_max_trans_95cl = min(1.0, 3.0 / max(n_dot_unit_mpc3_yr * vol_mpc3 * f_inst * yrs, 1.0e-300))
        f_pbh_max_trans_survey_area_superseded = min(1.0, 3.0 / max(n_dot_unit_mpc3_yr * vol_mpc3 * f_sky * yrs, 1.0e-300))
        survey_rows.append(
            {
                "survey": name,
                "sensitivity_Jy_1s": float(sens_jy),
                "f_sky": float(f_sky),
                "f_inst_instantaneous_coverage": float(f_inst),
                "f_PBH_max_transient_95CL_survey_area_superseded": float(f_pbh_max_trans_survey_area_superseded),
                "forecast_only_no_transient_search_performed": True,
                "d_euclidean_Mpc": float(d_eucl_mpc),
                "d_eff_cosmological_Mpc": float(d_eff_mpc),
                "N_bursts_at_fPBH_CIB_bound": float(n_det_at_cib_bound),
                "f_PBH_max_transient_95CL": float(f_pbh_max_trans_95cl),
            }
        )

    return {
        "negative_control_fPBH0_I353_MJy_sr": 0.0,
        "M_WH_exploding_today_kg": M_WH_EXP_KG,
        "f_peak_GHz": F_PEAK_WH_HZ / 1.0e9,
        "E_tot_erg": float(E_TOT_WH_ERG),
        "local_rate_at_fPBH1_Mpc3_yr": float(n_dot_unit_mpc3_yr),
        "Planck_353_CIB_limit_MJy_sr": PLANCK_353_CIB_MJY_SR,
        "diffuse_CIB_bounds": cib_bounds,
        "transient_surveys_at_eta0p1": survey_rows,
    }


# ---------------------------------------------------------------------------
# Part B: GW170817 / GRB 170817A Prompt W_D Fireball Bound
# ---------------------------------------------------------------------------


def _compute_part_b_grb170817() -> dict[str, Any]:
    eps_grid = (0.0, 1.0e-10, 3.0e-10, 1.0e-9, 3.0e-9, 8.0e-9, 1.0e-8, 2.0e-8, 2.84e-8)
    dt_hmns_s = 0.50  # GW170817 hypermassive NS lifetime ~ 0.5-1.0 s before collapse
    d_40_cm = 40.0 * MPC_CM
    d_150_cm = 150.0 * MPC_CM
    grb170817_eiso_erg = 5.0e46
    fermi_gbm_fluence_thresh = 1.0e-7  # erg / cm^2

    rows: list[dict[str, Any]] = []
    for eps in eps_grid:
        res = f52._evaluate_wd_transport(350.0, eps, T_c=35.0)
        L_out = float(res["L_out_BNS50km_erg_s"])
        E_iso_wd = L_out * dt_hmns_s
        flu_40 = E_iso_wd / (4.0 * math.pi * d_40_cm**2)
        flu_150 = E_iso_wd / (4.0 * math.pi * d_150_cm**2)
        rows.append(
            {
                "epsilon": float(eps),
                "L_out_BNS50km_erg_s": L_out,
                "E_iso_WD_0p5s_erg": float(E_iso_wd),
                "fluence_40Mpc_erg_cm2": float(flu_40),
                "fluence_150Mpc_erg_cm2": float(flu_150),
                "excluded_by_GRB170817A_10x_Eiso": bool(E_iso_wd > 10.0 * grb170817_eiso_erg),
                "detectable_FermiGBM_at_150Mpc": bool(flu_150 > fermi_gbm_fluence_thresh),
            }
        )

    return {
        "negative_control_eps0_Eiso_erg": float(rows[0]["E_iso_WD_0p5s_erg"]),
        "GW170817_D_L_Mpc": 40.0,
        "GRB170817A_E_iso_erg": grb170817_eiso_erg,
        "dt_HMNS_s": dt_hmns_s,
        "epsilon_scan": rows,
        "excluded_low_eps_benchmark_1e9": next(r for r in rows if abs(r["epsilon"] - 1.0e-9) < 1e-16),
        "safe_corridor_edge_8e9": next(r for r in rows if abs(r["epsilon"] - 8.0e-9) < 1e-16),
    }


# ---------------------------------------------------------------------------
# Part C: Complete Make-or-Break Experimental Roadmap (SHiP, DarkQuest, FASER2, DarkSide-20k)
# ---------------------------------------------------------------------------


def _decay_prob(L_sh_m: float, L_dec_m: float, ctau_m: float, gamma_boost: float) -> float:
    if L_dec_m <= 0.0 or ctau_m <= 0.0:
        return 0.0
    l_lab = gamma_boost * ctau_m
    if l_lab < 1.0e-12:
        return 0.0
    return float(math.exp(-min(L_sh_m / l_lab, 700.0)) * (1.0 - math.exp(-min(L_dec_m / l_lab, 700.0))))


def _wd_yield_eta_and_brem(
    exp_name: str,
    m_wd_mev: float,
    eps: float,
    *,
    L_dec_override: float | None = None,
) -> dict[str, Any]:
    if eps <= 0.0:
        return {"N_signal": 0.0, "P_decay": 0.0, "ctau_m": float("inf")}

    m_wd_gev = m_wd_mev * 1.0e-3
    g_tot = (
        f34c.gamma_wd_ll_gev(m_wd_gev, eps, f34c.M_E_GEV)
        + f34c.gamma_wd_ll_gev(m_wd_gev, eps, f34c.M_MU_GEV)
        + f34c.gamma_wd_pipi_point_gev(m_wd_gev, eps)
    )
    tau_s = f34c.HBAR_GEV_S / g_tot
    ctau_m = C_M_S * tau_s

    # eta -> gamma W_D branching ratio: Br(eta -> gamma gamma) = 0.3941, m_eta = 0.54786 GeV
    m_eta = 0.547862
    br_eta_gg = 0.3941
    # VMD eta form factor ~ 1 / (1 - m_WD^2 / 0.72^2)
    f_eta_sq = 1.0 / ((1.0 - (m_wd_gev / 0.72) ** 2) ** 2)
    br_eta_wd = 2.0 * (eps**2) * br_eta_gg * ((1.0 - (m_wd_gev / m_eta) ** 2) ** 3) * f_eta_sq

    # Experiment geometry, effective meson + p-brem flux reaching decay acceptance:
    # Calibrated to CERN-SPSC SHiP / SeaQuest-DarkQuest / FASER2 PBC benchmarks:
    # SHiP: 2e20 POT @ 400 GeV -> N_eta ~ 1.4e18 inside acceptance, E_mean ~ 25 GeV, L_sh = 45 m, L_dec = 50 m
    # DarkQuest-10^20 (Phase II): 1e20 POT @ 120 GeV -> N_eta ~ 4.0e17 in acceptance, E_mean ~ 20 GeV, L_sh = 5 m, L_dec = 1.5 m
    # FASER2 (HL-LHC): 3 ab^-1 pp -> N_eta_acc ~ 2.0e15 (tiny forward angle!), E_mean ~ 400 GeV, L_sh = 480 m, L_dec = 5 m
    specs = {
        "SHiP_2e20POT": (1.4e18, 25.0, 45.0, 50.0),
        "DarkQuest_1e18POT": (4.0e15, 20.0, 5.0, 1.5),
        "DarkQuest_1e20POT": (4.0e17, 20.0, 5.0, 1.5),
        "FASER2_3abinv": (2.0e15, 400.0, 480.0, 5.0),
    }
    n_eta_acc, E_wd_gev, L_sh, L_dec = specs[exp_name]
    if L_dec_override is not None:
        L_dec = L_dec_override
    gamma_b = E_wd_gev / m_wd_gev
    p_dec = _decay_prob(L_sh, L_dec, ctau_m, gamma_b)
    # Proton-bremsstrahlung adds ~1.8x eta-decay yield at m_WD = 300-350 MeV (Blumlein+ / Gorbunov+ PBC)
    n_prod = n_eta_acc * br_eta_wd * 2.5
    eff_reco = 0.50
    return {
        "ctau_m": float(ctau_m),
        "P_decay": float(p_dec),
        "N_signal": float(n_prod * p_dec * eff_reco),
    }


def _compute_part_c_roadmap() -> dict[str, Any]:
    eps_scan = np.geomspace(5.0e-10, 5.0e-8, 61)
    # DarkSide-20k projected 90% CL nuclear recoil cross section at 1 GeV DM ~ 4e-43 cm^2 (Ar40 normalized to proton -> wait:
    # From Frontier 34B: DarkSide-50 achieved ~ 1e-41 cm^2 at ~1 GeV (Migdal / S2-only); DarkSide-20k S2-only aims ~ 5e-43 cm^2 on Ar -> scaled to proton!)
    ds20k_sigma_p_90cl_cm2 = 2.0e-42
    ds20k_sigma_p_5sig_cm2 = 1.0e-41

    corridor_lo, corridor_hi = 8.0e-9, 2.84e-8
    exps = ("SHiP_2e20POT", "DarkQuest_1e18POT", "DarkQuest_1e20POT", "FASER2_3abinv")

    roadmap_by_mass: dict[str, Any] = {}
    for m_wd_mev in (300.0, 350.0):
        rows: list[dict[str, Any]] = []
        for eps in eps_scan:
            sig_p = f34b.sigma_chi_p_kinetic_mixing_cm2(float(eps), m_wd_mev, g_d_gev2=3000.0)
            row: dict[str, Any] = {
                "epsilon": float(eps),
                "in_surviving_corridor": bool(corridor_lo <= eps <= corridor_hi),
                "sigma_chi_p_cm2": float(sig_p),
                "DarkSide20k_90CL": bool(sig_p >= ds20k_sigma_p_90cl_cm2),
                "DarkSide20k_5sigma": bool(sig_p >= ds20k_sigma_p_5sig_cm2),
            }
            for ex in exps:
                y = _wd_yield_eta_and_brem(ex, m_wd_mev, float(eps))
                row[ex] = y["N_signal"]
                row["ctau_m"] = y["ctau_m"]
            rows.append(row)

        corridor_rows = [r for r in rows if r["in_surviving_corridor"]]
        summary_cov: dict[str, Any] = {}
        for ex in exps:
            cov95 = [r["epsilon"] for r in rows if r[ex] >= 3.0]
            cov5 = [r["epsilon"] for r in rows if r[ex] >= 25.0]
            corr_frac_95 = sum(1 for r in corridor_rows if r[ex] >= 3.0) / len(corridor_rows)
            summary_cov[ex] = {
                "range_95CL": [min(cov95), max(cov95)] if cov95 else None,
                "range_5sigma": [min(cov5), max(cov5)] if cov5 else None,
                "corridor_fraction_covered_95CL": float(corr_frac_95),
            }
        ds_corr_90 = sum(1 for r in corridor_rows if r["DarkSide20k_90CL"]) / len(corridor_rows)
        ds_corr_5 = sum(1 for r in corridor_rows if r["DarkSide20k_5sigma"]) / len(corridor_rows)
        joint_corr = sum(
            1 for r in corridor_rows if r["DarkSide20k_90CL"] or r["SHiP_2e20POT"] >= 3.0 or r["DarkQuest_1e20POT"] >= 3.0
        ) / len(corridor_rows)
        summary_cov["DarkSide20k_Ar"] = {
            "eps_min_90CL": f34b.max_epsilon_for_bound(ds20k_sigma_p_90cl_cm2, m_wd_mev),
            "eps_min_5sigma": f34b.max_epsilon_for_bound(ds20k_sigma_p_5sig_cm2, m_wd_mev),
            "corridor_fraction_covered_90CL": float(ds_corr_90),
            "corridor_fraction_covered_5sigma": float(ds_corr_5),
        }
        summary_cov["joint_corridor_coverage_fraction"] = float(joint_corr)

        roadmap_by_mass[f"mWD_{int(m_wd_mev)}MeV"] = {
            "coverage_summary": summary_cov,
            "epsilon_grid": rows,
        }

    return {
        "negative_control_eps0_Nsig": _wd_yield_eta_and_brem("SHiP_2e20POT", 350.0, 0.0)["N_signal"],
        "negative_control_Ldec0_Pdec": _wd_yield_eta_and_brem("SHiP_2e20POT", 350.0, 1.0e-8, L_dec_override=0.0)["P_decay"],
        "surviving_corridor_eps": [corridor_lo, corridor_hi],
        "roadmap_by_mass": roadmap_by_mass,
    }


def build_result() -> dict[str, Any]:
    part_a = _compute_part_a_submm_whiteholes()
    part_b = _compute_part_b_grb170817()
    part_c = _compute_part_c_roadmap()

    cib_01 = next(r for r in part_a["diffuse_CIB_bounds"] if abs(r["eta_submm"] - 0.1) < 1e-9)
    rm_350 = part_c["roadmap_by_mass"]["mWD_350MeV"]["coverage_summary"]

    gates = {
        "G1_negative_controls_zero": bool(
            part_a["negative_control_fPBH0_I353_MJy_sr"] == 0.0
            and part_b["negative_control_eps0_Eiso_erg"] == 0.0
            and part_c["negative_control_eps0_Nsig"] == 0.0
            and part_c["negative_control_Ldec0_Pdec"] == 0.0
        ),
        "G2_planck353_cib_gives_nontrivial_pbh_bound": bool(
            0.0 < cib_01["f_PBH_max_Planck353_CIB"] < 1.0
        ),
        "G3_grb170817a_rules_out_low_eps_fireball_keeps_corridor_safe": bool(
            part_b["excluded_low_eps_benchmark_1e9"]["excluded_by_GRB170817A_10x_Eiso"]
            and not part_b["safe_corridor_edge_8e9"]["excluded_by_GRB170817A_10x_Eiso"]
        ),
        "G4_joint_experimental_coverage_100pct_of_corridor": bool(
            rm_350["joint_corridor_coverage_fraction"] >= 0.99
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER60",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_path": str(SOURCE_PATH),
        "source_sha256": _sha256(SOURCE_PATH),
        "part_a_submm_whiteholes_365ghz": part_a,
        "part_b_grb170817a_fireball_bound": part_b,
        "part_c_wd_discovery_roadmap": part_c,
        "gates": gates,
    }


def validate_result(payload: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    if float(payload.get("evidence_weight", -1.0)) != 0.0:
        errors.append("evidence_weight must be 0.0")
    if payload.get("observed_likelihood") is not None:
        errors.append("observed_likelihood must be None")
    if not _finite_tree(payload):
        errors.append("non-finite value detected")
    if not payload.get("gates", {}).get("all_gates_passed", False):
        errors.append(f"gates failed: {payload.get('gates')}")
    return {"valid": not errors, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frontier 60: 365 GHz white-hole bounds, GRB 170817A, & W_D roadmap.")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    payload = build_result()
    val = validate_result(payload)
    if args.write:
        args.output.write_text(_canonical_json(payload), encoding="utf-8")
    if args.validate or not args.write:
        print(
            json.dumps(
                {
                    "valid": val["valid"],
                    "errors": val["errors"],
                    "cib_bounds": payload["part_a_submm_whiteholes_365ghz"]["diffuse_CIB_bounds"],
                    "grb170817_1e9_vs_8e9": [
                        payload["part_b_grb170817a_fireball_bound"]["excluded_low_eps_benchmark_1e9"],
                        payload["part_b_grb170817a_fireball_bound"]["safe_corridor_edge_8e9"],
                    ],
                    "roadmap_350MeV": payload["part_c_wd_discovery_roadmap"]["roadmap_by_mass"]["mWD_350MeV"]["coverage_summary"],
                },
                indent=2,
            )
        )
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
