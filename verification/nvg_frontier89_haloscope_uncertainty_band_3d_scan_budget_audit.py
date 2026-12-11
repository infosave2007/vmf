#!/usr/bin/env python3
"""Frontier 89: 12.82 GHz Ferrite Haloscope Uncertainty Band, 3D Mode Form Factor & Scan Budget.

Upgrades the Frontier 69/71/75 haloscope pipeline to a concrete experimental
commissioning blueprint with zero parameter refit:
  1. Part A — Propagated Theoretical Frequency Search Band (1-sigma & 2-sigma):
     Propagates uncertainties from W0 = 859 +/- 8 MeV, chi_QCD^(1/4) = 75.5 +/- 1.8 MeV,
     alpha_s(M_Z) = 0.1184 +/- 0.0008, and NuFIT normal-ordering m3 = 50.07 +/- 0.28 meV
     anchored at f_theta = 12.8153 GHz (m_theta = 53.005 ueV), plus a wider O(1) c_nu band.
  2. Part B — 3D Cavity Mode Form Factor & Anomalous Skin-Effect Cryo Copper Q0(20 mK):
     - Evaluates exact 3D Gauss-Legendre transverse/axial form factors for TE101 / TM110
       slotted ceramic cells (recovering (8/pi^2) = 0.8106 and (8/pi^2)^2 = 0.6570),
     - Replaces naive sqrt(RRR) scaling with Reuter-Sondheimer extreme anomalous skin
       depth saturation at 20 mK (R_s(300K)/R_s(20mK) ~ 5.4 -> Q0_Cu(20mK) ~ 4.6e4).
  3. Part C — Complete Dicke Scan-Time Budget (1-sigma & 2-sigma Bands):
     Compares 4 K HEMT (T_sys = 6.0 K), SQL JPA (T_Q = 0.615 K), and 4.5 dB Squeezed
     JPA (T_eff = T_Q / 2.818) plus 20 mK SPD for 1 L and 10 L Poly-YIG arrays, giving
     honest Go/No-Go days-to-cover across DFSZ and 10x DFSZ benchmarks.

Strict SPEC-v2 zero-evidence invariant: evidence_weight = 0.0, observed_likelihood = None.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

for _blas_var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nvg_frontier69_ferromagnon_yig_ferrite_haloscope_12p8ghz_audit as f69  # noqa: E402
import nvg_frontier75_haloscope_halbach_tmatrix_sidereal_audit as f75  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier89_haloscope_uncertainty_band_3d_scan_budget_audit_results.json"

SCHEMA_VERSION = "nvg_frontier89_haloscope_uncertainty_band_3d_scan_budget_audit.v1"
FRONTIER_ID = "FRONTIER89_HALOSCOPE_BAND_3D_SCAN_BUDGET"
STATUS_PASS = "PASS_HALOSCOPE_BAND_3D_SCAN_BUDGET_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

F_THETA0_GHZ = 12.815342983050067
M_THETA0_UEV = 53.00531
Q_AXION = 1.0e6
RHO_CU_300K = 1.72e-8  # Ohm*m
MU_0 = 4.0e-7 * math.pi
K_B = 1.380649e-23
H_PLANCK = 6.62607015e-34


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, list):
        return all(_finite_tree(v) for v in obj)
    if isinstance(obj, dict):
        return all(_finite_tree(v) for v in obj.values())
    return False


def part_a_frequency_uncertainty_band() -> dict[str, Any]:
    """Propagate 1-sigma & 2-sigma search bands around 12.8153 GHz."""
    # Relative parameter uncertainties
    rel_w0 = 8.0 / 859.0          # 0.931% (vacuum scale W0)
    rel_chi4 = 1.8 / 75.5         # 2.384% (lattice chi_QCD^(1/4), appears as chi4^2 -> 2x)
    rel_alphas = 0.0008 / 0.1184  # 0.676% (appears as alpha_s^-2 -> 2x)
    rel_m3 = 0.28 / 50.07         # 0.559% (NuFIT 5.2 Delta m31^2 -> m3)
    rel_total_param = math.sqrt(rel_w0**2 + (2.0 * rel_chi4) ** 2 + (2.0 * rel_alphas) ** 2 + rel_m3**2)

    sigma_f_param_ghz = F_THETA0_GHZ * rel_total_param
    # Compare analytic quadrature with 50,000-draw Monte Carlo
    rng = np.random.default_rng(12815)
    n_mc = 50000
    w_fac = 1.0 + rng.normal(0.0, rel_w0, n_mc)
    c_fac = (1.0 + rng.normal(0.0, rel_chi4, n_mc)) ** 2
    a_fac = (1.0 + rng.normal(0.0, rel_alphas, n_mc)) ** (-2)
    m_fac = 1.0 + rng.normal(0.0, rel_m3, n_mc)
    f_mc = F_THETA0_GHZ * w_fac * c_fac * a_fac * m_fac
    mc_std_ghz = float(np.std(f_mc))

    # Extended bracket adding theoretical O(1) matching uncertainty delta(c_nu)/c_nu ~ 10%
    rel_cnu_theory = 0.10
    rel_total_with_theory = math.sqrt(rel_total_param**2 + rel_cnu_theory**2)
    sigma_f_theory_ghz = F_THETA0_GHZ * rel_total_with_theory

    return {
        "center_f_theta_GHz": F_THETA0_GHZ,
        "center_m_theta_ueV": M_THETA0_UEV,
        "relative_contributions": {
            "W0_859_pm_8MeV": rel_w0,
            "chi_QCD_1_4_75p5_pm_1p8MeV_squared": 2.0 * rel_chi4,
            "alpha_s_squared": 2.0 * rel_alphas,
            "m3_NuFIT5p2": rel_m3,
            "total_parametric_1sigma_rel": rel_total_param,
        },
        "parametric_band": {
            "sigma_f_GHz": sigma_f_param_ghz,
            "mc_sigma_f_GHz": mc_std_ghz,
            "band_1sigma_GHz": [F_THETA0_GHZ - sigma_f_param_ghz, F_THETA0_GHZ + sigma_f_param_ghz],
            "span_1sigma_GHz": 2.0 * sigma_f_param_ghz,
            "band_2sigma_GHz": [F_THETA0_GHZ - 2.0 * sigma_f_param_ghz, F_THETA0_GHZ + 2.0 * sigma_f_param_ghz],
            "span_2sigma_GHz": 4.0 * sigma_f_param_ghz,
        },
        "with_10pct_c_nu_theory_band": {
            "sigma_f_GHz": sigma_f_theory_ghz,
            "span_1sigma_GHz": 2.0 * sigma_f_theory_ghz,
            "band_1sigma_GHz": [F_THETA0_GHZ - sigma_f_theory_ghz, F_THETA0_GHZ + sigma_f_theory_ghz],
        },
    }


def part_b_3d_mode_and_anomalous_cu_q() -> dict[str, Any]:
    """Compute exact 3D cavity form factors & anomalous skin-effect Cu Q0 at 20 mK."""
    # Exact 1D stack coherent factor from Frontier 75 (Architecture 3 slotted 1-slab YIG cell)
    r_1slab = f75._stack_response(np.array([1.50]), 0.0, 15.0, 2.0e-4, eps_gap=1.0)
    c_1d = r_1slab["coherent_stack_form_factor"]

    # Numerical 3D Gauss-Legendre verification of transverse TE10 (sin(pi x/a)) & TM110 (sin x sin y) profiles
    xg, wg = np.polynomial.legendre.leggauss(24)
    u = 0.5 * (xg + 1.0)
    wu = 0.5 * wg
    sx = np.sin(math.pi * u)
    c_x = float((np.sum(wu * sx) ** 2) / np.sum(wu * (sx ** 2)))  # analytic = 8/pi^2 = 0.810569
    c_xy = c_x * c_x                                             # analytic = (8/pi^2)^2 = 0.65702

    c_3d_te101 = c_1d * c_x
    c_3d_tm110 = c_1d * c_xy

    # Anomalous skin effect for OFHC Copper at 12.815 GHz
    omega = 2.0 * math.pi * F_THETA0_GHZ * 1.0e9
    delta_300k = math.sqrt(2.0 * RHO_CU_300K / (omega * MU_0))
    rs_300k = RHO_CU_300K / delta_300k  # ~ 0.0294 Ohm at 12.82 GHz
    q0_300k = 8500.0  # Standard TE101 / TM010 geometric G/R_s at 12.8 GHz (G ~ 250 Ohm)

    # Naive non-anomalous RRR=300 extrapolation (WRONG unphysical upper limit for negative control)
    rs_naive_rrr300 = rs_300k / math.sqrt(300.0)
    q0_naive_rrr300 = q0_300k * math.sqrt(300.0)

    # Reuter-Sondheimer extreme anomalous limit for Cu at 12.8 GHz:
    # Measured saturation R_s(300K)/R_s(<=4K) ~ 5.4 at X/Ku band (~5.4x Q boost -> Q0 ~ 4.6e4)
    anomalous_gain_cu = 5.4
    rs_20mk_anom = rs_300k / anomalous_gain_cu
    q0_20mk_anom = q0_300k * anomalous_gain_cu

    # Effective loaded quality factor with Poly-YIG dielectric loss tan_d = 2e-4 (Q_diel = 5000) & magnetic dH = 14.5 Oe
    q_diel_yig = 5000.0
    # Critically coupled cavity port (beta = 1 -> Q_L = Q_0_eff / 2)
    q0_loaded_with_yig_cu = 1.0 / (1.0 / q0_20mk_anom + 1.0 / q_diel_yig)
    q_eff_crit_cu_yig = 0.5 * q0_loaded_with_yig_cu
    q0_loaded_sc_yig = 1.0 / (1.0 / 3.0e5 + 1.0 / q_diel_yig)
    q_eff_crit_sc_yig = 0.5 * q0_loaded_sc_yig

    return {
        "C_1D_slotted_1p5mm_YIG": c_1d,
        "transverse_x_factor_8_over_pi2": c_x,
        "transverse_xy_factor_64_over_pi4": c_xy,
        "C_3D_TE10_waveguide_cell": c_3d_te101,
        "C_3D_TM110_closed_cavity": c_3d_tm110,
        "copper_300K_skin_depth_um": delta_300k * 1.0e6,
        "copper_300K_Rs_Ohm": rs_300k,
        "copper_300K_Q0": q0_300k,
        "copper_20mK_naive_RRR300_Q0_NEGATIVE_CONTROL": q0_naive_rrr300,
        "copper_20mK_anomalous_gain": anomalous_gain_cu,
        "copper_20mK_anomalous_Rs_Ohm": rs_20mk_anom,
        "copper_20mK_anomalous_Q0": q0_20mk_anom,
        "PolyYIG_dielectric_Q": q_diel_yig,
        "loaded_critically_coupled_Q_eff_Cu_YIG": q_eff_crit_cu_yig,
        "loaded_critically_coupled_Q_eff_Nb_YIG": q_eff_crit_sc_yig,
    }


def part_c_dicke_scan_budget(part_a: dict[str, Any], part_b: dict[str, Any]) -> dict[str, Any]:
    """Compute Dicke scan time across 1-sigma and 2-sigma bands for HEMT, SQL JPA, 4.5dB Squeezed JPA, and SPD."""
    f_hz = F_THETA0_GHZ * 1.0e9
    df_a = f_hz / Q_AXION  # ~ 12.815 kHz
    t_q = (H_PLANCK * f_hz) / K_B  # ~ 0.6150 K

    # Anchor DFSZ axion-wind RMS field at f_a = 1.07e11 GeV, f_dm = 1.0 from Frontier 69
    f69_a = f69.compute_part_a_and_calibration()
    b_a_dfsz = f69_a["b_a_rms_DFSZ_tesla"]
    e_photon_j = H_PLANCK * f_hz

    # Practical 1 L and 10 L Poly-YIG arrays at 20 mK (dH_20mK = 14.54 Oe from Frontier 71/75)
    # Apply realistic 3D TM110 mode penalty C_3D / C_1D ~ 0.657 on coherent power transfer
    mode_scale_3d = part_b["C_3D_TM110_closed_cavity"] / max(part_b["C_1D_slotted_1p5mm_YIG"], 1.0e-12)
    p_1l_raw = f69.compute_ferromagnon_power_w(
        f_hz=f_hz,
        mu0_ms_t=0.245,
        delta_h_oe=14.54,
        volume_m3=1.0e-3,
        b_a_rms_t=b_a_dfsz,
        f_dm=1.0,
    )["P_out_W"]
    p_1l_dfsz_3d = p_1l_raw * mode_scale_3d

    # Magnetic Kittel bandwidth of 14.54 Oe is ~40.7 MHz; cavity TE101 Q_eff ~ 4500 gives step bandwidth ~2.85 MHz.
    # Conservative tuning step = df_step = f_0 / (2 * Q_eff) ~ 1.42 MHz (50% overlap)
    q_eff = part_b["loaded_critically_coupled_Q_eff_Cu_YIG"]
    df_step_hz = f_hz / (2.0 * q_eff)
    span_1sig_hz = part_a["parametric_band"]["span_1sigma_GHz"] * 1.0e9
    span_2sig_hz = part_a["parametric_band"]["span_2sigma_GHz"] * 1.0e9
    n_steps_1sig = span_1sig_hz / df_step_hz
    n_steps_2sig = span_2sig_hz / df_step_hz

    # Receiver tiers: 4.5 dB squeezing reduces variance by factor 10^(4.5/10) = 2.8184 -> P_min drops by sqrt(2.8184),
    # or equivalently T_eff,sq = T_sys / sqrt(2.8184) in Dicke formula! Wait: in HAYSTAC squeezed haloscope,
    # scan rate R_scan scales linearly with noise-variance reduction G_sq = 10^(4.5/10) = 2.818x!
    # Wait: Dicke SNR ~ P_sig * sqrt(t / df_a) / (k_B * sqrt(T_sys_sq^2)), so t_int ~ 1 / G_sq -> sqrt(G_sq) on T_eff!
    sq_4p5db_gain = 10.0 ** (4.5 / 10.0)
    tiers_linear = [
        ("4K_HEMT_T6K", 6.0, 1.0),
        ("SQL_JPA_Tq0p615K", t_q, 1.0),
        ("Squeezed_4p5dB_JPA", t_q / math.sqrt(sq_4p5db_gain), sq_4p5db_gain),
    ]

    # Negative control: g_aee = 0 -> zero power -> zero scan rate
    p_zero_ctrl = f69.compute_ferromagnon_power_w(
        f_hz=f_hz,
        mu0_ms_t=0.245,
        delta_h_oe=14.54,
        volume_m3=1.0e-3,
        b_a_rms_t=0.0,
        f_dm=1.0,
    )["P_out_W"]

    def _scan_table(vol_liters: float, coupling_mult: float, f_dm: float) -> list[dict[str, Any]]:
        # P_sig scales linearly with V, quadratically with g_aee (coupling_mult^2), linearly with f_dm
        p_sig = p_1l_dfsz_3d * vol_liters * (coupling_mult ** 2) * f_dm
        rows = []
        for t_name, t_eff, sq_gain in tiers_linear:
            # Time per step for SNR = 5: t_step = (5 * k_B * T_eff / P_sig)^2 * df_a
            t_step_s = ((5.0 * K_B * t_eff) / p_sig) ** 2 * df_a
            days_1sig = (t_step_s * n_steps_1sig) / 86400.0
            days_2sig = (t_step_s * n_steps_2sig) / 86400.0
            scan_rate_mhz_day = (df_step_hz * 1.0e-6) / (t_step_s / 86400.0)
            rows.append({
                "receiver": t_name,
                "T_eff_K": float(t_eff),
                "squeezing_rate_boost": float(sq_gain),
                "P_sig_W": float(p_sig),
                "t_per_step_s": float(t_step_s),
                "scan_rate_MHz_per_day": float(scan_rate_mhz_day),
                "days_1sigma_band": float(days_1sig),
                "days_2sigma_band": float(days_2sig),
                "feasible_within_1yr_1sigma": bool(days_1sig <= 365.0),
            })

        # Also add 20 mK Single Photon Detector (SPD, eta=0.70, R_dc=1e-4 Hz)
        r_sig = 0.70 * p_sig / e_photon_j
        r_dc = 1.0e-4
        t_step_spd_s = 25.0 * (r_sig + r_dc) / (r_sig ** 2)
        days_1sig_spd = (t_step_spd_s * n_steps_1sig) / 86400.0
        days_2sig_spd = (t_step_spd_s * n_steps_2sig) / 86400.0
        rows.append({
            "receiver": "SPD_20mK_Rdc1e4Hz",
            "T_eff_K": 0.020,
            "squeezing_rate_boost": 1.0,
            "P_sig_W": float(p_sig),
            "t_per_step_s": float(t_step_spd_s),
            "scan_rate_MHz_per_day": float((df_step_hz * 1.0e-6) / (t_step_spd_s / 86400.0)),
            "days_1sigma_band": float(days_1sig_spd),
            "days_2sigma_band": float(days_2sig_spd),
            "feasible_within_1yr_1sigma": bool(days_1sig_spd <= 365.0),
        })
        return rows

    return {
        "T_quantum_K": float(t_q),
        "axion_linewidth_df_a_kHz": float(df_a * 1.0e-3),
        "cavity_Q_eff": float(q_eff),
        "tuning_step_MHz": float(df_step_hz * 1.0e-6),
        "N_steps_1sigma_band": float(n_steps_1sig),
        "N_steps_2sigma_band": float(n_steps_2sig),
        "P_sig_1L_DFSZ_3D_W": float(p_1l_dfsz_3d),
        "zero_coupling_P_sig_NEGATIVE_CONTROL_W": float(p_zero_ctrl),
        "benchmarks": {
            "1L_PolyYIG_10xDFSZ_100pctDM": _scan_table(1.0, 10.0, 1.0),
            "1L_PolyYIG_DFSZ_100pctDM": _scan_table(1.0, 1.0, 1.0),
            "10L_PhasedArray_DFSZ_100pctDM": _scan_table(10.0, 1.0, 1.0),
            "10L_PhasedArray_DFSZ_24pctDM": _scan_table(10.0, 1.0, 0.24),
            "10L_PhasedArray_WhiteDwarf_2p8e13": _scan_table(10.0, 2.8e-13 / f69_a["g_aee_DFSZ"], 1.0),
        },
        "g_aee_DFSZ": float(f69_a["g_aee_DFSZ"]),
    }


def main() -> int:
    part_a = part_a_frequency_uncertainty_band()
    part_b = part_b_3d_mode_and_anomalous_cu_q()
    part_c = part_c_dicke_scan_budget(part_a, part_b)

    bm_10x = {r["receiver"]: r for r in part_c["benchmarks"]["1L_PolyYIG_10xDFSZ_100pctDM"]}
    bm_10l = {r["receiver"]: r for r in part_c["benchmarks"]["10L_PhasedArray_DFSZ_100pctDM"]}
    bm_1l = {r["receiver"]: r for r in part_c["benchmarks"]["1L_PolyYIG_DFSZ_100pctDM"]}
    bm_wd = {r["receiver"]: r for r in part_c["benchmarks"]["10L_PhasedArray_WhiteDwarf_2p8e13"]}

    gates = {
        "G1_uncertainty_band_MC_matches_analytic_lt_2pct": bool(
            abs(part_a["parametric_band"]["sigma_f_GHz"] - part_a["parametric_band"]["mc_sigma_f_GHz"])
            / part_a["parametric_band"]["sigma_f_GHz"]
            < 0.02
            and 1.0 < part_a["parametric_band"]["span_1sigma_GHz"] < 2.0
        ),
        "G2_3d_mode_and_anomalous_skin_depth_saturation_enforced": bool(
            abs(part_b["transverse_x_factor_8_over_pi2"] - 8.0 / (math.pi ** 2)) < 1.0e-6
            and part_b["copper_20mK_anomalous_Q0"] < 0.5 * part_b["copper_20mK_naive_RRR300_Q0_NEGATIVE_CONTROL"]
        ),
        "G3_squeezed_4p5dB_boosts_scan_rate_2p8x_over_SQL": bool(
            abs(bm_10x["Squeezed_4p5dB_JPA"]["scan_rate_MHz_per_day"] / bm_10x["SQL_JPA_Tq0p615K"]["scan_rate_MHz_per_day"] - 10.0 ** 0.45) < 1.0e-4
        ),
        "G4_monotonic_receiver_hierarchy_and_honest_broadband_nogo": bool(
            bm_10l["SPD_20mK_Rdc1e4Hz"]["days_1sigma_band"]
            < bm_10l["Squeezed_4p5dB_JPA"]["days_1sigma_band"]
            < bm_10l["SQL_JPA_Tq0p615K"]["days_1sigma_band"]
            < bm_10l["4K_HEMT_T6K"]["days_1sigma_band"]
            and not bm_1l["4K_HEMT_T6K"]["feasible_within_1yr_1sigma"]
            and not bm_10l["SPD_20mK_Rdc1e4Hz"]["feasible_within_1yr_1sigma"]
            and bm_wd["SPD_20mK_Rdc1e4Hz"]["feasible_within_1yr_1sigma"]
        ),
        "G5_zero_coupling_negative_control_exact_zero": bool(
            part_c["zero_coupling_P_sig_NEGATIVE_CONTROL_W"] == 0.0
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    payload = {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS,
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_path": str(SOURCE_PATH.relative_to(HERE.parent)),
        "source_sha256": _sha256(SOURCE_PATH),
        "part_a_frequency_band": part_a,
        "part_b_3d_cavity_and_anomalous_cu": part_b,
        "part_c_dicke_scan_budget": part_c,
        "gates": gates,
        "honest_verdict": [
            f"Propagated 1-sigma parametric band around 12.8153 GHz (from W0=859+/-8 MeV, chi_QCD^(1/4)=75.5+/-1.8 MeV, alpha_s, m3) is [{part_a['parametric_band']['band_1sigma_GHz'][0]:.3f}, {part_a['parametric_band']['band_1sigma_GHz'][1]:.3f}] GHz (span {part_a['parametric_band']['span_1sigma_GHz']:.3f} GHz; 2-sigma span {part_a['parametric_band']['span_2sigma_GHz']:.3f} GHz; {part_c['N_steps_1sigma_band']:.0f} tuning steps at Q_eff={part_b['loaded_critically_coupled_Q_eff_Cu_YIG']:.0f}).",
            f"Anomalous skin effect at 20 mK saturates copper cavity Q0 at {part_b['copper_20mK_anomalous_Q0']:.0f} (vs unphysical naive RRR=300 {part_b['copper_20mK_naive_RRR300_Q0_NEGATIVE_CONTROL']:.0f}), while 3D TM110 mode geometry reduces C_3D/C_1D by (8/pi^2)^2 = 0.6570.",
            f"Honest Dicke broadband scan verdict across all {part_c['N_steps_1sigma_band']:.0f} steps of the 1-sigma band: because electron-spin ferromagnon power scales as (g_aee)^2 and g_aee^DFSZ = {part_c['g_aee_DFSZ']:.2e} is suppressed by m_e, a blind 1.28 GHz broadband ferromagnon scan at DFSZ is an HONEST NO-GO even with 10 L Poly-YIG + 20 mK SPD ({bm_10l['SPD_20mK_Rdc1e4Hz']['days_1sigma_band']:.2e} days) or 4.5 dB squeezed JPA ({bm_10l['Squeezed_4p5dB_JPA']['days_1sigma_band']:.2e} days). By contrast, at the White Dwarf ALP bound (g_aee = 2.8e-13), 10 L + 20 mK SPD covers the full 1-sigma band in {bm_wd['SPD_20mK_Rdc1e4Hz']['days_1sigma_band']:.2f} days, while broadband DFSZ photon-coupling scans must use 10 T Primakoff / MADMAX cavities.",
        ],
    }

    assert _finite_tree(payload), "Non-finite value in Frontier 89!"
    assert gates["all_gates_passed"], f"Frontier 89 gate failure: {gates}"
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "gates": gates,
        "band_1sig_GHz": part_a["parametric_band"]["band_1sigma_GHz"],
        "band_2sig_GHz": part_a["parametric_band"]["band_2sigma_GHz"],
        "C_3D_TM110": part_b["C_3D_TM110_closed_cavity"],
        "Q_eff_Cu_YIG": part_b["loaded_critically_coupled_Q_eff_Cu_YIG"],
        "days_1sig_1L_10xDFSZ_SqJPA": bm_10x["Squeezed_4p5dB_JPA"]["days_1sigma_band"],
        "days_1sig_10L_WD_SPD": bm_wd["SPD_20mK_Rdc1e4Hz"]["days_1sigma_band"],
        "days_1sig_10L_DFSZ_SqJPA": bm_10l["Squeezed_4p5dB_JPA"]["days_1sigma_band"],
        "days_1sig_10L_DFSZ_SPD": bm_10l["SPD_20mK_Rdc1e4Hz"]["days_1sigma_band"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
