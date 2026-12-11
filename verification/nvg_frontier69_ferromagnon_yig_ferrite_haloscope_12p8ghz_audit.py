#!/usr/bin/env python3
"""Frontier 69: Ferromagnon (QUAX-class) YIG & Polycrystalline Ferrite Haloscope at 12.82 GHz.

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Re-evaluates the NVG theta-dark-matter search (anchored at m_theta = 53.0 ueV ->
f_theta = 12.815 GHz, f_a = 1.07e11 GeV, g_aee^DFSZ = 1.59e-15) using electron-spin
ferromagnon conversion (axion-wind b_a in YIG / microwave ferrites at B_0 = 0.457 T)
instead of a 10 T superconducting Primakoff photon cavity:
  Part A: Exact axion-wind effective magnetic field b_a [T], natural-unit SI check,
          and cross-calibration against published QUAX sensitivity scale.
  Part B: 5 magnetic materials (Single-crystal YIG, Polycrystalline YIG, microwave
          LiZn/NiZn ferrite, conductive MnZn power ferrite no-go, self-biased BaFe)
          including skin-depth check, linewidth, and buildable volume scaling (V / dH).
  Part C: 4 receiver tiers (300 K LNA, 4 K HEMT, 0.62 K JPA, 20 mK Single-Photon SPD
          with explicit blackbody dark-count check) vs. White-Dwarf bound, QUAX, and
          10 T Primakoff cavities.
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

sys.dont_write_bytecode = True

VER = Path(__file__).resolve().parent
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier69_ferromagnon_yig_ferrite_haloscope_12p8ghz_audit_results.json"

SCHEMA_VERSION = "nvg_frontier69_ferromagnon_yig_ferrite_haloscope_12p8ghz_audit.v1"
FRONTIER_ID = "FRONTIER69_FERROMAGNON_YIG_FERRITE_HALOSCOPE_12P8GHZ"
STATUS_PASS = "PASS_FERROMAGNON_YIG_FERRITE_HALOSCOPE_12P8GHZ_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

# Exact SI constants
H_PLANCK = 6.62607015e-34
HBAR = H_PLANCK / (2.0 * math.pi)
C_LIGHT = 299792458.0
K_B = 1.380649e-23
EV_TO_J = 1.602176634e-19
GEV_TO_J = 1.0e9 * EV_TO_J
MU_0 = 4.0e-7 * math.pi
ALPHA_EM = 1.0 / 137.035999177
E_NAT = math.sqrt(4.0 * math.pi * ALPHA_EM)  # Heaviside-Lorentz unit charge
GAMMA_E_RAD_S_T = 1.76085963023e11  # electron gyromagnetic ratio |g_e|*mu_B/hbar [rad/(s*T)]
M_E_GEV = 0.00051099895069

# Exact Heaviside-Lorentz natural conversions
GEV3_TO_M3 = (GEV_TO_J / (HBAR * C_LIGHT)) ** 3
T_TO_GEV2 = math.sqrt(1.0 / (MU_0 * GEV_TO_J * GEV3_TO_M3))  # ~1.9535e-16 GeV^2 / T

# Repo anchors (matching calc_theta_haloscope_v2.py & calc_theta_haloscope_design.py)
M_THETA_UEV = 53.0
F_A_GEV = 1.07e11
RHO_DM_GEV_CM3 = 0.40
V_HALO_M_S = 2.2e5
Q_AXION = 1.0e6
F_DM_COHERENT = 0.24  # conservative subcomponent fraction from calc_theta_haloscope_design.py


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def _finite_tree(x: Any) -> bool:
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return True
    if isinstance(x, (int, float)):
        return math.isfinite(float(x))
    if isinstance(x, Mapping):
        return all(_finite_tree(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(_finite_tree(v) for v in x)
    return False


def compute_axion_wind_field(
    *,
    g_aee: float,
    rho_dm_gev_cm3: float = RHO_DM_GEV_CM3,
    v_halo_m_s: float = V_HALO_M_S,
) -> float:
    """Exact RMS effective axion-wind magnetic field b_a [Tesla] from grad(a)."""
    if g_aee <= 0.0 or rho_dm_gev_cm3 <= 0.0:
        return 0.0
    rho_gev4 = (rho_dm_gev_cm3 * 1.0e6) / GEV3_TO_M3
    b_nat_gev2 = (g_aee / E_NAT) * (v_halo_m_s / C_LIGHT) * math.sqrt(rho_gev4)
    return b_nat_gev2 / T_TO_GEV2


def compute_ferromagnon_power_w(
    *,
    f_hz: float,
    mu0_ms_t: float,
    delta_h_oe: float,
    volume_m3: float,
    b_a_rms_t: float,
    f_dm: float = 1.0,
    q_axion: float = Q_AXION,
    f_pol: float = 1.0 / 3.0,
) -> dict[str, float]:
    """Critically coupled ferromagnon readout power P_out [W] on resonance."""
    omega_0 = 2.0 * math.pi * f_hz
    tau_a = q_axion / omega_0
    delta_h_t = delta_h_oe * 1.0e-4
    tau_m = 2.0 / (GAMMA_E_RAD_S_T * delta_h_t)
    tau_eff = 1.0 / (1.0 / tau_m + 1.0 / tau_a)
    df_magnon_hz = (GAMMA_E_RAD_S_T * delta_h_t) / (2.0 * math.pi)
    if mu0_ms_t <= 0.0 or volume_m3 <= 0.0 or b_a_rms_t <= 0.0:
        return {
            "P_out_W": 0.0,
            "tau_m_s": tau_m,
            "tau_eff_s": tau_eff,
            "df_magnon_MHz": df_magnon_hz * 1.0e-6,
        }
    m_s_a_m = mu0_ms_t / MU_0
    # Critically coupled port receives 1/2 of spin absorption: (1/2) * (1/2) * f_pol * omega_0 * gamma_e * M_s * V_s * tau_eff * b_a_rms^2
    p_out = 0.25 * f_pol * omega_0 * GAMMA_E_RAD_S_T * m_s_a_m * volume_m3 * tau_eff * (b_a_rms_t ** 2) * f_dm
    return {
        "P_out_W": p_out,
        "tau_m_s": tau_m,
        "tau_eff_s": tau_eff,
        "df_magnon_MHz": df_magnon_hz * 1.0e-6,
    }


def compute_part_a_and_calibration() -> dict[str, Any]:
    f_theta = (M_THETA_UEV * 1.0e-6 * EV_TO_J) / H_PLANCK
    b_res_t = (2.0 * math.pi * f_theta) / GAMMA_E_RAD_S_T
    g_aee_dfsz = (M_E_GEV / F_A_GEV) / 3.0  # DFSZ electron coupling (sin^2(beta) ~ 1 -> factor 1/3)
    b_a_dfsz = compute_axion_wind_field(g_aee=g_aee_dfsz)

    # Published QUAX reference check (g_aee = 1.7e-11, rho = 0.45 GeV/cm^3, 10.4 GHz, 80 cm^3 YIG, dH = 1.0 Oe)
    b_a_quax = compute_axion_wind_field(g_aee=1.7e-11, rho_dm_gev_cm3=0.45)
    p_quax = compute_ferromagnon_power_w(
        f_hz=10.4e9,
        mu0_ms_t=0.245,
        delta_h_oe=1.0,
        volume_m3=80.0e-6,
        b_a_rms_t=b_a_quax,
        f_dm=1.0,
    )

    return {
        "m_theta_ueV": M_THETA_UEV,
        "f_theta_GHz": f_theta * 1.0e-9,
        "axion_linewidth_kHz": (f_theta / Q_AXION) * 1.0e-3,
        "tuning_B0_tesla": b_res_t,
        "f_a_GeV": F_A_GEV,
        "g_aee_DFSZ": g_aee_dfsz,
        "T_to_GeV2": T_TO_GEV2,
        "b_a_rms_DFSZ_tesla": b_a_dfsz,
        "quax_crosscheck_g1p7e11": {
            "b_a_rms_tesla": b_a_quax,
            "P_out_W_80cm3": p_quax["P_out_W"],
        },
    }


def compute_ferrite_material_comparison(part_a: Mapping[str, Any]) -> list[dict[str, Any]]:
    f_hz = part_a["f_theta_GHz"] * 1.0e9
    omega_0 = 2.0 * math.pi * f_hz
    b_a_dfsz = part_a["b_a_rms_DFSZ_tesla"]
    e_photon_j = H_PLANCK * f_hz

    materials = [
        ("SingleCrystal_YIG", 0.245, 0.5, 10.0, 1.0e10, part_a["tuning_B0_tesla"], "Very expensive defect-free spheres (~$10k+ at 10 cm^3)"),
        ("Polycrystal_YIG", 0.245, 20.0, 1000.0, 1.0e10, part_a["tuning_B0_tesla"], "Sintered ceramic YIG bricks (~$500-$1500 for 1 L); easy machining"),
        ("Microwave_LiZn_NiZn_Ferrite", 0.450, 40.0, 1000.0, 1.0e6, part_a["tuning_B0_tesla"], "Low-cost commercial microwave circulator ceramic (~$200-$500 for 1 L)"),
        ("Power_MnZn_Ferrite_NOGO", 0.450, 200.0, 1000.0, 1.0, part_a["tuning_B0_tesla"], "NO-GO: conductive (~1 Ohm*m) -> severe eddy/dielectric loss at 12.8 GHz"),
        ("SelfBiased_BaFe_Hexaferrite", 0.380, 80.0, 1000.0, 1.0e6, 0.0, "Zero external B magnet needed via uniaxial anisotropy, but broad 80 Oe linewidth"),
    ]

    rows = []
    for name, mu0_ms, d_h_oe, v_prac_cm3, rho_elec, b_ext, notes in materials:
        res_1cm3 = compute_ferromagnon_power_w(
            f_hz=f_hz,
            mu0_ms_t=mu0_ms,
            delta_h_oe=d_h_oe,
            volume_m3=1.0e-6,
            b_a_rms_t=b_a_dfsz,
            f_dm=1.0,
        )
        res_prac = compute_ferromagnon_power_w(
            f_hz=f_hz,
            mu0_ms_t=mu0_ms,
            delta_h_oe=d_h_oe,
            volume_m3=v_prac_cm3 * 1.0e-6,
            b_a_rms_t=b_a_dfsz,
            f_dm=1.0,
        )
        # Microwave skin depth with saturated mu_r ~ 1.0 (conservatively check eddy penetration)
        delta_skin_mm = math.sqrt((2.0 * rho_elec) / (omega_0 * MU_0)) * 1.0e3
        eddy_safe = delta_skin_mm > 100.0
        photons_per_day_dfsz = (res_prac["P_out_W"] / e_photon_j) * 86400.0
        rows.append(
            {
                "material": name,
                "mu0_Ms_T": mu0_ms,
                "delta_H_Oe": d_h_oe,
                "FoM_Ms_over_dH": mu0_ms / d_h_oe,
                "V_practical_cm3": v_prac_cm3,
                "V_times_FoM": v_prac_cm3 * (mu0_ms / d_h_oe),
                "rho_elec_Ohm_m": rho_elec,
                "skin_depth_12p8GHz_mm": delta_skin_mm,
                "eddy_safe_for_bulk": eddy_safe,
                "B_external_T": b_ext,
                "df_magnon_MHz": res_prac["df_magnon_MHz"],
                "P_out_1cm3_DFSZ_W": res_1cm3["P_out_W"],
                "P_out_practical_DFSZ_W": res_prac["P_out_W"],
                "DFSZ_photons_per_day_practical": photons_per_day_dfsz,
                "notes": notes,
            }
        )
    return rows


def compute_receiver_tiers(
    part_a: Mapping[str, Any],
    materials: list[dict[str, Any]],
) -> dict[str, Any]:
    f_hz = part_a["f_theta_GHz"] * 1.0e9
    df_a = part_a["axion_linewidth_kHz"] * 1.0e3
    e_photon_j = H_PLANCK * f_hz
    g_dfsz = part_a["g_aee_DFSZ"]
    t_q = H_PLANCK * f_hz / K_B

    poly_yig = next(r for r in materials if r["material"] == "Polycrystal_YIG")
    sc_yig = next(r for r in materials if r["material"] == "SingleCrystal_YIG")
    lizn = next(r for r in materials if r["material"] == "Microwave_LiZn_NiZn_Ferrite")

    # Solve SNR_target = R_sig * t / sqrt((R_sig + R_dc) * t) for SPD minimum signal rate R_sig [Hz]
    def _spd_r_min(r_dc: float, t_sec: float, snr_target: float = 5.0) -> float:
        # R_sig^2 * t^2 - snr^2 * R_sig * t - snr^2 * R_dc * t = 0
        # R_sig = (snr^2 + sqrt(snr^4 + 4*snr^2*R_dc*t)) / (2*t)
        s2 = snr_target ** 2
        return (s2 + math.sqrt(s2 * s2 + 4.0 * s2 * r_dc * t_sec)) / (2.0 * t_sec)

    # Check blackbody photon background across 100 kHz narrowband cavity filter at 50 mK vs 20 mK
    df_filter_hz = 1.0e5
    r_bb_50mk = df_filter_hz / math.expm1(t_q / 0.050)
    r_bb_20mk = df_filter_hz / math.expm1(t_q / 0.020)

    linear_tiers = [
        ("DIY_RoomTemp_300K_LNA", 350.0, 24.0 * 3600.0),
        ("Cryo_4K_HEMT", 6.0, 100.0 * 3600.0),
        ("Quantum_JPA", t_q, 100.0 * 3600.0),
    ]

    def _eval_material(mat_row: Mapping[str, Any]) -> dict[str, Any]:
        p_dfsz = mat_row["P_out_practical_DFSZ_W"]
        tiers_out = []
        for t_name, t_sys, t_sec in linear_tiers:
            # Dicke radiometer for matched filter bandwidth df_a: P_min = SNR * k_B * T_sys * sqrt(df_a / t_sec)
            p_min_w = 5.0 * K_B * t_sys * math.sqrt(df_a / t_sec)
            # P ~ g_aee^2 => g_min = g_dfsz * sqrt(P_min / P_dfsz)
            g_min = g_dfsz * math.sqrt(p_min_w / p_dfsz)
            t_dfsz_sec = ((5.0 * K_B * t_sys) / p_dfsz) ** 2 * df_a
            tiers_out.append(
                {
                    "tier": t_name,
                    "T_sys_K": t_sys,
                    "t_int_hr": t_sec / 3600.0,
                    "P_min_SNR5_W": p_min_w,
                    "g_aee_min_SNR5": g_min,
                    "ratio_to_DFSZ": g_min / g_dfsz,
                    "days_to_reach_DFSZ": t_dfsz_sec / 86400.0,
                }
            )

        # Tier 4: SPD at 20 mK (dark count R_dc = 1e-4 Hz, quantum efficiency eta = 0.70)
        eta_spd = 0.70
        r_dc = 1.0e-4 + r_bb_20mk
        t_spd_sec = 100.0 * 3600.0
        r_min_det = _spd_r_min(r_dc, t_spd_sec, 5.0)
        p_min_spd_w = (r_min_det / eta_spd) * e_photon_j
        g_min_spd = g_dfsz * math.sqrt(p_min_spd_w / p_dfsz)

        # Solve exact integration time to reach g_dfsz with SPD: R_sig_dfsz = eta * P_dfsz / E_ph
        r_sig_dfsz = eta_spd * p_dfsz / e_photon_j
        # (R_sig * t)^2 = 25 * (R_sig + R_dc) * t => t_dfsz = 25 * (R_sig + R_dc) / R_sig^2
        t_dfsz_spd_sec = 25.0 * (r_sig_dfsz + r_dc) / (r_sig_dfsz ** 2)

        tiers_out.append(
            {
                "tier": "SPD_20mK_PhotonCounter",
                "T_sys_K": 0.020,
                "t_int_hr": t_spd_sec / 3600.0,
                "R_dc_total_Hz": r_dc,
                "P_min_SNR5_W": p_min_spd_w,
                "g_aee_min_SNR5": g_min_spd,
                "ratio_to_DFSZ": g_min_spd / g_dfsz,
                "days_to_reach_DFSZ": t_dfsz_spd_sec / 86400.0,
            }
        )
        return {
            "material": mat_row["material"],
            "V_cm3": mat_row["V_practical_cm3"],
            "P_out_DFSZ_W": p_dfsz,
            "tiers": tiers_out,
        }

    # How much Polycrystal_YIG volume is needed with 20 mK SPD to hit DFSZ in 100 h (and at f_dm=0.24)?
    p_per_liter = poly_yig["P_out_DFSZ_W"] if "P_out_DFSZ_W" in poly_yig else poly_yig["P_out_practical_DFSZ_W"]
    r_sig_1l = 0.70 * p_per_liter / e_photon_j
    r_req_100h = _spd_r_min(1.0e-4 + r_bb_20mk, 100.0 * 3600.0, 5.0)
    liters_for_dfsz_100h = r_req_100h / r_sig_1l
    liters_for_dfsz_fdm024_100h = liters_for_dfsz_100h / F_DM_COHERENT

    return {
        "quantum_temp_K": t_q,
        "blackbody_rate_100kHz_at_50mK_Hz": r_bb_50mk,
        "blackbody_rate_100kHz_at_20mK_Hz": r_bb_20mk,
        "white_dwarf_g_aee_bound": 2.8e-13,
        "quax_published_g_aee_bound": 1.7e-11,
        "Polycrystal_YIG_1L": _eval_material(poly_yig),
        "Microwave_LiZn_NiZn_1L": _eval_material(lizn),
        "SingleCrystal_YIG_10cm3": _eval_material(sc_yig),
        "poly_YIG_liters_needed_for_DFSZ_100h_SPD": liters_for_dfsz_100h,
        "poly_YIG_liters_needed_for_DFSZ_fdm024_100h_SPD": liters_for_dfsz_fdm024_100h,
    }


def build_result() -> dict[str, Any]:
    part_a = compute_part_a_and_calibration()
    part_b = compute_ferrite_material_comparison(part_a)
    part_c = compute_receiver_tiers(part_a, part_b)

    # Negative controls
    neg_g0_field = compute_axion_wind_field(g_aee=0.0)
    neg_rho0_field = compute_axion_wind_field(g_aee=part_a["g_aee_DFSZ"], rho_dm_gev_cm3=0.0)
    neg_v0_power = compute_ferromagnon_power_w(
        f_hz=part_a["f_theta_GHz"] * 1.0e9,
        mu0_ms_t=0.245,
        delta_h_oe=20.0,
        volume_m3=0.0,
        b_a_rms_t=part_a["b_a_rms_DFSZ_tesla"],
    )["P_out_W"]
    neg_m0_power = compute_ferromagnon_power_w(
        f_hz=part_a["f_theta_GHz"] * 1.0e9,
        mu0_ms_t=0.0,
        delta_h_oe=20.0,
        volume_m3=1.0e-3,
        b_a_rms_t=part_a["b_a_rms_DFSZ_tesla"],
    )["P_out_W"]

    sc = next(r for r in part_b if r["material"] == "SingleCrystal_YIG")
    poly = next(r for r in part_b if r["material"] == "Polycrystal_YIG")
    mnzn = next(r for r in part_b if r["material"] == "Power_MnZn_Ferrite_NOGO")
    diy_poly = part_c["Polycrystal_YIG_1L"]["tiers"][0]
    cryo4k_poly = part_c["Polycrystal_YIG_1L"]["tiers"][1]
    spd_poly = part_c["Polycrystal_YIG_1L"]["tiers"][-1]

    gates = {
        "negative_controls_exact_zero": (
            neg_g0_field == 0.0 and neg_rho0_field == 0.0 and neg_v0_power == 0.0 and neg_m0_power == 0.0
        ),
        "tuning_B0_under_0p5T_permanent_magnet": 0.40 < part_a["tuning_B0_tesla"] < 0.50,
        "quax_crosscheck_matches_1e22W_scale": 1.0e-22 < part_a["quax_crosscheck_g1p7e11"]["P_out_W_80cm3"] < 1.0e-21,
        "bulk_poly_yig_1L_beats_10cm3_single_crystal": poly["P_out_practical_DFSZ_W"] > 2.0 * sc["P_out_practical_DFSZ_W"],
        "mnzn_power_ferrite_fails_bulk_skin_depth": mnzn["eddy_safe_for_bulk"] is False and mnzn["skin_depth_12p8GHz_mm"] < 10.0,
        "cryo_4K_beats_quax_and_spd_beats_wd": (
            5.0e-11 < diy_poly["g_aee_min_SNR5"] < 5.0e-10
            and cryo4k_poly["g_aee_min_SNR5"] < part_c["quax_published_g_aee_bound"]
            and spd_poly["g_aee_min_SNR5"] < part_c["white_dwarf_g_aee_bound"]
            and part_c["poly_YIG_liters_needed_for_DFSZ_100h_SPD"] > 500.0
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "negative_controls": {
            "g_zero_b_a_T": neg_g0_field,
            "rho_zero_b_a_T": neg_rho0_field,
            "V_zero_P_out_W": neg_v0_power,
            "Ms_zero_P_out_W": neg_m0_power,
        },
        "part_a_axion_wind_and_calibration": part_a,
        "part_b_ferrite_material_comparison": part_b,
        "part_c_receiver_tiers_and_bounds": part_c,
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
    parser = argparse.ArgumentParser(description="Frontier 69: Ferromagnon YIG/ferrite haloscope at 12.82 GHz.")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    payload = build_result()
    val = validate_result(payload)
    if args.write:
        args.output.write_text(_canonical_json(payload), encoding="utf-8")
    if args.validate or not args.write:
        pa = payload["part_a_axion_wind_and_calibration"]
        pc = payload["part_c_receiver_tiers_and_bounds"]
        tiers = pc["Polycrystal_YIG_1L"]["tiers"]
        print(
            json.dumps(
                {
                    "valid": val["valid"],
                    "errors": val["errors"],
                    "f_theta_GHz": round(pa["f_theta_GHz"], 4),
                    "B0_T": round(pa["tuning_B0_tesla"], 4),
                    "quax_P_W": pa["quax_crosscheck_g1p7e11"]["P_out_W_80cm3"],
                    "poly1L_g_min_300K": tiers[0]["g_aee_min_SNR5"],
                    "poly1L_g_min_4K": tiers[1]["g_aee_min_SNR5"],
                    "poly1L_g_min_JPA": tiers[2]["g_aee_min_SNR5"],
                    "poly1L_g_min_SPD20mK": tiers[3]["g_aee_min_SNR5"],
                    "poly_liters_for_DFSZ_100h_SPD": round(pc["poly_YIG_liters_needed_for_DFSZ_100h_SPD"], 2),
                },
                indent=2,
            )
        )
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
