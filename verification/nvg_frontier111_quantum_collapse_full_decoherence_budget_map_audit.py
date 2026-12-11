#!/usr/bin/env python3
"""Frontier 111: Quantum Collapse (DP / CSL / NVG) 5-Source Laboratory Decoherence Budget Map.

Consolidates and expands Frontiers 74 & 79 across 4 real experimental architectures:
  1. Vienna_Optical_SiO2_200nm_Trap (optical tweezer + active feedback)
  2. Ground_Laserless_Diamond_1um_FreeFall_NbShield (4 K / 20 mK, 1e-14 mbar)
  3. Ground_Meissner_Nb_1um_FreeFall_NbShield (high-density Nb sphere, 4 K / 20 mK, 1e-14 mbar)
  4. Space_MAQRO_Diamond_500nm_1e16mbar (zero-seismic space XHV 1e-16 mbar, 20 mK)

Evaluates all 5 simultaneous environmental decoherence rates:
  (i) Residual gas collisions, (ii) Blackbody scattering + internal emission,
  (iii) Optical tweezer photon recoil, (iv) Magnetic Johnson wall noise,
  (v) Seismic/vibration trap-gradient noise,
alongside Gamma_DP, Gamma_CSL(GRW), Gamma_CSL(Adler), SNR_DP, dominant bottleneck,
and exact maximum vacuum pressure P_max (mbar) allowing SNR_DP >= 3.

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

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nvg_frontier74_levitated_nanosphere_collapse_dp_csl_nvg_audit as f74  # noqa: E402
import nvg_frontier79_laserless_meissner_dp_and_unitary_li6_audit as f79  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier111_quantum_collapse_full_decoherence_budget_map_audit_results.json"

SCHEMA_VERSION = "nvg_frontier111_quantum_collapse_full_decoherence_budget_map_audit.v1"
FRONTIER_ID = "FRONTIER111_QUANTUM_COLLAPSE_DECOHERENCE_MAP"
STATUS_PASS = "PASS_QUANTUM_COLLAPSE_DECOHERENCE_MAP_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0
HBAR = f74.HBAR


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


def _seismic_vibration_decoherence_Hz(mass_kg: float, omega_trap_rad_s: float, S_x_m2_Hz: float, dx_m: float) -> float:
    """Gradient-force displacement noise localization rate inside a harmonic trap [Hz] (one-sided PSD S_x)."""
    if mass_kg <= 0.0 or omega_trap_rad_s <= 0.0 or S_x_m2_Hz <= 0.0 or dx_m <= 0.0:
        return 0.0
    grad_k = mass_kg * (omega_trap_rad_s ** 2)
    return float(0.25 * ((grad_k / HBAR) ** 2) * S_x_m2_Hz * (dx_m ** 2))


def main() -> int:
    # 1. Negative controls: G=0 DP -> 0, all 5 environmental noises off -> 0
    neg_dp_zero_g = f74._dp_self_energy_J(1.0e-14, 1.0e-6, 1.0e-6, G_val=0.0) / HBAR
    neg_env_zero = (
        f74._gas_decoherence_rate_Hz(0.0, 4.0, 1.0e-6, 1.0e-6)
        + sum(f74._blackbody_decoherence_rate_Hz(0.0, 0.0, 1.0e-6, 1.0e-6))
        + f79._optical_tweezer_recoil_Hz(0.0, 1.0e-6, 1.0e-6)
        + f79._magnetic_johnson_noise_Hz(0.0, 0.0, 5.0e-3, 1.0e-6, 0.0, -1.0, 1.0e-6)
        + _seismic_vibration_decoherence_Hz(1.0e-14, 0.0, 1.0e-30, 1.0e-6)
    )

    platforms = [
        {
            "name": "Vienna_Optical_SiO2_200nm_Trap",
            "mode": "Optical tweezer trap",
            "R_m": 200.0e-9,
            "rho_kg_m3": 2200.0,
            "dx_m": 100.0e-9,
            "P_mbar": 1.0e-10,
            "T_gas_K": 4.0,
            "T_env_K": 4.0,
            "T_int_K": 100.0,
            "eps_re": 2.1,
            "eps_im": 1.0e-3,
            "I0_W_m2": 1.0e9,
            "sigma_cond_S_m": 6.0e7,
            "d_wall_m": 5.0e-3,
            "t_wall_m": 1.0e-3,
            "B_resid_T": 0.0,
            "chi_mag": -1.0e-5,
            "shield_attenuation": 1.0,
            "omega_trap_rad_s": 2.0 * math.pi * 1.0e5,
            "S_x_m2_Hz": 1.0e-36,
        },
        {
            "name": "Ground_Laserless_Diamond_1um_FreeFall_NbShield",
            "mode": "Cryo free-fall (Nb shield)",
            "R_m": 1.0e-6,
            "rho_kg_m3": 3515.0,
            "dx_m": 1.0e-6,
            "P_mbar": 1.0e-14,
            "T_gas_K": 4.0,
            "T_env_K": 4.0,
            "T_int_K": 0.02,
            "eps_re": 5.8,
            "eps_im": 1.0e-4,
            "I0_W_m2": 0.0,
            "sigma_cond_S_m": 6.0e7,
            "d_wall_m": 5.0e-3,
            "t_wall_m": 1.0e-3,
            "B_resid_T": 1.0e-4,
            "chi_mag": -2.1e-5,
            "shield_attenuation": 1.0e-8,
            "omega_trap_rad_s": 0.0,
            "S_x_m2_Hz": 0.0,
        },
        {
            "name": "Ground_Meissner_Nb_1um_FreeFall_NbShield",
            "mode": "Meissner free-fall (Nb shield)",
            "R_m": 1.0e-6,
            "rho_kg_m3": 8570.0,
            "dx_m": 1.0e-6,
            "P_mbar": 1.0e-14,
            "T_gas_K": 4.0,
            "T_env_K": 4.0,
            "T_int_K": 0.02,
            "eps_re": 2.1,
            "eps_im": 1.0e-5,
            "I0_W_m2": 0.0,
            "sigma_cond_S_m": 6.0e7,
            "d_wall_m": 5.0e-3,
            "t_wall_m": 1.0e-3,
            "B_resid_T": 1.0e-4,
            "chi_mag": -1.0,
            "shield_attenuation": 1.0e-8,
            "omega_trap_rad_s": 0.0,
            "S_x_m2_Hz": 0.0,
        },
        {
            "name": "Space_MAQRO_Diamond_500nm_1e16mbar",
            "mode": "Space XHV free-fall (20 mK shield, 4 K He gas)",
            "R_m": 500.0e-9,
            "rho_kg_m3": 3515.0,
            "dx_m": 150.0e-9,
            "P_mbar": 1.0e-16,
            "T_gas_K": 4.0,
            "T_env_K": 0.02,
            "T_int_K": 0.02,
            "eps_re": 5.8,
            "eps_im": 1.0e-4,
            "I0_W_m2": 0.0,
            "sigma_cond_S_m": 0.0,
            "d_wall_m": 0.10,
            "t_wall_m": 1.0e-3,
            "B_resid_T": 0.0,
            "chi_mag": -2.1e-5,
            "shield_attenuation": 1.0,
            "omega_trap_rad_s": 0.0,
            "S_x_m2_Hz": 0.0,
        },
        {
            "name": "Space_MAQRO_Diamond_1um_1e16mbar",
            "mode": "Space XHV free-fall (20 mK shield, 4 K He gas)",
            "R_m": 1.0e-6,
            "rho_kg_m3": 3515.0,
            "dx_m": 1.0e-6,
            "P_mbar": 1.0e-16,
            "T_gas_K": 4.0,
            "T_env_K": 0.02,
            "T_int_K": 0.02,
            "eps_re": 5.8,
            "eps_im": 1.0e-4,
            "I0_W_m2": 0.0,
            "sigma_cond_S_m": 0.0,
            "d_wall_m": 0.10,
            "t_wall_m": 1.0e-3,
            "B_resid_T": 0.0,
            "chi_mag": -2.1e-5,
            "shield_attenuation": 1.0,
            "omega_trap_rad_s": 0.0,
            "S_x_m2_Hz": 0.0,
        },
    ]

    rows = []
    for cfg in platforms:
        r = cfg["R_m"]
        dx = cfg["dx_m"]
        mass = (4.0 / 3.0) * math.pi * (r ** 3) * cfg["rho_kg_m3"]
        gamma_dp = f74._dp_self_energy_J(mass, r, dx) / HBAR
        gamma_csl_grw = f74._csl_rate_Hz(mass, r, dx, lam_s=1.0e-16)
        gamma_csl_adler = f74._csl_rate_Hz(mass, r, dx, lam_s=1.0e-8)

        g_gas = f74._gas_decoherence_rate_Hz(cfg["P_mbar"], cfg["T_gas_K"], r, dx, m_gas_amu=4.0)
        bb_sc, bb_em = f74._blackbody_decoherence_rate_Hz(cfg["T_env_K"], cfg["T_int_K"], r, dx, eps_re=cfg["eps_re"], eps_im=cfg["eps_im"])
        g_bb = bb_sc + bb_em
        g_opt = f79._optical_tweezer_recoil_Hz(cfg["I0_W_m2"], r, dx, eps_re=cfg["eps_re"])
        g_mag = f79._magnetic_johnson_noise_Hz(
            cfg["sigma_cond_S_m"],
            cfg["T_env_K"],
            cfg["d_wall_m"],
            r,
            cfg["B_resid_T"],
            cfg["chi_mag"],
            dx,
            t_wall_m=cfg["t_wall_m"],
            shield_attenuation=cfg["shield_attenuation"],
        )
        g_seis = _seismic_vibration_decoherence_Hz(mass, cfg["omega_trap_rad_s"], cfg["S_x_m2_Hz"], dx)

        channels = {
            "gas_Hz": float(g_gas),
            "blackbody_Hz": float(g_bb),
            "optical_recoil_Hz": float(g_opt),
            "magnetic_johnson_Hz": float(g_mag),
            "seismic_trap_Hz": float(g_seis),
        }
        dom_chan = max(channels, key=lambda k: channels[k])
        g_env = sum(channels.values())
        g_non_gas = g_env - g_gas
        snr_dp = gamma_dp / g_env if g_env > 0.0 else 1.0e30
        target_gas_for_snr3 = (gamma_dp / 3.0) - g_non_gas
        if target_gas_for_snr3 <= 0.0 or g_gas <= 0.0:
            p_max_mbar = 0.0
        else:
            p_max_mbar = cfg["P_mbar"] * (target_gas_for_snr3 / g_gas)

        rows.append({
            "name": cfg["name"],
            "mode": cfg["mode"],
            "mass_kg": float(mass),
            "P_mbar": cfg["P_mbar"],
            "Gamma_DP_Hz": float(gamma_dp),
            "Gamma_CSL_GRW_Hz": float(gamma_csl_grw),
            "Gamma_CSL_Adler_Hz": float(gamma_csl_adler),
            "channels_5source": channels,
            "Gamma_env_total_Hz": float(g_env),
            "dominant_bottleneck_channel": dom_chan,
            "SNR_DP": float(snr_dp),
            "P_max_mbar_for_SNR3": float(p_max_mbar),
        })

    by_name = {r["name"]: r for r in rows}
    vienna = by_name["Vienna_Optical_SiO2_200nm_Trap"]
    dia_ff = by_name["Ground_Laserless_Diamond_1um_FreeFall_NbShield"]
    nb_ff = by_name["Ground_Meissner_Nb_1um_FreeFall_NbShield"]
    maqro_500 = by_name["Space_MAQRO_Diamond_500nm_1e16mbar"]
    maqro_1um = by_name["Space_MAQRO_Diamond_1um_1e16mbar"]

    gates = {
        "G1_negative_controls_zero_G_and_zero_env_exact": bool(
            neg_dp_zero_g == 0.0 and neg_env_zero == 0.0
        ),
        "G2_vienna_optical_trap_nogo_dominated_by_photon_recoil": bool(
            vienna["dominant_bottleneck_channel"] == "optical_recoil_Hz"
            and vienna["SNR_DP"] < 1.0e-6
            and vienna["P_max_mbar_for_SNR3"] == 0.0
        ),
        "G3_ground_laserless_diamond_and_nb_achieve_clear_SNR_gt3": bool(
            dia_ff["SNR_DP"] > 3.0
            and nb_ff["SNR_DP"] > dia_ff["SNR_DP"]
            and dia_ff["P_max_mbar_for_SNR3"] > 1.0e-14
        ),
        "G4_space_maqro_500nm_clears_3_and_1um_achieves_highest_SNR": bool(
            maqro_500["SNR_DP"] > 3.0
            and maqro_1um["SNR_DP"] > 100.0
            and maqro_1um["SNR_DP"] > nb_ff["SNR_DP"]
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
        "negative_controls": {
            "Gamma_DP_zero_G_Hz": float(neg_dp_zero_g),
            "Gamma_env_all_sources_off_Hz": float(neg_env_zero),
        },
        "platforms": rows,
        "gates": gates,
        "honest_verdict": [
            f"Full 5-source laboratory decoherence map proves optical tweezers are completely blind to DP collapse (Vienna 200 nm SiO2: recoil = {vienna['channels_5source']['optical_recoil_Hz']:.2e} Hz vs Gamma_DP = {vienna['Gamma_DP_Hz']:.2e} Hz, SNR = {vienna['SNR_DP']:.2e}).",
            f"Eliminating lasers + adding Nb Meissner shields unlocks SNR_DP = {dia_ff['SNR_DP']:.1f} (1 um diamond, P_max = {dia_ff['P_max_mbar_for_SNR3']:.2e} mbar) and SNR_DP = {nb_ff['SNR_DP']:.1f} (1 um Nb sphere, P_max = {nb_ff['P_max_mbar_for_SNR3']:.2e} mbar) at 1e-14 mbar. Space MAQRO (1e-16 mbar, 20 mK) yields SNR_DP = {maqro_500['SNR_DP']:.1f} at 500 nm (below 1 um Nb due to R^3*rho^2 mass scaling) and SNR_DP = {maqro_1um['SNR_DP']:.0f} at matched 1 um size.",
        ],
    }

    assert _finite_tree(payload), "Non-finite value in Frontier 111!"
    assert gates["all_gates_passed"], f"Frontier 111 gate failure: {gates}"
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "gates": gates,
        "summary": [
            {
                "name": r["name"],
                "Gamma_DP": r["Gamma_DP_Hz"],
                "Gamma_env": r["Gamma_env_total_Hz"],
                "SNR_DP": round(r["SNR_DP"], 3) if r["SNR_DP"] > 1e-3 else r["SNR_DP"],
                "bottleneck": r["dominant_bottleneck_channel"],
                "P_max_mbar": r["P_max_mbar_for_SNR3"],
            }
            for r in rows
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
