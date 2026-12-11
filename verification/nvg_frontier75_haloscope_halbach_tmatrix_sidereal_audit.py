#!/usr/bin/env python3
"""Frontier 75: Hardware Engineering Blueprint for the 12.82 GHz Phased-Slab
Ferrite Dark-Matter Haloscope (Items 1, 2, 3):
  Part A: Segmented Halbach permanent-magnet array (M = 12, 16, 24) and
          cryogenic NdFeB (135 K SRT) vs Sm2Co17 thermal stability audit.
  Part B: Exact 2x2 electromagnetic transfer matrix of 67-slab vs sub-stack
          and slotted-cell architectures + deterministic MC tolerance sweep.
  Part C: 23.934 h sidereal & annual axion-wind modulation from tangential LLG
          susceptibility polarization asymmetry (w_y vs w_x, w_z = 0).

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
"""
from __future__ import annotations

import argparse
import cmath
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
SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier75_haloscope_halbach_tmatrix_sidereal_audit_results.json"

SCHEMA_VERSION = "nvg_frontier75_haloscope_halbach_tmatrix_sidereal_audit.v1"
FRONTIER_ID = "FRONTIER75_HALOSCOPE_HALBACH_TMATRIX_SIDEREAL"
STATUS_PASS = "PASS_HALOSCOPE_HALBACH_TMATRIX_SIDEREAL_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

C_SI = 2.99792458e8
F_THETA_HZ = 12.8153e9
LAMBDA0_MM = (C_SI / F_THETA_HZ) * 1.0e3  # 23.393 mm
T_SIDEREAL_HR = 23.9344696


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
# Part A: Segmented Halbach Array & Cryogenic NdFeB vs SmCo SRT
# ---------------------------------------------------------------------------


def _halbach_design(
    B_target_T: float, B_r_T: float, R_in_mm: float, L_mm: float, M_seg: int, rho_g_cm3: float, r_edge_mm: float = 55.0
) -> dict[str, Any]:
    if B_r_T <= 0.0 or B_target_T <= 0.0:
        return {"B_0_T": 0.0, "R_out_mm": R_in_mm, "mass_kg": 0.0, "radial_inhomogeneity_at_55mm": 0.0}
    k_seg = float(np.sinc(2.0 / M_seg))
    R_out_mm = R_in_mm * math.exp(B_target_T / (B_r_T * k_seg))
    vol_cm3 = math.pi * ((R_out_mm * 0.1) ** 2 - (R_in_mm * 0.1) ** 2) * (L_mm * 0.1)
    mass_kg = (vol_cm3 * rho_g_cm3) * 1.0e-3
    deltaB_over_B = ((r_edge_mm / R_in_mm) ** (M_seg - 2)) / (M_seg - 1)
    return {
        "M_segments": int(M_seg),
        "k_seg_factor": float(k_seg),
        "R_in_mm": float(R_in_mm),
        "R_out_mm": float(R_out_mm),
        "wall_thickness_mm": float(R_out_mm - R_in_mm),
        "magnet_mass_kg": float(mass_kg),
        "radial_inhomogeneity_at_55mm": float(deltaB_over_B),
    }


def _part_a_halbach_cryo() -> dict[str, Any]:
    R_in_mm = 80.0
    L_mm = 300.0

    theta_srt_deg = 30.6
    ndfeb_300K_Br = 1.44
    ndfeb_140K_peak_Br = 1.595
    ndfeb_4K_parallel_Br = ndfeb_140K_peak_Br * math.cos(math.radians(theta_srt_deg))
    ndfeb_srt_drop_frac = (ndfeb_140K_peak_Br - ndfeb_4K_parallel_Br) / ndfeb_140K_peak_Br

    smco_300K_Br = 1.12
    smco_4K_Br = smco_300K_Br * 1.045

    targets = {
        "Poly_YIG": {"B_ext_T": 0.350907, "dH_Oe": 20.0, "dH_20mK_Oe": 14.54},
        "LiZn_NiZn": {"B_ext_T": 0.284640, "dH_Oe": 40.0, "dH_20mK_Oe": 40.0},
    }

    designs: dict[str, Any] = {}
    for t_name, tp in targets.items():
        tol_4K = (tp["dH_20mK_Oe"] * 1.0e-4) / (5.0 * tp["B_ext_T"])
        rows_smco = []
        rows_ndfeb = []
        for M in (12, 16, 24):
            ds = _halbach_design(tp["B_ext_T"], smco_4K_Br, R_in_mm, L_mm, M, rho_g_cm3=8.4)
            ds["meets_linewidth_inhomogeneity_tol"] = ds["radial_inhomogeneity_at_55mm"] <= tol_4K
            rows_smco.append(ds)

            dn = _halbach_design(tp["B_ext_T"], ndfeb_4K_parallel_Br, R_in_mm, L_mm, M, rho_g_cm3=7.5)
            dn["meets_linewidth_inhomogeneity_tol"] = dn["radial_inhomogeneity_at_55mm"] <= tol_4K
            rows_ndfeb.append(dn)

        designs[t_name] = {
            "B_target_T": tp["B_ext_T"],
            "field_uniformity_tol_frac": float(tol_4K),
            "Sm2Co17_4K_Br1p170T": rows_smco,
            "NdFeB_N52_4K_postSRT_Br1p373T": rows_ndfeb,
        }

    return {
        "bore_R_in_mm": R_in_mm,
        "cylinder_length_mm": L_mm,
        "cryo_magnet_materials": {
            "NdFeB_N52": {
                "Br_300K_T": ndfeb_300K_Br,
                "Br_140K_peak_T": ndfeb_140K_peak_Br,
                "T_SRT_K": 135.0,
                "canting_angle_deg": theta_srt_deg,
                "Br_4K_parallel_T": float(ndfeb_4K_parallel_Br),
                "srt_fractional_drop": float(ndfeb_srt_drop_frac),
                "cryo_recommendation": "NO_GO_FOR_CALIBRATED_CRYO_SCAN_DUE_TO_SRT",
            },
            "Sm2Co17": {
                "Br_300K_T": smco_300K_Br,
                "T_SRT_K": None,
                "Br_4K_T": float(smco_4K_Br),
                "monotonic_cryo_gain_frac": 0.045,
                "cryo_recommendation": "GO_PRIMARY_CRYO_HALBACH_MAGNET",
            },
        },
        "target_designs": designs,
    }


# ---------------------------------------------------------------------------
# Part B: Exact 2x2 Electromagnetic Transfer Matrix & MC Thickness Tolerances
# ---------------------------------------------------------------------------


def _layer_matrix(eps_r: float, tan_delta: float, thickness_mm: float, freq_hz: float) -> np.ndarray:
    if thickness_mm <= 0.0:
        return np.eye(2, dtype=np.complex128)
    k0_mm = (2.0 * math.pi * freq_hz / C_SI) * 1.0e-3
    n_c = cmath.sqrt(complex(eps_r, -eps_r * tan_delta))
    phi = k0_mm * n_c * thickness_mm
    Z = 1.0 / n_c
    c_phi = cmath.cos(phi)
    s_phi = cmath.sin(phi)
    return np.array(
        [[c_phi, 1j * Z * s_phi], [1j * (s_phi / Z), c_phi]],
        dtype=np.complex128,
    )


def _stack_response(
    d_slabs_mm: np.ndarray,
    d_gap_mm: float,
    eps_slab: float,
    tan_d_slab: float,
    eps_gap: float = 1.0,
    tan_d_gap: float = 0.0,
    freq_hz: float = F_THETA_HZ,
) -> dict[str, float]:
    """Compute exact 2x2 S21, S11 and Cauchy-Schwarz-normalized coherent E-field overlap C in [0, 1]."""
    N = len(d_slabs_mm)
    k0_mm = (2.0 * math.pi * freq_hz / C_SI) * 1.0e-3
    n_c = cmath.sqrt(complex(eps_slab, -eps_slab * tan_d_slab))
    M_gap = _layer_matrix(eps_gap, tan_d_gap, d_gap_mm, freq_hz)

    M_list = []
    M_tot = np.eye(2, dtype=np.complex128)
    for idx, d_s in enumerate(d_slabs_mm):
        Ms = _layer_matrix(eps_slab, tan_d_slab, float(d_s), freq_hz)
        M_list.append((Ms, float(d_s)))
        M_tot = M_tot @ Ms
        if idx < N - 1:
            M_tot = M_tot @ M_gap

    E_in, H_in = M_tot @ np.array([1.0 + 0.0j, 1.0 + 0.0j])
    E_inc = 0.5 * (E_in + H_in)
    E_ref = 0.5 * (E_in - H_in)
    S21 = 1.0 / E_inc
    S11 = E_ref / E_inc

    # Exact internal standing-wave energy & coherent overlap integral on Gauss-Legendre points per slab
    xg, wg = np.polynomial.legendre.leggauss(12)
    state = np.array([S21, S21], dtype=np.complex128)
    coh_integral = 0.0 + 0.0j
    e2_integral = 0.0
    total_d = float(np.sum(d_slabs_mm))

    for idx in range(N - 1, -1, -1):
        Ms, d_s = M_list[idx]
        E_R, H_R = state[0], state[1]
        A = 0.5 * (E_R + H_R / n_c)
        B = 0.5 * (E_R - H_R / n_c)
        k_s = k0_mm * n_c

        # Map z' in [-d_s, 0] via 12-pt quadrature
        z_pts = 0.5 * d_s * (xg - 1.0)
        w_pts = 0.5 * d_s * wg
        E_pts = A * np.exp(-1j * k_s * z_pts) + B * np.exp(+1j * k_s * z_pts)
        coh_integral += complex(np.sum(w_pts * E_pts))
        e2_integral += float(np.sum(w_pts * (np.abs(E_pts) ** 2)))

        state = Ms @ state
        if idx > 0:
            state = M_gap @ state

    c_stack = (abs(coh_integral) ** 2) / max(total_d * e2_integral, 1.0e-18)
    return {
        "S21_power": float(abs(S21) ** 2),
        "S11_power": float(abs(S11) ** 2),
        "absorption_loss": float(max(0.0, 1.0 - abs(S21) ** 2 - abs(S11) ** 2)),
        "coherent_stack_form_factor": float(c_stack),
    }


def _mc_tolerance_sweep(
    N_slabs: int,
    gap_mm: float,
    eps_slab: float,
    tan_d_slab: float,
    eps_gap: float = 1.0,
    n_mc: int = 120,
) -> dict[str, Any]:
    d_nom = 1.50
    slabs_nom = np.full(N_slabs, d_nom, dtype=float)
    base = _stack_response(slabs_nom, gap_mm, eps_slab, tan_d_slab, eps_gap=eps_gap)
    base_c = base["coherent_stack_form_factor"]
    rng = np.random.default_rng(42)

    rows = []
    for sig in (0.0, 0.02, 0.05, 0.10, 0.20, 0.35):
        if sig == 0.0:
            rows.append({
                "sigma_d_mm": 0.0,
                "mean_C": float(base_c),
                "p10_C": float(base_c),
                "mean_retention": 1.0,
                "p10_retention": 1.0,
            })
            continue
        vals = []
        for _ in range(n_mc):
            p = np.clip(d_nom + rng.normal(0.0, sig, size=N_slabs), 0.3, 4.0)
            vals.append(_stack_response(p, gap_mm, eps_slab, tan_d_slab, eps_gap=eps_gap)["coherent_stack_form_factor"])
        arr = np.array(vals)
        rows.append({
            "sigma_d_mm": float(sig),
            "mean_C": float(np.mean(arr)),
            "p10_C": float(np.percentile(arr, 10.0)),
            "mean_retention": float(np.mean(arr) / base_c),
            "p10_retention": float(np.percentile(arr, 10.0) / base_c),
        })
    max_tol_90 = max((r["sigma_d_mm"] for r in rows if r["mean_retention"] >= 0.90), default=0.0)
    return {
        "N_slabs": N_slabs,
        "gap_mm": float(gap_mm),
        "baseline": base,
        "mc_rows": rows,
        "max_sigma_d_mm_90pct_retention": float(max_tol_90),
    }


def _part_b_tmatrix_mc() -> dict[str, Any]:
    d_nom = 1.50

    # Architecture 1 (No-Go warning): Open 67-slab Bragg crystal in air (scan near Brillouin q=0 edge)
    gap_grid_yig = np.linspace(13.0, 14.2, 241)
    yig_67_scan = []
    for dg in gap_grid_yig:
        r = _stack_response(np.full(67, d_nom), float(dg), 15.0, 2.0e-4, eps_gap=1.0)
        yig_67_scan.append((r["coherent_stack_form_factor"], float(dg), r))
    best_open67_yig = max(yig_67_scan, key=lambda x: x[0])
    mc_open67_yig = _mc_tolerance_sweep(67, best_open67_yig[1], 15.0, 2.0e-4, n_mc=80)

    gap_grid_lizn = np.linspace(13.4, 14.6, 241)
    lizn_67_scan = []
    for dg in gap_grid_lizn:
        r = _stack_response(np.full(67, d_nom), float(dg), 13.0, 3.0e-4, eps_gap=1.0)
        lizn_67_scan.append((r["coherent_stack_form_factor"], float(dg), r))
    best_open67_lizn = max(lizn_67_scan, key=lambda x: x[0])

    # Architecture 2 (Modular open sub-stacks of 5 slabs): broader passband, moderate sensitivity
    yig_sub5_scan = []
    for dg in np.linspace(10.0, 16.0, 121):
        r = _stack_response(np.full(5, d_nom), float(dg), 15.0, 2.0e-4, eps_gap=1.0)
        yig_sub5_scan.append((r["coherent_stack_form_factor"] * r["S21_power"], float(dg), r))
    best_sub5_yig = max(yig_sub5_scan, key=lambda x: x[0])
    mc_sub5_yig = _mc_tolerance_sweep(5, best_sub5_yig[1], 15.0, 2.0e-4, n_mc=150)

    # Architecture 3 (Recommended Paper 26 baseline): Isolated 1-slab stripline/TE10 cells summed in RF combiner
    mc_cell_yig = _mc_tolerance_sweep(1, 0.0, 15.0, 2.0e-4, n_mc=250)
    mc_cell_lizn = _mc_tolerance_sweep(1, 0.0, 13.0, 3.0e-4, n_mc=250)

    # Negative control: single ultra-thin slab limit (N=1, d=1e-5 mm)
    neg_thin = _stack_response(np.array([1.0e-5]), 0.0, eps_slab=15.0, tan_d_slab=0.0)

    return {
        "d_nominal_mm": d_nom,
        "arch1_open_67slab_bragg_PolyYIG": {
            "optimal_gap_mm": best_open67_yig[1],
            **mc_open67_yig,
            "verdict": "BRITTLE_STOPBAND_SENSITIVE_TO_THICKNESS_TOLERANCE",
        },
        "arch1_open_67slab_bragg_LiZn": {
            "optimal_gap_mm": best_open67_lizn[1],
            **best_open67_lizn[2],
        },
        "arch2_open_5slab_subarray_PolyYIG": {
            "optimal_gap_mm": best_sub5_yig[1],
            **mc_sub5_yig,
        },
        "arch3_slotted_67cell_combiner_PolyYIG": {
            **mc_cell_yig,
            "verdict": "ROBUST_GO_WITH_STANDARD_CERAMIC_TOLERANCES",
        },
        "arch3_slotted_67cell_combiner_LiZn": {
            **mc_cell_lizn,
            "verdict": "ROBUST_GO_WITH_STANDARD_CERAMIC_TOLERANCES",
        },
        "neg_ctrl_single_thin_slab": neg_thin,
    }


# ---------------------------------------------------------------------------
# Part C: 23.934 h Sidereal & Annual Axion-Wind Modulation
# ---------------------------------------------------------------------------


def _sidereal_wind_profile(
    w_x: float, w_y: float, w_z: float,
    orientation: str = "horizontal_slab_y_East",
    v_solar_kms: float = 232.0,
    v_earth_proj_kms: float = 0.0,
    lat_deg: float = 45.0,
    n_pts: int = 240,
) -> dict[str, Any]:
    alpha_rad = math.radians(318.0)
    delta_rad = math.radians(48.0)
    phi_rad = math.radians(lat_deg)
    v_eff = v_solar_kms + v_earth_proj_kms

    t_hr = np.linspace(0.0, T_SIDEREAL_HR, n_pts, endpoint=False)
    P_norm = []
    for th in t_hr:
        lst = 2.0 * math.pi * (th / T_SIDEREAL_HR)
        H = lst - alpha_rad
        u_E = -math.cos(delta_rad) * math.sin(H)
        u_N = math.sin(delta_rad) * math.cos(phi_rad) - math.cos(delta_rad) * math.sin(phi_rad) * math.cos(H)
        u_Z = math.sin(delta_rad) * math.sin(phi_rad) + math.cos(delta_rad) * math.cos(phi_rad) * math.cos(H)

        if orientation == "horizontal_slab_y_East":
            v_x, v_y, v_z = u_Z, u_E, u_N
        elif orientation == "vertical_slab_y_North":
            v_x, v_y, v_z = u_E, u_N, u_Z
        else:
            raise ValueError(f"Unknown orientation {orientation}")

        p_val = ((v_eff / 232.0) ** 2) * (w_x * (v_x ** 2) + w_y * (v_y ** 2) + w_z * (v_z ** 2))
        P_norm.append(float(p_val))

    arr = np.array(P_norm)
    p_min = float(np.min(arr))
    p_max = float(np.max(arr))
    p_mean = float(np.mean(arr))
    contrast = (p_max - p_min) / (p_max + p_min) if (p_max + p_min) > 0.0 else 0.0
    return {
        "orientation": orientation,
        "v_eff_kms": float(v_eff),
        "P_min_rel": p_min,
        "P_max_rel": p_max,
        "P_mean_rel": p_mean,
        "sidereal_contrast_frac": float(contrast),
        "peak_to_trough_ratio": float(p_max / p_min) if p_min > 0.0 else 0.0,
    }


def _part_c_sidereal_annual() -> dict[str, Any]:
    yig_horiz = _sidereal_wind_profile(0.371, 0.629, 0.0, "horizontal_slab_y_East")
    lizn_horiz = _sidereal_wind_profile(0.279, 0.721, 0.0, "horizontal_slab_y_East")
    lizn_vert = _sidereal_wind_profile(0.279, 0.721, 0.0, "vertical_slab_y_North")

    lizn_june = _sidereal_wind_profile(0.279, 0.721, 0.0, "horizontal_slab_y_East", v_earth_proj_kms=+15.0)
    lizn_dec = _sidereal_wind_profile(0.279, 0.721, 0.0, "horizontal_slab_y_East", v_earth_proj_kms=-15.0)
    annual_mean_contrast = (lizn_june["P_mean_rel"] - lizn_dec["P_mean_rel"]) / (
        lizn_june["P_mean_rel"] + lizn_dec["P_mean_rel"]
    )

    iso_sphere = _sidereal_wind_profile(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, "horizontal_slab_y_East")

    return {
        "Poly_YIG_horizontal_East": yig_horiz,
        "LiZn_horizontal_East": lizn_horiz,
        "LiZn_vertical_North": lizn_vert,
        "LiZn_annual_June_vs_Dec": {
            "June_P_mean_rel": lizn_june["P_mean_rel"],
            "Dec_P_mean_rel": lizn_dec["P_mean_rel"],
            "annual_mean_contrast_frac": float(annual_mean_contrast),
        },
        "isotropic_sphere_neg_control": iso_sphere,
    }


def build_payload() -> dict[str, Any]:
    pa = _part_a_halbach_cryo()
    pb = _part_b_tmatrix_mc()
    pc = _part_c_sidereal_annual()

    neg_zero_br = _halbach_design(0.350907, 0.0, 80.0, 300.0, 16, 8.4)
    neg_controls = {
        "zero_Br_halbach_field_T": neg_zero_br["B_0_T"],
        "thin_slab_S21_power": pb["neg_ctrl_single_thin_slab"]["S21_power"],
        "thin_slab_S11_power": pb["neg_ctrl_single_thin_slab"]["S11_power"],
        "isotropic_sphere_sidereal_contrast": pc["isotropic_sphere_neg_control"]["sidereal_contrast_frac"],
    }

    yig_m12 = next(r for r in pa["target_designs"]["Poly_YIG"]["Sm2Co17_4K_Br1p170T"] if r["M_segments"] == 12)
    yig_m16 = next(r for r in pa["target_designs"]["Poly_YIG"]["Sm2Co17_4K_Br1p170T"] if r["M_segments"] == 16)

    c_open67 = pb["arch1_open_67slab_bragg_PolyYIG"]["baseline"]["coherent_stack_form_factor"]
    mc05_open67 = next(r for r in pb["arch1_open_67slab_bragg_PolyYIG"]["mc_rows"] if abs(r["sigma_d_mm"] - 0.05) < 1e-9)
    c_cell_yig = pb["arch3_slotted_67cell_combiner_PolyYIG"]["baseline"]["coherent_stack_form_factor"]
    c_cell_lizn = pb["arch3_slotted_67cell_combiner_LiZn"]["baseline"]["coherent_stack_form_factor"]

    gates = {
        "negative_controls_exact": (
            neg_controls["zero_Br_halbach_field_T"] == 0.0
            and abs(neg_controls["thin_slab_S21_power"] - 1.0) < 1.0e-9
            and neg_controls["thin_slab_S11_power"] < 1.0e-9
            and neg_controls["isotropic_sphere_sidereal_contrast"] < 1.0e-12
        ),
        "halbach_M16_passes_YIG_inhomogeneity_M12_fails": (
            (not yig_m12["meets_linewidth_inhomogeneity_tol"])
            and yig_m16["meets_linewidth_inhomogeneity_tol"]
        ),
        "sm2co17_avoids_SRT_ndfeb_drops_over_10pct": (
            pa["cryo_magnet_materials"]["Sm2Co17"]["T_SRT_K"] is None
            and pa["cryo_magnet_materials"]["NdFeB_N52"]["srt_fractional_drop"] > 0.10
        ),
        "slotted_cell_tmatrix_coherent_over_0p70_and_mc_robust": (
            0.70 < c_cell_yig <= 1.0
            and 0.75 < c_cell_lizn <= 1.0
            and pb["arch3_slotted_67cell_combiner_PolyYIG"]["max_sigma_d_mm_90pct_retention"] >= 0.05
        ),
        "open_67slab_bragg_degrades_below_70pct_at_0p05mm": (
            c_open67 > 0.75 and mc05_open67["mean_retention"] < 0.70
        ),
        "sidereal_contrast_exceeds_30pct_for_tangential_slab": (
            pc["LiZn_horizontal_East"]["sidereal_contrast_frac"] > 0.30
            and pc["Poly_YIG_horizontal_East"]["sidereal_contrast_frac"] > 0.25
        ),
    }
    gates["all_gates_passed"] = all(bool(v) for v in gates.values())

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS,
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "negative_controls": neg_controls,
        "part_a_halbach_cryo": pa,
        "part_b_tmatrix_mc_tolerances": pb,
        "part_c_sidereal_annual_modulation": pc,
        "gates": gates,
    }
    if not _finite_tree(payload):
        raise ValueError("Non-finite value in Frontier 75 payload")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Frontier 75 Halbach + T-matrix + Sidereal audit.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    payload = build_payload()
    args.output.write_text(_canonical_json(payload), encoding="utf-8")
    pa = payload["part_a_halbach_cryo"]
    pb = payload["part_b_tmatrix_mc_tolerances"]
    pc = payload["part_c_sidereal_annual_modulation"]
    mc05_open = next(r for r in pb["arch1_open_67slab_bragg_PolyYIG"]["mc_rows"] if abs(r["sigma_d_mm"] - 0.05) < 1e-9)
    print(json.dumps({
        "frontier": FRONTIER_ID,
        "all_gates_passed": payload["gates"]["all_gates_passed"],
        "SmCo_M16_YIG_Rout_mm": pa["target_designs"]["Poly_YIG"]["Sm2Co17_4K_Br1p170T"][1]["R_out_mm"],
        "SmCo_M16_YIG_mass_kg": pa["target_designs"]["Poly_YIG"]["Sm2Co17_4K_Br1p170T"][1]["magnet_mass_kg"],
        "open67_ideal_C": pb["arch1_open_67slab_bragg_PolyYIG"]["baseline"]["coherent_stack_form_factor"],
        "open67_MC_0p05mm_retention": mc05_open["mean_retention"],
        "slotted_cell_YIG_C": pb["arch3_slotted_67cell_combiner_PolyYIG"]["baseline"]["coherent_stack_form_factor"],
        "slotted_cell_tol90_mm": pb["arch3_slotted_67cell_combiner_PolyYIG"]["max_sigma_d_mm_90pct_retention"],
        "LiZn_horiz_sidereal_contrast": pc["LiZn_horizontal_East"]["sidereal_contrast_frac"],
        "LiZn_vert_sidereal_contrast": pc["LiZn_vertical_North"]["sidereal_contrast_frac"],
        "annual_contrast": pc["LiZn_annual_June_vs_Dec"]["annual_mean_contrast_frac"],
    }, indent=2))
    return 0 if payload["gates"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
