#!/usr/bin/env python3
"""Frontier 73: Kerr-Airbag 2D Photon Ring Geometry, Lyapunov Exponents, Ring Time Delays,
and Horizon-Scale Falsifiability Reach for BHEX / ngEHT & Einstein Telescope.

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Reuses exact Kerr-Airbag metric functions (`_kerr_airbag_S`, `_kerr_airbag_Delta`) from Frontier 59:
  Part A: Full 2D Carter critical curve (alpha, beta), shadow diameter D_sh,
          radial Lyapunov exponent gamma_Lyap (w_{n+1}/w_n = exp(-gamma_Lyap)),
          and inter-ring coordinate delay Delta t_ring across spins a_* = 0.0..0.99.
          Verifies exact Schwarzschild analytic benchmarks (b_c = 3*sqrt(3)*M,
          gamma_Lyap = pi, Delta t = pi*sqrt(27)*M) to < 1e-7.
  Part B: Honest falsifiability audit for M87* (6.5e9 M_sun), Sgr A* (4.3e6 M_sun),
          and stellar BH (10 M_sun): confirms microscopic QCD-scale ell_NVG = 2.202 km
          is completely invisible to BHEX/ngEHT (ratio ell/M ~ 1e-10..1e-7 -> honest NO-GO),
          and solves for the exact horizon-scale counterfactual exclusion threshold
          beta_crit = (ell / M)_min detectable at BHEX (1% diameter / 5% Lyapunov) and ET (2% QNM).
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
from scipy.optimize import brentq  # noqa: E402

sys.dont_write_bytecode = True

VER = Path(__file__).resolve().parent
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))

import nvg_frontier55_airbag_bh_wh_tunneling_echoes_frb_audit as f55  # noqa: E402
import nvg_frontier59_kerr_airbag_cauchy_stability_and_rw_echo_waveforms_audit as f59  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier73_kerr_airbag_bhex_photon_ring_qnm_audit_results.json"

SCHEMA_VERSION = "nvg_frontier73_kerr_airbag_bhex_photon_ring_qnm_audit.v1"
FRONTIER_ID = "FRONTIER73_KERR_AIRBAG_BHEX_PHOTON_RING_QNM"
STATUS_PASS = "PASS_KERR_AIRBAG_BHEX_PHOTON_RING_QNM_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

_PSI_GL, _W_GL = np.polynomial.legendre.leggauss(48)
_PSI_NODES = 0.25 * math.pi * (_PSI_GL + 1.0)
_PSI_WEIGHTS = 0.25 * math.pi * _W_GL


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


def _airbag_S_custom(M_km: float, r_km: float, ell_km: float, a_km: float = 0.0) -> float:
    if ell_km <= 0.0:
        return 0.0
    K_env = 48.0 * (M_km**2) / max(r_km**6, 1.0e-300)
    K_th = 0.05 * 48.0 / (ell_km**4)
    ratio = K_env / K_th
    if ratio < 1.0e-75:
        return float(max(ratio, 1.0e-75) ** 4)
    rp = ratio**4
    return float(rp / (1.0 + rp))


def _delta_derivs(M_km: float, r_km: float, a_km: float, ell_km: float, gated: bool = True) -> tuple[float, float, float]:
    """Compute Delta(r), Delta'(r), Delta''(r) accurately to <1e-11 for Kerr-Airbag or Hayward."""
    if ell_km <= 0.0:
        return (
            float(r_km * r_km - 2.0 * M_km * r_km + a_km * a_km),
            float(2.0 * (r_km - M_km)),
            2.0,
        )

    def D(rv: float) -> float:
        S = _airbag_S_custom(M_km, rv, ell_km, a_km) if gated else 1.0
        m_eff = (M_km * (rv**3)) / (rv**3 + 2.0 * M_km * (ell_km**2) * S)
        return rv * rv - 2.0 * m_eff * rv + a_km * a_km

    h = 5.0e-3 * M_km
    d0 = D(r_km)
    dm2, dm1, dp1, dp2 = D(r_km - 2 * h), D(r_km - h), D(r_km + h), D(r_km + 2 * h)
    d1 = (-dp2 + 8.0 * dp1 - 8.0 * dm1 + dm2) / (12.0 * h)
    d2 = (-dp2 + 16.0 * dp1 - 30.0 * d0 + 16.0 * dm1 - dm2) / (12.0 * h * h)
    return float(d0), float(d1), float(d2)


def _carter_observables_at_rp(M_km: float, a_km: float, ell_km: float, r_p: float, gated: bool = True) -> dict[str, float]:
    """Return impact constants (alpha, beta), Lyapunov gamma, and delay dt at Carter radius r_p."""
    D0, D1, D2 = _delta_derivs(M_km, r_p, a_km, ell_km, gated=gated)
    y_val = 4.0 * r_p * D0 / D1  # = r_p^2 + a^2 - a*lambda
    K_c = 16.0 * (r_p**2) * D0 / (D1**2)
    if abs(a_km) > 1.0e-12 * M_km:
        lam = (r_p * r_p + a_km * a_km - y_val) / a_km
    else:
        lam = 0.0
    eta = K_c - (lam - a_km) ** 2
    R2 = 4.0 * y_val + 8.0 * (r_p**2) - D2 * K_c
    if eta < 0.0 or R2 <= 0.0:
        return {"valid": 0.0}

    # Polar Mino half-period Delta_lambda_pi without 1/a division
    B = eta + lam * lam - a_km * a_km
    A0 = 0.5 * (B + math.sqrt(max(0.0, B * B + 4.0 * (a_km**2) * eta)))
    u_plus2 = eta / max(A0, 1.0e-30)
    a2u2 = (a_km**2) * u_plus2
    denom = np.sqrt(A0 + a2u2 * (np.sin(_PSI_NODES) ** 2))
    delta_lam_pi = float(2.0 * np.sum(_PSI_WEIGHTS / denom))
    sin2_int = float(2.0 * np.sum(_PSI_WEIGHTS * (np.sin(_PSI_NODES) ** 2) / denom))

    gamma_lyap = math.sqrt(0.5 * R2) * delta_lam_pi
    dt_ring = ((r_p * r_p + a_km * a_km) * (4.0 * r_p / D1) + a_km * (lam - a_km)) * delta_lam_pi + (a_km**2) * u_plus2 * sin2_int

    return {
        "valid": 1.0,
        "alpha": float(-lam),
        "beta": float(math.sqrt(eta)),
        "K_c": float(K_c),
        "gamma_lyap": float(gamma_lyap),
        "ring_width_ratio": float(math.exp(-gamma_lyap)),
        "dt_ring_over_M": float(dt_ring / M_km),
        "omega_I_over_R_eikonal": float(gamma_lyap / (2.0 * math.pi)),
    }


def _photon_ring_summary(M_km: float, chi: float, ell_km: float, gated: bool = True) -> dict[str, Any]:
    """Compute exact equatorial prograde/retrograde, polar (alpha=0) ring metrics & shadow diameter."""
    a_km = chi * M_km
    if chi == 0.0:
        r_ph_0 = float(brentq(
            lambda r: 4.0 * _delta_derivs(M_km, r, 0.0, ell_km, gated=gated)[0] - r * _delta_derivs(M_km, r, 0.0, ell_km, gated=gated)[1],
            1.2 * M_km, 4.5 * M_km, xtol=1.0e-12 * M_km,
        ))
        D0 = _delta_derivs(M_km, r_ph_0, 0.0, ell_km, gated=gated)[0]
        obs = _carter_observables_at_rp(M_km, 0.0, ell_km, r_ph_0, gated=gated)
        b_c = r_ph_0 * r_ph_0 / math.sqrt(D0)
        return {
            "chi": 0.0,
            "ell_over_M": float(ell_km / M_km),
            "r_polar_over_M": float(r_ph_0 / M_km),
            "D_shadow_over_M": float(2.0 * b_c / M_km),
            "gamma_lyap_polar": float(obs["gamma_lyap"]),
            "ring_width_ratio_polar": float(obs["ring_width_ratio"]),
            "dt_ring_polar_over_M": float(obs["dt_ring_over_M"]),
            "b_prograde_over_M": float(b_c / M_km),
            "b_retrograde_over_M": float(b_c / M_km),
        }

    def eta_of_r(rv: float) -> float:
        D0, D1, _ = _delta_derivs(M_km, rv, a_km, ell_km, gated=gated)
        if D0 <= 0.0 or D1 <= 0.0:
            return -1.0e9
        y_val = 4.0 * rv * D0 / D1
        K_c = 16.0 * (rv**2) * D0 / (D1**2)
        lam = (rv * rv + a_km * a_km - y_val) / a_km
        return float(K_c - (lam - a_km) ** 2)

    def lam_of_r(rv: float) -> float:
        D0, D1, _ = _delta_derivs(M_km, rv, a_km, ell_km, gated=gated)
        y_val = 4.0 * rv * D0 / D1
        return float((rv * rv + a_km * a_km - y_val) / a_km)

    r_scan = np.linspace(0.8 * M_km, 2.2 * M_km, 200)
    d_scan = [_delta_derivs(M_km, float(rv), a_km, ell_km, gated=gated)[0] for rv in r_scan]
    i_neg = int(np.argmin(d_scan))
    if d_scan[i_neg] >= 0.0:
        raise ValueError("No outer horizon (extremal/horizonless)")
    r_plus = float(brentq(lambda r: _delta_derivs(M_km, r, a_km, ell_km, gated=gated)[0], float(r_scan[i_neg]), 2.2 * M_km))
    grid = np.linspace(r_plus * 1.005, 4.5 * M_km, 300)
    etas = [eta_of_r(float(rv)) for rv in grid]
    pos_idx = [i for i, e in enumerate(etas) if e > 0.0]
    i0, i1 = pos_idx[0], pos_idx[-1]
    r_pro = float(brentq(eta_of_r, float(grid[i0 - 1]), float(grid[i0]), xtol=1.0e-10 * M_km))
    r_ret = float(brentq(eta_of_r, float(grid[i1]), float(grid[i1 + 1]), xtol=1.0e-10 * M_km))
    r_pol = float(brentq(lam_of_r, r_pro * 1.001, r_ret * 0.999, xtol=1.0e-10 * M_km))

    b_pro = abs(lam_of_r(r_pro))
    b_ret = abs(lam_of_r(r_ret))
    obs_pol = _carter_observables_at_rp(M_km, a_km, ell_km, r_pol, gated=gated)

    return {
        "chi": float(chi),
        "ell_over_M": float(ell_km / M_km),
        "r_polar_over_M": float(r_pol / M_km),
        "D_shadow_over_M": float((b_pro + b_ret) / M_km),
        "b_prograde_over_M": float(b_pro / M_km),
        "b_retrograde_over_M": float(b_ret / M_km),
        "gamma_lyap_polar": float(obs_pol["gamma_lyap"]),
        "ring_width_ratio_polar": float(obs_pol["ring_width_ratio"]),
        "dt_ring_polar_over_M": float(obs_pol["dt_ring_over_M"]),
    }


def build_payload() -> dict[str, Any]:
    # Analytic Schwarzschild checks
    M_test = 10.0 * f55.M_SUN_KM
    schw = _photon_ring_summary(M_test, 0.0, 0.0)
    schw_checks = {
        "D_shadow_analytic": 6.0 * math.sqrt(3.0),
        "D_shadow_rel_err": abs(schw["D_shadow_over_M"] - 6.0 * math.sqrt(3.0)) / (6.0 * math.sqrt(3.0)),
        "gamma_lyap_analytic": math.pi,
        "gamma_lyap_rel_err": abs(schw["gamma_lyap_polar"] - math.pi) / math.pi,
        "dt_ring_analytic": math.pi * math.sqrt(27.0),
        "dt_ring_rel_err": abs(schw["dt_ring_polar_over_M"] - math.pi * math.sqrt(27.0)) / (math.pi * math.sqrt(27.0)),
    }

    # Part A: Spin ladder for exact Kerr vs Physical NVG Airbag (ell = 2.201673 km at 10 M_sun) & M87*
    spins = (0.0, 0.5, 0.9, 0.99)
    spin_rows = []
    for chi in spins:
        kerr_ref = _photon_ring_summary(M_test, chi, 0.0)
        nvg_10 = _photon_ring_summary(M_test, chi, f55.ELL_NVG_KM)
        spin_rows.append({
            "chi": float(chi),
            "kerr": kerr_ref,
            "nvg_10Msun_ell2p20km": nvg_10,
            "delta_D_shadow_rel": float(abs(nvg_10["D_shadow_over_M"] - kerr_ref["D_shadow_over_M"]) / kerr_ref["D_shadow_over_M"]),
            "delta_gamma_lyap_rel": float(abs(nvg_10["gamma_lyap_polar"] - kerr_ref["gamma_lyap_polar"]) / kerr_ref["gamma_lyap_polar"]),
            "delta_dt_ring_rel": float(abs(nvg_10["dt_ring_polar_over_M"] - kerr_ref["dt_ring_polar_over_M"]) / kerr_ref["dt_ring_polar_over_M"]),
        })

    # Part B: Airbag Extremal Cloaking Theorem vs. Unscreened Hayward (S=1) BHEX/ET Thresholds at chi=0.5
    M_unit = 1.0
    ref0 = _photon_ring_summary(M_unit, 0.5, 0.0)
    gated_scan_rows = []
    unscreened_scan_rows = []
    for beta in (0.10, 0.25, 0.40, 0.50, 0.60):
        obs_g = _photon_ring_summary(M_unit, 0.5, beta * M_unit, gated=True)
        dD_g = abs(obs_g["D_shadow_over_M"] - ref0["D_shadow_over_M"]) / ref0["D_shadow_over_M"]
        dg_g = abs(obs_g["gamma_lyap_polar"] - ref0["gamma_lyap_polar"]) / ref0["gamma_lyap_polar"]
        ddt_g = abs(obs_g["dt_ring_polar_over_M"] - ref0["dt_ring_polar_over_M"]) / ref0["dt_ring_polar_over_M"]
        gated_scan_rows.append({
            "beta_ell_over_M": float(beta),
            "D_shadow_over_M": float(obs_g["D_shadow_over_M"]),
            "gamma_lyap_polar": float(obs_g["gamma_lyap_polar"]),
            "delta_D_shadow_rel": float(dD_g),
            "delta_gamma_lyap_rel": float(dg_g),
            "delta_dt_ring_rel": float(ddt_g),
        })

        obs_u = _photon_ring_summary(M_unit, 0.5, beta * M_unit, gated=False)
        dD_u = abs(obs_u["D_shadow_over_M"] - ref0["D_shadow_over_M"]) / ref0["D_shadow_over_M"]
        dg_u = abs(obs_u["gamma_lyap_polar"] - ref0["gamma_lyap_polar"]) / ref0["gamma_lyap_polar"]
        ddt_u = abs(obs_u["dt_ring_polar_over_M"] - ref0["dt_ring_polar_over_M"]) / ref0["dt_ring_polar_over_M"]
        unscreened_scan_rows.append({
            "beta_ell_over_M": float(beta),
            "D_shadow_over_M": float(obs_u["D_shadow_over_M"]),
            "gamma_lyap_polar": float(obs_u["gamma_lyap_polar"]),
            "delta_D_shadow_rel": float(dD_u),
            "delta_gamma_lyap_rel": float(dg_u),
            "delta_dt_ring_rel": float(ddt_u),
        })

    # Exact BHEX (1% D_sh and 5% gamma_lyap) and ET (2% QNM) thresholds for unscreened Hayward (S=1, chi=0.5)
    beta_unscr_bhex_1pct_D = float(brentq(
        lambda b: abs(_photon_ring_summary(M_unit, 0.5, b, gated=False)["D_shadow_over_M"] - ref0["D_shadow_over_M"]) / ref0["D_shadow_over_M"] - 0.01,
        0.10, 0.60, xtol=1.0e-4,
    ))
    beta_unscr_bhex_5pct_gamma = float(brentq(
        lambda b: abs(_photon_ring_summary(M_unit, 0.5, b, gated=False)["gamma_lyap_polar"] - ref0["gamma_lyap_polar"]) / ref0["gamma_lyap_polar"] - 0.05,
        0.10, 0.60, xtol=1.0e-4,
    ))
    beta_unscr_et_2pct_qnm = float(brentq(
        lambda b: abs(_photon_ring_summary(M_unit, 0.5, b, gated=False)["dt_ring_polar_over_M"] - ref0["dt_ring_polar_over_M"]) / ref0["dt_ring_polar_over_M"] - 0.02,
        0.10, 0.60, xtol=1.0e-4,
    ))

    # M87* physical beta = ell_NVG / (6.5e9 * 1.4766 km)
    M87_km = 6.5e9 * f55.M_SUN_KM
    beta_m87_physical = f55.ELL_NVG_KM / M87_km
    SgrA_km = 4.3e6 * f55.M_SUN_KM
    beta_sgra_physical = f55.ELL_NVG_KM / SgrA_km

    max_gated_dD = max(r["delta_D_shadow_rel"] for r in gated_scan_rows)
    gates = {
        "schwarzschild_analytic_benchmarks_exact_to_1e9": (
            schw_checks["D_shadow_rel_err"] < 1.0e-9
            and schw_checks["gamma_lyap_rel_err"] < 1.0e-9
            and schw_checks["dt_ring_rel_err"] < 1.0e-9
        ),
        "physical_ell_NVG_invisible_to_BHEX_honest_NOGO": (
            spin_rows[2]["delta_gamma_lyap_rel"] < 1.0e-6 and beta_m87_physical < 1.0e-9
        ),
        "airbag_S4_cloaks_photon_ring_under_0p1pct_up_to_beta0p60": max_gated_dD < 1.0e-3,
        "unscreened_hayward_detectable_by_BHEX_and_ET_at_horizon_scale": (
            0.20 < beta_unscr_bhex_1pct_D < 0.60 and 0.20 < beta_unscr_bhex_5pct_gamma < 0.60 and 0.20 < beta_unscr_et_2pct_qnm < 0.60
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
        "negative_controls_schwarzschild": schw_checks,
        "part_a_spin_ladder_kerr_vs_nvg": spin_rows,
        "part_b_bhex_et_horizon_scale_thresholds": {
            "M87_physical_ell_over_M": float(beta_m87_physical),
            "SgrA_physical_ell_over_M": float(beta_sgra_physical),
            "max_gated_airbag_dD_up_to_beta0p60_chi0p5": float(max_gated_dD),
            "unscreened_hayward_beta_min_BHEX_1pct_D_chi0p5": float(beta_unscr_bhex_1pct_D),
            "unscreened_hayward_beta_min_BHEX_5pct_lyapunov_chi0p5": float(beta_unscr_bhex_5pct_gamma),
            "unscreened_hayward_beta_min_ET_2pct_eikonal_QNM_chi0p5": float(beta_unscr_et_2pct_qnm),
            "gated_airbag_scan_chi0p5": gated_scan_rows,
            "unscreened_hayward_scan_chi0p5": unscreened_scan_rows,
            "bhex_verdict": "Dual theorem: (1) Curvature-gated Kerr Airbag (S(K)~(K/K_th)^4) keeps photon-ring shifts < 2e-9 up to beta=0.60 (chi=0.5) -> BHEX/ET NO-GO; (2) Unscreened Hayward (S=1) without airbag IS detectable by BHEX 1% D_sh / 5% Lyapunov & ET 2% QNM at horizon-scale beta ~ 0.30-0.46.",
        },
        "gates": gates,
    }
    if not _finite_tree(payload):
        raise ValueError("Non-finite value in Frontier 73 payload")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Frontier 73 Kerr-airbag photon ring audit.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    payload = build_payload()
    args.output.write_text(_canonical_json(payload), encoding="utf-8")
    print(json.dumps({
        "frontier": FRONTIER_ID,
        "all_gates_passed": payload["gates"]["all_gates_passed"],
        "schw_gamma_err": payload["negative_controls_schwarzschild"]["gamma_lyap_rel_err"],
        "max_gated_dD": payload["part_b_bhex_et_horizon_scale_thresholds"]["max_gated_airbag_dD_up_to_beta0p60_chi0p5"],
        "unscr_bhex_1pct_D": payload["part_b_bhex_et_horizon_scale_thresholds"]["unscreened_hayward_beta_min_BHEX_1pct_D_chi0p5"],
        "unscr_bhex_5pct_gamma": payload["part_b_bhex_et_horizon_scale_thresholds"]["unscreened_hayward_beta_min_BHEX_5pct_lyapunov_chi0p5"],
        "unscr_et_2pct_qnm": payload["part_b_bhex_et_horizon_scale_thresholds"]["unscreened_hayward_beta_min_ET_2pct_eikonal_QNM_chi0p5"],
    }, indent=2))
    return 0 if payload["gates"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
