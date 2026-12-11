#!/usr/bin/env python3
"""Frontier 110: 229Th 2024 JILA Nuclear Clock & PSI n2EDM vs 12.82 GHz NVG Axion Haloscope.

Direct quantitative comparison of three precision frontier experiments probing the
frozen NVG PQ/theta sector (m_theta = 53.01 ueV, f_theta = 12.8153 GHz, f_a = 1.07e11 GeV):
  1. JILA 2024 229Th solid-state nuclear clock (nu = 2.0204 PHz, K_theta ~ 1e4):
     evaluates oscillating/DC nuclear transition shift delta_nu/nu from 53 ueV dark matter
     and derives the exact crossover mass m_a below which nuclear clocks reach 10^-19 floor.
  2. PSI n2EDM neutron EDM experiment (sensitivity 1.0e-27 e*cm, d_n = 2.4e-16 * theta e*cm):
     separates static PQ relaxation reach |theta_bar| < 4.2e-12 from 12.82 GHz AC DM signal.
  3. Frontier 99 20-disk MADMAX dielectric booster (10 T, LaAlO3, sigma_gap = 50 um):
     confirms haloscope broadband conversion is the unique viable discovery channel at 53 ueV.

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

import nvg_frontier95_dfsz_photon_haloscope_madmax_organ_audit as f95  # noqa: E402

F99_JSON_PATH = HERE / "nvg_frontier99_madmax_20disk_tmatrix_tolerance_audit_results.json"
SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier110_th229_nuclear_clock_nedm_12p82ghz_axion_audit_results.json"

SCHEMA_VERSION = "nvg_frontier110_th229_nuclear_clock_nedm_12p82ghz_axion_audit.v1"
FRONTIER_ID = "FRONTIER110_TH229_NUCLEAR_CLOCK_NEDM_AXION"
STATUS_PASS = "PASS_TH229_NUCLEAR_CLOCK_NEDM_AXION_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

HBAR_C_GEV_CM = 1.973269804e-14
RHO_DM_LOCAL_GEV_CM3 = 0.45
NU_TH229_HZ = 2.020407384335e15
K_THETA_NUCLEAR = 1.0e4
NUCLEAR_THETA_COEFF = 0.11  # delta_alpha/alpha_s -> delta_E/E ~ K_theta * 0.11 * theta^2 (Kim/Perez/Ubaldi)
TH229_FRAC_FLOOR = 1.0e-19
DN_COEFF_E_CM = 2.4e-16
N2EDM_STATIC_FLOOR_E_CM = 1.0e-27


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


def _evaluate_probe_signals(
    rho_dm_gev_cm3: float,
    m_a_uev: float,
    f_a_gev: float,
    k_theta: float,
) -> dict[str, float]:
    rho_nat_gev4 = rho_dm_gev_cm3 * (HBAR_C_GEV_CM ** 3)
    m_gev = m_a_uev * 1.0e-15
    theta0 = math.sqrt(2.0 * rho_nat_gev4) / (m_gev * f_a_gev) if (m_gev > 0.0 and f_a_gev > 0.0 and rho_dm_gev_cm3 > 0.0) else 0.0
    # theta^2(t) = theta0^2 * cos^2(omega_a t) -> both DC offset and 2*f_a AC amplitude equal 0.5 * theta0^2
    frac_th229 = 0.5 * abs(k_theta) * NUCLEAR_THETA_COEFF * (theta0 ** 2)
    d_nu_hz = frac_th229 * NU_TH229_HZ
    dn_osc_e_cm = DN_COEFF_E_CM * theta0
    return {
        "theta0_osc": float(theta0),
        "th229_frac_shift": float(frac_th229),
        "th229_delta_nu_Hz": float(d_nu_hz),
        "dn_osc_e_cm": float(dn_osc_e_cm),
    }


def main() -> int:
    f_theta_ghz = float(f95.F_THETA_GHZ)
    m_theta_uev = float(f95.M_THETA_UEV)
    f_a_gev = float(f95.F_A_GEV)

    # 1. Negative controls
    neg_zero_dm = _evaluate_probe_signals(0.0, m_theta_uev, f_a_gev, K_THETA_NUCLEAR)
    neg_zero_k = _evaluate_probe_signals(RHO_DM_LOCAL_GEV_CM3, m_theta_uev, f_a_gev, 0.0)

    # 2. Benchmarks at 100% and 24% DM fraction for frozen NVG 53.01 ueV mode
    sig_100pct = _evaluate_probe_signals(RHO_DM_LOCAL_GEV_CM3, m_theta_uev, f_a_gev, K_THETA_NUCLEAR)
    sig_24pct = _evaluate_probe_signals(0.24 * RHO_DM_LOCAL_GEV_CM3, m_theta_uev, f_a_gev, K_THETA_NUCLEAR)

    # 3. Ultralight crossover mass where JILA 229Th 10^-19 floor becomes sensitive:
    #    frac_th229 = 0.5 * K_theta * 0.11 * (2 rho_nat / (m^2 f_a^2)) = 1e-19
    rho_nat = RHO_DM_LOCAL_GEV_CM3 * (HBAR_C_GEV_CM ** 3)
    m_cross_fixed_fa_gev = math.sqrt((K_THETA_NUCLEAR * NUCLEAR_THETA_COEFF * rho_nat) / TH229_FRAC_FLOOR) / f_a_gev
    m_cross_fixed_fa_ev = m_cross_fixed_fa_gev * 1.0e9
    # Positive control evaluation well below crossover mass (e.g., fuzzy/ultralight m = 1e-20 eV = 1e-14 ueV)
    pos_ultralight_1e20ev = _evaluate_probe_signals(RHO_DM_LOCAL_GEV_CM3, 1.0e-14, f_a_gev, K_THETA_NUCLEAR)

    # 4. PSI n2EDM static PQ bound
    theta_bar_limit_n2edm = N2EDM_STATIC_FLOOR_E_CM / DN_COEFF_E_CM
    dn_osc_shortfall_ratio = N2EDM_STATIC_FLOOR_E_CM / sig_100pct["dn_osc_e_cm"]

    # 5. Anchor directly to Frontier 99 20-disk MADMAX at 50 um jitter
    f99 = json.loads(F99_JSON_PATH.read_text(encoding="utf-8"))
    madmax_50um = f99["DFSZ_scan_budget_vs_jitter"]["sigma_50um"]

    gates = {
        "G1_negative_controls_zero_DM_and_zero_Ktheta_yield_exact_zero": bool(
            neg_zero_dm["theta0_osc"] == 0.0
            and neg_zero_dm["th229_frac_shift"] == 0.0
            and neg_zero_dm["dn_osc_e_cm"] == 0.0
            and neg_zero_k["th229_frac_shift"] == 0.0
        ),
        "G2_positive_control_ultralight_1e20eV_exceeds_th229_1e19_floor": bool(
            pos_ultralight_1e20ev["th229_frac_shift"] > TH229_FRAC_FLOOR
            and m_cross_fixed_fa_ev < 1.0e-11
        ),
        "G3_honest_nogo_th229_and_osc_n2edm_miss_53ueV_DM_by_gt6_orders": bool(
            sig_100pct["th229_frac_shift"] < 1.0e-12 * TH229_FRAC_FLOOR
            and dn_osc_shortfall_ratio > 1.0e6
            and 1.0e-12 < theta_bar_limit_n2edm < 1.0e-11
        ),
        "G4_f99_madmax_20disk_50um_uniquely_covers_band_in_subyear_SqJPA_or_hours_SPD": bool(
            madmax_50um["days_1sigma_SqJPA"] < 365.0
            and madmax_50um["days_1sigma_SPD20mK"] < 0.05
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
        "frozen_nvg_axion_sector": {
            "f_theta_GHz": f_theta_ghz,
            "m_theta_ueV": m_theta_uev,
            "f_a_GeV": f_a_gev,
            "two_f_theta_GHz": 2.0 * f_theta_ghz,
        },
        "jila_229Th_nuclear_clock": {
            "nu_Th229_Hz": NU_TH229_HZ,
            "K_theta": K_THETA_NUCLEAR,
            "clock_floor_frac": TH229_FRAC_FLOOR,
            "nvg_53ueV_100pct_DM": sig_100pct,
            "nvg_53ueV_24pct_DM": sig_24pct,
            "ultralight_crossover_mass_eV_at_fixed_fa": m_cross_fixed_fa_ev,
            "positive_control_1e20eV_shift": pos_ultralight_1e20ev["th229_frac_shift"],
        },
        "psi_n2EDM": {
            "static_sensitivity_e_cm": N2EDM_STATIC_FLOOR_E_CM,
            "static_PQ_theta_bar_limit": theta_bar_limit_n2edm,
            "osc_d_n_100pct_DM_e_cm": sig_100pct["dn_osc_e_cm"],
            "osc_shortfall_factor": dn_osc_shortfall_ratio,
        },
        "f99_madmax_20disk_50um_reference": madmax_50um,
        "negative_controls": {
            "zero_DM": neg_zero_dm,
            "zero_Ktheta": neg_zero_k,
        },
        "gates": gates,
        "honest_verdict": [
            f"Honest precision No-Go for JILA 229Th nuclear clock at 53.01 ueV (12.82 GHz, f_a=1.07e11 GeV): DM amplitude theta0 = {sig_100pct['theta0_osc']:.2e} induces delta_nu/nu = {sig_100pct['th229_frac_shift']:.2e} at 25.63 GHz — ~15 orders below the 10^-19 floor (nuclear clocks beat 10^-19 at fixed f_a only below m_a = {m_cross_fixed_fa_ev:.2e} eV).",
            f"PSI n2EDM constrains static PQ relaxation to |theta_bar| < {theta_bar_limit_n2edm:.2e}, while oscillating 12.82 GHz d_n = {sig_100pct['dn_osc_e_cm']:.2e} e*cm lies {dn_osc_shortfall_ratio:.2e}x below static sensitivity — leaving Frontier 99's 20-disk MADMAX (sigma_gap=50 um: {madmax_50um['days_1sigma_SqJPA']:.1f} d Sq.JPA / {madmax_50um['days_1sigma_SPD20mK']*24.0:.2f} hr SPD) as the unique discovery probe.",
        ],
    }

    assert _finite_tree(payload), "Non-finite value in Frontier 110!"
    assert gates["all_gates_passed"], f"Frontier 110 gate failure: {gates}"
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "gates": gates,
        "theta0_100pct": sig_100pct["theta0_osc"],
        "th229_frac_shift_53ueV": sig_100pct["th229_frac_shift"],
        "th229_crossover_eV": m_cross_fixed_fa_ev,
        "n2EDM_static_theta_bar_limit": theta_bar_limit_n2edm,
        "n2EDM_osc_e_cm": sig_100pct["dn_osc_e_cm"],
        "madmax_50um_SqJPA_days": madmax_50um["days_1sigma_SqJPA"],
        "madmax_50um_SPD_hours": madmax_50um["days_1sigma_SPD20mK"] * 24.0,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
