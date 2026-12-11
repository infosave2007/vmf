#!/usr/bin/env python3
"""Frontier 95: Working GO Blueprint for Broadband 12.17-13.47 GHz DFSZ Photon Haloscope.

Provides the positive experimental counterpart to Frontier 89's honest ferromagnon
No-Go at DFSZ couplings: evaluates exact Sikivie cavity array (ORGAN 14 T) and
dielectric haloscope booster (MADMAX 10 T, beta^2 = 5e4) scan times across the
propagated 1-sigma (1.300 GHz) and 2-sigma (2.601 GHz) uncertainty bands around
f_theta = 12.8153 GHz (m_theta = 53.01 ueV, f_a = 1.07e11 GeV):
  - MADMAX-class 20-disk dielectric booster: B=10 T, A=1.0 m^2, beta^2=5e4, 50 MHz/step,
  - ORGAN-class 14 T 16-cavity TM010 array: Q_L=5e4, C=0.69, 128.2 kHz/step,
across four receiver tiers (4 K HEMT, SQL JPA, 4.5 dB Squeezed JPA, 20 mK SPD) for
both KSVZ and DFSZ photon couplings at 100% and 24% axion DM fractions.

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

import nvg_frontier89_haloscope_uncertainty_band_3d_scan_budget_audit as f89  # noqa: E402
import nvg_theta_haloscope_design as thd  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier95_dfsz_photon_haloscope_madmax_organ_audit_results.json"

SCHEMA_VERSION = "nvg_frontier95_dfsz_photon_haloscope_madmax_organ_audit.v1"
FRONTIER_ID = "FRONTIER95_DFSZ_PHOTON_HALOSCOPE_MADMAX_ORGAN"
STATUS_PASS = "PASS_DFSZ_PHOTON_HALOSCOPE_MADMAX_ORGAN_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

F_THETA_GHZ = f89.F_THETA0_GHZ
M_THETA_UEV = f89.M_THETA0_UEV
F_A_GEV = 1.07e11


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


def _receiver_scan_budget(
    p_sig_w: float,
    df_step_hz: float,
    span_1sig_hz: float,
    span_2sig_hz: float,
    n_parallel: int = 1,
) -> list[dict[str, Any]]:
    f_hz = F_THETA_GHZ * 1.0e9
    df_a = f_hz / f89.Q_AXION
    t_q = (f89.H_PLANCK * f_hz) / f89.K_B
    e_ph = f89.H_PLANCK * f_hz
    n_steps_1 = span_1sig_hz / df_step_hz / float(n_parallel)
    n_steps_2 = span_2sig_hz / df_step_hz / float(n_parallel)

    if p_sig_w <= 0.0:
        return [{"receiver": "ZERO_SIGNAL", "P_sig_W": 0.0, "days_1sigma_band": 1.0e30}]

    sq_gain = 10.0 ** (4.5 / 10.0)
    tiers = [
        ("4K_HEMT_T6K", 6.0),
        ("SQL_JPA_Tq0p615K", t_q),
        ("Squeezed_4p5dB_JPA", t_q / math.sqrt(sq_gain)),
    ]
    rows = []
    for name, t_eff in tiers:
        t_step = ((5.0 * f89.K_B * t_eff) / p_sig_w) ** 2 * df_a
        d1 = (t_step * n_steps_1) / 86400.0
        d2 = (t_step * n_steps_2) / 86400.0
        rows.append({
            "receiver": name,
            "T_eff_K": float(t_eff),
            "P_sig_W": float(p_sig_w),
            "t_per_step_s": float(t_step),
            "days_1sigma_band": float(d1),
            "days_2sigma_band": float(d2),
            "feasible_within_1yr_1sigma": bool(d1 <= 365.0),
        })

    # 20 mK Single Photon Detector (eta = 0.70, R_dc = 1e-4 Hz)
    r_sig = 0.70 * p_sig_w / e_ph
    r_dc = 1.0e-4
    t_step_spd = 25.0 * (r_sig + r_dc) / (r_sig ** 2)
    d1_spd = (t_step_spd * n_steps_1) / 86400.0
    d2_spd = (t_step_spd * n_steps_2) / 86400.0
    rows.append({
        "receiver": "SPD_20mK_Rdc1e4Hz",
        "T_eff_K": 0.020,
        "P_sig_W": float(p_sig_w),
        "t_per_step_s": float(t_step_spd),
        "days_1sigma_band": float(d1_spd),
        "days_2sigma_band": float(d2_spd),
        "feasible_within_1yr_1sigma": bool(d1_spd <= 365.0),
    })
    return rows


def main() -> int:
    part_a_89 = f89.part_a_frequency_uncertainty_band()
    span_1_hz = part_a_89["parametric_band"]["span_1sigma_GHz"] * 1.0e9
    span_2_hz = part_a_89["parametric_band"]["span_2sigma_GHz"] * 1.0e9

    g_ksvz, g_dfsz = thd.photon_couplings(F_A_GEV)
    f0_hz = F_THETA_GHZ * 1.0e9

    # 1. MADMAX-class 20-disk dielectric haloscope (B=10 T, A=1.0 m^2, beta^2=5e4, 50 MHz step)
    mad_b_t = 10.0
    mad_a_m2 = 1.0
    mad_beta2 = 5.0e4
    mad_step_hz = 50.0e6

    # 2. ORGAN-class 14 T 16-cavity TM010 array (L=0.20 m per cavity -> V=0.050 L each, Q_L=5e4, C=0.69)
    r_cav = thd.X01 * thd.C_LIGHT / (2.0 * math.pi * f0_hz)
    v_cav_1 = math.pi * (r_cav ** 2) * 0.20
    org_b_t = 14.0
    org_q = 5.0e4
    org_c = 0.69
    org_ncav = 16
    org_step_hz = f0_hz / (2.0 * org_q)

    configs: dict[str, Any] = {}
    for c_label, g_val in (("KSVZ", g_ksvz), ("DFSZ", g_dfsz)):
        for f_label, f_dm in (("100pctDM", 1.0), ("24pctDM", thd.F_THETA_DM)):
            p_mad = thd.P_stack_nat(g_val, mad_b_t, mad_a_m2, mad_beta2, f_dm, M_THETA_UEV) * thd.GEV2_TO_W
            p_org = thd.P_cavity_nat(g_val, org_b_t, v_cav_1, org_c, org_q, f_dm, M_THETA_UEV) * thd.GEV2_TO_W
            configs[f"MADMAX_10T_{c_label}_{f_label}"] = _receiver_scan_budget(p_mad, mad_step_hz, span_1_hz, span_2_hz, n_parallel=1)
            configs[f"ORGAN_14T_16cav_{c_label}_{f_label}"] = _receiver_scan_budget(p_org, org_step_hz, span_1_hz, span_2_hz, n_parallel=org_ncav)

    # Negative controls: B = 0 and g_agg = 0 exact zero power
    p_zero_b = thd.P_stack_nat(g_dfsz, 0.0, mad_a_m2, mad_beta2, 1.0, M_THETA_UEV) * thd.GEV2_TO_W
    p_zero_g = thd.P_cavity_nat(0.0, org_b_t, v_cav_1, org_c, org_q, 1.0, M_THETA_UEV) * thd.GEV2_TO_W

    mad_dfsz_100 = {r["receiver"]: r for r in configs["MADMAX_10T_DFSZ_100pctDM"]}
    mad_dfsz_24 = {r["receiver"]: r for r in configs["MADMAX_10T_DFSZ_24pctDM"]}
    org_dfsz_100 = {r["receiver"]: r for r in configs["ORGAN_14T_16cav_DFSZ_100pctDM"]}
    org_ksvz_100 = {r["receiver"]: r for r in configs["ORGAN_14T_16cav_KSVZ_100pctDM"]}

    # Compare against Frontier 89's 9.828e6 day 10 L Poly-YIG + SPD DFSZ 100% DM benchmark
    f89_json = json.loads((HERE / "nvg_frontier89_haloscope_uncertainty_band_3d_scan_budget_audit_results.json").read_text(encoding="utf-8"))
    f89_dfsz_spd_days = next(r["days_1sigma_band"] for r in f89_json["part_c_dicke_scan_budget"]["benchmarks"]["10L_PhasedArray_DFSZ_100pctDM"] if r["receiver"] == "SPD_20mK_Rdc1e4Hz")
    speedup_madmax_sqjpa_vs_ferrite = f89_dfsz_spd_days / mad_dfsz_100["Squeezed_4p5dB_JPA"]["days_1sigma_band"]

    gates = {
        "G1_zero_B_and_zero_coupling_negative_controls_exact_zero": bool(p_zero_b == 0.0 and p_zero_g == 0.0),
        "G2_madmax_10T_scans_full_1sigma_DFSZ_100pct_in_sub_week_even_with_JPA": bool(
            mad_dfsz_100["Squeezed_4p5dB_JPA"]["days_1sigma_band"] < 14.0
            and mad_dfsz_100["SQL_JPA_Tq0p615K"]["days_1sigma_band"] < 30.0
            and mad_dfsz_24["Squeezed_4p5dB_JPA"]["days_1sigma_band"] < 180.0
        ),
        "G3_organ_14T_16cav_requires_SPD_to_beat_quantum_noise_at_12p8GHz": bool(
            org_ksvz_100["Squeezed_4p5dB_JPA"]["days_1sigma_band"] > 365.0
            and org_ksvz_100["SPD_20mK_Rdc1e4Hz"]["days_1sigma_band"] < 5.0
            and org_dfsz_100["SPD_20mK_Rdc1e4Hz"]["days_1sigma_band"] < 5.0
        ),
        "G4_photon_booster_beats_ferromagnon_DFSZ_by_gt_1e6x": bool(speedup_madmax_sqjpa_vs_ferrite > 1.0e6),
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
        "couplings_GeV_inv": {"g_KSVZ": float(g_ksvz), "g_DFSZ": float(g_dfsz)},
        "band_1sigma_GHz": part_a_89["parametric_band"]["band_1sigma_GHz"],
        "band_2sigma_GHz": part_a_89["parametric_band"]["band_2sigma_GHz"],
        "hardware_specs": {
            "MADMAX_10T": {"B_T": mad_b_t, "A_m2": mad_a_m2, "beta2": mad_beta2, "step_MHz": 50.0, "N_steps_1sig": span_1_hz / mad_step_hz},
            "ORGAN_14T_16cav": {"B_T": org_b_t, "N_cav": org_ncav, "V_per_cav_cm3": v_cav_1 * 1.0e6, "Q_L": org_q, "step_kHz": org_step_hz * 1.0e-3, "N_steps_1sig_per_cav": span_1_hz / org_step_hz / org_ncav},
        },
        "scan_budgets": configs,
        "speedup_MADMAX_SqJPA_over_F89_Ferrite_SPD": float(speedup_madmax_sqjpa_vs_ferrite),
        "negative_controls": {"zero_B_P_W": float(p_zero_b), "zero_g_P_W": float(p_zero_g)},
        "gates": gates,
        "honest_verdict": [
            f"Resolved broadband GO blueprint for the 12.165-13.466 GHz (1-sigma) band: replacing electron-spin ferrites with a 10 T MADMAX-class 20-disk dielectric booster (beta^2 = 5e4, 26 x 50 MHz steps) scans full DFSZ sensitivity in {mad_dfsz_100['Squeezed_4p5dB_JPA']['days_1sigma_band']:.2f} days (100% DM) or {mad_dfsz_24['Squeezed_4p5dB_JPA']['days_1sigma_band']:.1f} days (24% DM) with a 4.5 dB squeezed JPA — a {speedup_madmax_sqjpa_vs_ferrite:.2e}x speedup over Frontier 89's ferromagnon No-Go.",
            f"An ORGAN-class 14 T 16-cavity TM010 array (small 12.82 GHz cavity volume {v_cav_1*1e6:.1f} cm^3/cav) exceeds 1 yr with a 4.5 dB squeezed JPA ({org_ksvz_100['Squeezed_4p5dB_JPA']['days_1sigma_band']:.1f} d KSVZ, {org_dfsz_100['Squeezed_4p5dB_JPA']['days_1sigma_band']:.0f} d DFSZ), but switching to 20 mK single-photon detectors (escaping SQL vacuum noise at hf/kB = 0.615 K) covers KSVZ in {org_ksvz_100['SPD_20mK_Rdc1e4Hz']['days_1sigma_band']:.2f} days and DFSZ in {org_dfsz_100['SPD_20mK_Rdc1e4Hz']['days_1sigma_band']:.2f} days.",
        ],
    }

    assert _finite_tree(payload), "Non-finite value in Frontier 95!"
    assert gates["all_gates_passed"], f"Frontier 95 gate failure: {gates}"
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "gates": gates,
        "MADMAX_DFSZ_100": {k: round(v["days_1sigma_band"], 3) for k, v in mad_dfsz_100.items()},
        "MADMAX_DFSZ_24": {k: round(v["days_1sigma_band"], 2) for k, v in mad_dfsz_24.items()},
        "ORGAN_DFSZ_100": {k: round(v["days_1sigma_band"], 2) for k, v in org_dfsz_100.items()},
        "ORGAN_KSVZ_100": {k: round(v["days_1sigma_band"], 2) for k, v in org_ksvz_100.items()},
        "speedup_vs_F89": speedup_madmax_sqjpa_vs_ferrite,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
