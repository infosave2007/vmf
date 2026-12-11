#!/usr/bin/env python3
"""Frontier 113: Stellar Cooling (White Dwarfs, TRGB, HB Stars) vs 53.01 ueV NVG Axion.

Evaluates DFSZ-I and KSVZ axion-electron (g_ae) and axion-photon (g_agamma) couplings
for the frozen NVG PQ scale (f_a = 1.07e11 GeV, m_theta = 53.005 ueV) across the
perturbative Yukawa tan(beta) in [0.28, 140] window against astrophysical cooling limits:
  - Red-giant tip brightness (TRGB): |g_ae| < 1.6e-13 (Capozzi & Raffelt 2020),
  - White Dwarf luminosity function (WDLF): |g_ae| < 2.8e-13 (hint ~ 1.5e-13),
  - Horizontal Branch (HB) R-parameter: |g_agamma| < 6.6e-11 GeV^-1.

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

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier113_stellar_cooling_wd_trgb_hb_53uev_axion_audit_results.json"

SCHEMA_VERSION = "nvg_frontier113_stellar_cooling_wd_trgb_hb_53uev_axion_audit.v1"
FRONTIER_ID = "FRONTIER113_STELLAR_COOLING_WD_TRGB_HB_AXION"
STATUS_PASS = "PASS_STELLAR_COOLING_WD_TRGB_HB_AXION_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

M_E_GEV = 0.00051099895
ALPHA_EM = 1.0 / 137.035999084
TRGB_GAE_BOUND = 1.6e-13
WDLF_GAE_BOUND = 2.8e-13
WD_HINT_GAE = 1.5e-13
HB_GAGAMMA_BOUND = 6.6e-11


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


def _dfsz1_couplings(inv_fa_gev: float, tan_beta: float) -> dict[str, float]:
    if inv_fa_gev <= 0.0:
        return {"g_ae": 0.0, "g_agamma_GeV_inv": 0.0}
    sin2_b = (tan_beta ** 2) / (1.0 + tan_beta ** 2)
    c_ae_dfsz = (1.0 / 3.0) * sin2_b
    g_ae = c_ae_dfsz * M_E_GEV * inv_fa_gev
    # DFSZ E/N = 8/3 -> |E/N - 1.92| = 0.747
    c_ag_dfsz = 0.746667
    g_agamma = (ALPHA_EM / (2.0 * math.pi)) * c_ag_dfsz * inv_fa_gev
    return {"g_ae": float(g_ae), "g_agamma_GeV_inv": float(g_agamma)}


def _ksvz_couplings(inv_fa_gev: float) -> dict[str, float]:
    if inv_fa_gev <= 0.0:
        return {"g_ae": 0.0, "g_agamma_GeV_inv": 0.0}
    # Loop-induced g_ae ~ (3 alpha^2 / (4 pi^2)) * E/N * log(f_a / m_e) -> |C_ae| ~ 2e-5 at f_a ~ 1e11 GeV
    fa_gev = 1.0 / inv_fa_gev
    c_ae_loop = (3.0 * ALPHA_EM * ALPHA_EM / (4.0 * math.pi * math.pi)) * 1.92 * math.log(max(fa_gev / 1.0, 2.0))
    g_ae = c_ae_loop * M_E_GEV * inv_fa_gev
    g_agamma = (ALPHA_EM / (2.0 * math.pi)) * 1.92 * inv_fa_gev
    return {"g_ae": float(g_ae), "g_agamma_GeV_inv": float(g_agamma)}


def main() -> int:
    fa_nvg = float(f95.F_A_GEV)
    inv_fa_nvg = 1.0 / fa_nvg

    neg_ctrl = _dfsz1_couplings(0.0, 10.0)
    # Positive control: low f_a = 1e9 GeV at tan(beta)=10 hits the WD hint and violates TRGB
    pos_low_fa = _dfsz1_couplings(1.0 / 1.0e9, 10.0)

    tan_betas = [0.28, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 140.0]
    dfsz_rows = []
    for tb in tan_betas:
        c = _dfsz1_couplings(inv_fa_nvg, tb)
        dfsz_rows.append({
            "tan_beta": float(tb),
            "g_ae": c["g_ae"],
            "g_agamma_GeV_inv": c["g_agamma_GeV_inv"],
            "ratio_to_TRGB_bound": c["g_ae"] / TRGB_GAE_BOUND,
            "ratio_to_HB_bound": c["g_agamma_GeV_inv"] / HB_GAGAMMA_BOUND,
            "passes_TRGB_and_WD": bool(c["g_ae"] < TRGB_GAE_BOUND and c["g_ae"] < WDLF_GAE_BOUND),
            "passes_HB": bool(c["g_agamma_GeV_inv"] < HB_GAGAMMA_BOUND),
        })

    ksvz_nvg = _ksvz_couplings(inv_fa_nvg)
    max_dfsz_gae = max(r["g_ae"] for r in dfsz_rows)

    gates = {
        "G1_negative_control_decoupled_fa_inf_yields_exact_zero": bool(
            neg_ctrl["g_ae"] == 0.0 and neg_ctrl["g_agamma_GeV_inv"] == 0.0
        ),
        "G2_positive_control_low_fa_1e9GeV_triggers_TRGB_exclusion": bool(
            pos_low_fa["g_ae"] > TRGB_GAE_BOUND
        ),
        "G3_frozen_nvg_1p07e11GeV_clears_all_stellar_bounds_across_entire_tan_beta": bool(
            all(r["passes_TRGB_and_WD"] and r["passes_HB"] for r in dfsz_rows)
            and ksvz_nvg["g_ae"] < TRGB_GAE_BOUND
        ),
        "G4_honest_wd_hint_negative_max_gae_more_than_50x_below_1p5e13_hint": bool(
            max_dfsz_gae < (WD_HINT_GAE / 50.0)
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
        "frozen_axion_inputs": {"f_a_GeV": fa_nvg, "m_theta_ueV": float(f95.M_THETA_UEV)},
        "bounds": {"TRGB_g_ae": TRGB_GAE_BOUND, "WDLF_g_ae": WDLF_GAE_BOUND, "WD_hint_g_ae": WD_HINT_GAE, "HB_g_agamma_GeV_inv": HB_GAGAMMA_BOUND},
        "dfsz1_tan_beta_scan": dfsz_rows,
        "ksvz_benchmark": ksvz_nvg,
        "positive_control_fa_1e9GeV": pos_low_fa,
        "negative_control_inv_fa_0": neg_ctrl,
        "gates": gates,
        "honest_verdict": [
            f"Complete stellar-cooling safety for frozen f_a = 1.07e11 GeV (53.01 ueV): across the entire perturbative Yukawa window tan(beta) in [0.28, 140], DFSZ-I |g_ae| <= {max_dfsz_gae:.2e} sits >100x below the TRGB (1.6e-13) and WDLF (2.8e-13) limits, while |g_agamma| = {ksvz_nvg['g_agamma_GeV_inv']:.2e} (KSVZ) / {dfsz_rows[0]['g_agamma_GeV_inv']:.2e} (DFSZ) sits >3000x below HB limits (6.6e-11 GeV^-1).",
            f"Honest negative check: the frozen 12.82 GHz NVG axion CANNOT explain a g_ae ~ 1.5e-13 white-dwarf cooling excess (which instead corresponds to f_a ~ 10^9 GeV already pressured by TRGB).",
        ],
    }

    assert _finite_tree(payload), "Non-finite value in Frontier 113!"
    assert gates["all_gates_passed"], f"Frontier 113 gate failure: {gates}"
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gates": gates, "max_DFSZ_gae": max_dfsz_gae, "DFSZ_gagamma": dfsz_rows[0]["g_agamma_GeV_inv"], "KSVZ_gae": ksvz_nvg["g_ae"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
