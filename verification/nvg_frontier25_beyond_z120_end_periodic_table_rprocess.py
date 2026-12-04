#!/usr/bin/env python3
"""Frontier 25: Beyond Z = 120 — End of the Periodic Table (Z = 120..126),
Calibrated Z = 122 & 124 Synthesis Cross Sections, and BNS Merger r-Process Fission Cutoff.

Zero-refit (k_fin_nuc = 0), SPEC-v2 zero-evidence forward consequence of frozen
NVG-Bridge8 / Frontier-10 deformed Strutinsky-Nilsson fission barriers B_f(Z, N)
and Frontier-20 calibrated DNS quasi-fission normalization P_CN_ref:

1. Superheavy decay & survival map beyond Z = 120 (Z = 120, 122, 124, 126; N = 180..192):
   B_f, Q_alpha, log10(T_alpha/s), log10(T_SF/s), dominant decay mode, and exact
   IUPAC/IUPAP atomic-formation survival cutoff (T_1/2 >= 1e-14 s), plus transparent
   hypothetical Z = 126 closure sensitivity bracket.
2. Calibrated 2n/3n/4n fusion-evaporation cross sections (fb / ab) for:
   - Z = 120 benchmark: 50Ti + 249Cf -> 299(120)*
   - Z = 122: 54Cr + 249Cf -> 303(122)* and 54Cr + 252Cf -> 306(122)*
   - Z = 124: 58Fe + 249Cf -> 307(124)* and 58Fe + 252Cf -> 310(124)*
3. BNS-merger r-process fission-cycling cutoff along N = 184 (Z = 90..108):
   computes B_f - S_n and log10(T_SF/s) to locate the exact natural r-process wall
   and test whether GW170817-like mergers (Frontier 18) can reach Z = 120.
4. Independent liquid-drop negative control (shell correction OFF) for Z = 122, 124.

SPEC-v2 fail-closed audit: evidence_weight = 0.0, observed_likelihood = None.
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

for _blas_var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nvg_frontier10_deformed_superheavy_fission as f10  # noqa: E402
import nvg_frontier20_z120_synthesis_cross_sections as f20  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
F20_RESULTS_PATH = HERE / "nvg_frontier20_z120_synthesis_cross_sections_results.json"
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier25_beyond_z120_end_periodic_table_rprocess_results.json"

SCHEMA_VERSION = "nvg_frontier25_beyond_z120_end_periodic_table_rprocess.v1"
FRONTIER_ID = "FRONTIER25_BEYOND_Z120_PERIODIC_TABLE_AND_RPROCESS_CUTOFF"
STATUS_PASS = "PASS_BEYOND_Z120_AND_RPROCESS_CUTOFF_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

DELTA_M_ALPHA_MEV = 2.42491565  # AME2020 4He mass excess
IUPAC_EXISTENCE_LOG10_S = -14.0  # 10^-14 s electron-cloud chemistry threshold


class Frontier25Error(ValueError):
    """Fail-closed error in Frontier 25."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, Mapping):
        return all(_finite_tree(k) and _finite_tree(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_finite_tree(v) for v in obj)
    return False


def _total_log10_half_life(log10_ta: float, log10_tsf: float) -> tuple[float, str]:
    """Combine partial decay rates 1/T_1/2 = 1/T_alpha + 1/T_SF cleanly in log space."""
    if log10_ta <= log10_tsf:
        tot = log10_ta - math.log10(1.0 + 10.0 ** max(-80.0, log10_ta - log10_tsf))
        mode = "alpha"
    else:
        tot = log10_tsf - math.log10(1.0 + 10.0 ** max(-80.0, log10_tsf - log10_ta))
        mode = "spontaneous_fission"
    return float(tot), mode


def _eval_isotope(Z: int, N: int) -> dict[str, Any]:
    pes = f10.compute_pes(Z, N)
    m_p = f20._mass_excess_she(Z, N)
    m_d = f20._mass_excess_she(Z - 2, N - 2)
    q_alpha = float(m_p - m_d - DELTA_M_ALPHA_MEV)
    log10_ta = float(f10._viola_seaborg_log10_t_alpha(Z, q_alpha))
    log10_tsf = float(pes["log10_T_SF_s"])
    log10_tot, mode = _total_log10_half_life(log10_ta, log10_tsf)
    return {
        "Z": int(Z),
        "N": int(N),
        "A": int(Z + N),
        "beta2_gs": float(pes["beta2_gs"]),
        "B_f_MeV": float(pes["B_f_MeV"]),
        "Q_alpha_MeV": q_alpha,
        "log10_T_alpha_s": log10_ta,
        "log10_T_SF_s": log10_tsf,
        "log10_T_half_s": log10_tot,
        "dominant_decay_mode": mode,
        "survives_IUPAC_1e_14s": bool(log10_tot >= IUPAC_EXISTENCE_LOG10_S),
        "is_alpha_chain_observable_gt_1ms": bool(log10_tot >= -3.0),
    }


def build_result() -> dict[str, Any]:
    f20_raw = json.loads(F20_RESULTS_PATH.read_text(encoding="utf-8"))
    p_cn_ref = float(f20_raw["calibrated_quasifission_norm_P_CN_ref"])
    f20_ti_249_peak = next(
        float(r["peak_sigma_opt_fb"])
        for r in f20_raw["z120_ranked_synthesis_reactions"]
        if r["reaction"] == "50Ti + 249Cf -> 299(120)*"
    )

    # 1. Superheavy Island Map Z = 120, 122, 124, 126, 128, 130 across N = 178..194
    beyond_map = []
    for Z in (120, 122, 124, 126, 128, 130):
        isotopes = [_eval_isotope(Z, N) for N in (178, 180, 182, 184, 186, 188, 190, 192, 194)]
        best = max(isotopes, key=lambda r: r["log10_T_half_s"])
        beyond_map.append({
            "Z": int(Z),
            "longest_lived_isotope": best,
            "any_IUPAC_1e_14s_survivor": bool(any(r["survives_IUPAC_1e_14s"] for r in isotopes)),
            "any_us_separator_survivor_gt_1us": bool(any(r["log10_T_half_s"] >= -6.0 for r in isotopes)),
            "any_ms_separator_survivor_gt_1ms": bool(any(r["is_alpha_chain_observable_gt_1ms"] for r in isotopes)),
            "isotopes": isotopes,
        })

    # Transparent shell-model sensitivity bracket at hypothetical spherical closure Z = 126, N = 184:
    # Frozen Bridge-8 closes at Z=114, 120; evaluate hypothetical -3.5 MeV spherical shell at Z=126
    z126_frozen = _eval_isotope(126, 184)
    z126_hyp_magic_bf = z126_frozen["B_f_MeV"] + 3.5  # additional spherical shell stabilization at beta2=0
    # Approximate WKB log10 T_SF boost from raising B_f by 3.5 MeV across barrier width ~0.5:
    z126_hyp_tsf_log10 = z126_frozen["log10_T_SF_s"] + 2.0 * (3.5 / max(0.2, z126_frozen["B_f_MeV"])) * 10.0

    # 2. Calibrated Fusion-Evaporation Synthesis Cross Sections for Z = 120, 122, 124
    r_z120_ti249 = f20._reaction_excitation_curve("50Ti", 22, 50, "249Cf", 98, 249, p_cn_norm=p_cn_ref, use_shell_bf=True)
    r_z122_cr249 = f20._reaction_excitation_curve("54Cr", 24, 54, "249Cf", 98, 249, p_cn_norm=p_cn_ref, use_shell_bf=True)
    r_z122_cr252 = f20._reaction_excitation_curve("54Cr", 24, 54, "252Cf", 98, 252, p_cn_norm=p_cn_ref, use_shell_bf=True)
    r_z124_fe249 = f20._reaction_excitation_curve("58Fe", 26, 58, "249Cf", 98, 249, p_cn_norm=p_cn_ref, use_shell_bf=True)
    r_z124_fe252 = f20._reaction_excitation_curve("58Fe", 26, 58, "252Cf", 98, 252, p_cn_norm=p_cn_ref, use_shell_bf=True)
    # Negative controls: turn off Strutinsky shell stabilization (pure liquid drop)
    r_z122_ldm_ctrl = f20._reaction_excitation_curve("54Cr", 24, 54, "249Cf", 98, 249, p_cn_norm=p_cn_ref, use_shell_bf=False)
    r_z124_ldm_ctrl = f20._reaction_excitation_curve("58Fe", 26, 58, "249Cf", 98, 249, p_cn_norm=p_cn_ref, use_shell_bf=False)

    reactions_summary = []
    for res in (r_z120_ti249, r_z122_cr249, r_z122_cr252, r_z124_fe249, r_z124_fe252):
        pk_fb = float(res["peak_sigma_opt_fb"])
        reactions_summary.append({
            "reaction": res["reaction"],
            "Z_CN": res["Z_CN"],
            "A_CN": res["A_CN"],
            "optimal_channel": res["optimal_channel"],
            "optimal_E_star_MeV": res["optimal_E_star_MeV"],
            "optimal_E_lab_MeV": res["optimal_E_lab_MeV"],
            "z_eff": res["z_eff"],
            "peak_sigma_opt_fb": pk_fb,
            "peak_sigma_opt_ab": float(pk_fb * 1000.0),
            "peak_sigma_3n_fb": float(res["peak_sigma_3n_fb"]),
            "peak_sigma_4n_fb": float(res["peak_sigma_4n_fb"]),
            "days_per_event_6pmuA": float(res["days_per_event_6pmuA_SHE_upgrade"]),
            "years_per_event_6pmuA": float(res["days_per_event_6pmuA_SHE_upgrade"] / 365.25),
        })

    # 3. BNS-Merger r-Process Fission-Cycling Cutoff Along N = 184 (Z = 90..120, even Z)
    # Use neutron-induced fission condition Bf(Z, 184) > S_n(Z, 184) plus Sierk LDM comparison
    rprocess_n184 = []
    for z_val in range(90, 122, 2):
        pes = f10.compute_pes(z_val, 184)
        bf = float(pes["B_f_MeV"])
        sn = float(f20._sn_mev(z_val, 184))
        margin = bf - sn
        rprocess_n184.append({
            "Z": int(z_val),
            "N": 184,
            "A": int(z_val + 184),
            "B_f_MeV": bf,
            "S_n_MeV": sn,
            "Bf_minus_Sn_MeV": float(margin),
            "log10_T_SF_s": float(pes["log10_T_SF_s"]),
            "neutron_induced_fission_blocked": bool(margin > 0.0 and pes["log10_T_SF_s"] > 0.0),
        })
    fission_open = [r["Z"] for r in rprocess_n184 if not r["neutron_induced_fission_blocked"]]
    fission_wall_z = int(min(fission_open)) if fission_open else 120

    ldm_collapse_decades_z122 = math.log10(
        max(1.0, r_z122_cr249["peak_sigma_opt_fb"] / max(1.0e-30, r_z122_ldm_ctrl["peak_sigma_opt_fb"]))
    )
    ldm_collapse_decades_z124 = math.log10(
        max(1.0, r_z124_fe249["peak_sigma_opt_fb"] / max(1.0e-30, r_z124_ldm_ctrl["peak_sigma_opt_fb"]))
    )

    gates = {
        "G1_z120_benchmark_matches_frontier20": bool(
            abs(r_z120_ti249["peak_sigma_opt_fb"] - f20_ti_249_peak) / f20_ti_249_peak < 1.0e-6
        ),
        "G2_coulomb_cliff_z120_gt_z122_gt_z124": bool(
            r_z120_ti249["peak_sigma_opt_fb"] > r_z122_cr249["peak_sigma_opt_fb"] > r_z124_fe249["peak_sigma_opt_fb"] > 0.0
        ),
        "G3_rprocess_fission_wall_located_below_z120": bool(
            92 <= fission_wall_z < 120
            and rprocess_n184[-1]["Bf_minus_Sn_MeV"] < rprocess_n184[0]["Bf_minus_Sn_MeV"]
        ),
        "G4_ldm_negative_control_collapses": bool(
            ldm_collapse_decades_z122 > 1.0
            and r_z124_fe249["peak_sigma_opt_fb"] > r_z124_ldm_ctrl["peak_sigma_opt_fb"]
        ),
    }
    gates["all_gates_passed"] = all(gates.values())
    if not gates["all_gates_passed"]:
        raise Frontier25Error(f"Frontier 25 gate failure: {gates}")

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS,
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "k_fin_nuc": 0,
        "calibrated_P_CN_ref_from_Frontier20": float(p_cn_ref),
        "beyond_z120_stability_map": beyond_map,
        "z126_hypothetical_magic_sensitivity": {
            "Z": 126,
            "N": 184,
            "frozen_Bridge8_B_f_MeV": float(z126_frozen["B_f_MeV"]),
            "frozen_Bridge8_log10_T_SF_s": float(z126_frozen["log10_T_SF_s"]),
            "frozen_Bridge8_log10_T_half_s": float(z126_frozen["log10_T_half_s"]),
            "hypothetical_Z126_closure_B_f_MeV": float(z126_hyp_magic_bf),
            "hypothetical_Z126_closure_log10_T_SF_s_est": float(z126_hyp_tsf_log10),
        },
        "synthesis_coulomb_cliff_Z120_to_Z124": reactions_summary,
        "ldm_negative_controls": {
            "Z122_54Cr_249Cf_LDM_peak_fb": float(r_z122_ldm_ctrl["peak_sigma_opt_fb"]),
            "Z124_58Fe_249Cf_LDM_peak_fb": float(r_z124_ldm_ctrl["peak_sigma_opt_fb"]),
            "Z122_shell_gain_decades": float(ldm_collapse_decades_z122),
            "Z124_shell_gain_decades": float(ldm_collapse_decades_z124),
        },
        "bns_rprocess_n184_fission_cycling": {
            "Z_fission_wall": int(fission_wall_z),
            "can_BNS_rprocess_reach_Z120": False,
            "N184_scan": rprocess_n184,
        },
        "gates": gates,
        "honest_caveats": [
            "Zero empirical evidence weight (evidence_weight = 0.0); zero nuclear refitting (k_fin_nuc = 0).",
            "Frozen NVG-Bridge8 / Frontier-10 deformed Strutinsky-Nilsson map places proton closures at Z = 114 and Z = 120; extrapolating to Z = 124-126 is sensitive to whether an additional Z = 126 closure appears in self-consistent RMF spectra.",
            "Z = 122 (fb/sub-fb) and Z = 124 (ab) quasi-fission rates use the Frontier-20 P_CN(z_eff) law calibrated at 48Ca+249Cf and carry factor ~3-10x entrance-channel systematic uncertainty.",
            "In GW170817-like BNS merger r-process ejecta, fission cycling terminates the buildup along N = 184 well below Z = 120, confirming Z >= 120 elements cannot survive astrophysical r-process timescales naturally.",
        ],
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
    parser = argparse.ArgumentParser(description="Frontier 25: Beyond Z=120 & BNS r-Process Cutoff.")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    payload = build_result()
    val = validate_result(payload)
    if args.write:
        args.output.write_text(_canonical_json(payload), encoding="utf-8")
    if args.validate or not args.write:
        print(json.dumps(val, indent=2))
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
