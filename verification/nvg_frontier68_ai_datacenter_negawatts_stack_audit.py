#!/usr/bin/env python3
"""Frontier 68: AI Datacenter Negawatts Stack Audit (H_3 + bounce + kappa*sigma^2).

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Couples verified empirical gains from Frontier 46 (`Hayward H_3` 4-bit KV cache
compander and `kappa*sigma^2` cumulant early-warning monitor) and Frontier 50
(`bounce` cumulant-routed adaptive quantization and lossless `rotate_left(1)`)
to evaluate annual GWh/yr ("negawatts") saved on hyperscale AI clusters and global
AI infrastructure:
  Part A: Memory-bandwidth roofline model (H100 SXM5 class, Llama-3 70B class,
          contexts 4k / 32k / 128k) comparing BF16, modern FP8, and NVG H_3+bounce.
  Part B: Honest failure-avoidance energy savings (`kappa*sigma^2` 2-window
          confirmation with explicit false-alarm overhead) for training rollbacks,
          lossless checkpoint compression, and degenerate inference loop aborts.
  Part C: Facility (`100 MW_IT`, PUE=1.20) and global (`50 GW_IT`) negawatt, USD/yr,
          tCO2/yr, and avoided 1 GW_e power-plant rollup (with compute-bound prefill
          and dense-training realism).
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
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier68_ai_datacenter_negawatts_stack_audit_results.json"
F46_RESULTS_PATH = VER / "nvg_frontier46_practical_applications_benchmarks_audit_results.json"
F50_RESULTS_PATH = VER / "nvg_frontier50_bounce_compression_rd_and_lossless_audit_results.json"

SCHEMA_VERSION = "nvg_frontier68_ai_datacenter_negawatts_stack_audit.v1"
FRONTIER_ID = "FRONTIER68_AI_DATACENTER_NEGAWATTS_STACK"
STATUS_PASS = "PASS_AI_DATACENTER_NEGAWATTS_STACK_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

HOURS_PER_YEAR = 8760.0
BYTES_PER_GB = 1.0e9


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


def load_upstream_benchmarks() -> dict[str, float]:
    """Read exact verified metrics from Frontier 46 and Frontier 50 result artifacts."""
    f46 = json.loads(F46_RESULTS_PATH.read_text(encoding="utf-8"))
    f50 = json.loads(F50_RESULTS_PATH.read_text(encoding="utf-8"))

    kv4 = f46["study1_hayward_anti_outlier_compander"]["kv_cache_compression"]["4bit"]
    ai_mon = f46["study3_cumulant_early_warning_monitor"]["ai_logit_collapse"]
    bounce_adap = f50["part_b_lossy_upgrades"]["cumulant_adaptive_routing_12layers"]
    rot_list = f50["part_c_lossless_rotate_left1"]

    savings_vs_q5_pct = float(bounce_adap["size_savings_vs_fixed_q5_concat_pct"])
    nvg_effective_bpw = 5.0 * (1.0 - savings_vs_q5_pct / 100.0)
    bf16_rot_mean_pct = sum(float(r["BF16_size_reduction_pct"]) for r in rot_list) / len(rot_list)

    return {
        "f46_kv4_h3_overall_sqnr_db": float(kv4["Hayward_H3"]["overall_SQNR_dB"]),
        "f46_kv4_uniform_overall_sqnr_db": float(kv4["Uniform"]["overall_SQNR_dB"]),
        "f46_kv4_h3_sqnr_gain_db": float(kv4["Hayward_H3"]["overall_SQNR_dB"]) - float(kv4["Uniform"]["overall_SQNR_dB"]),
        "f46_cumulant_auc": float(ai_mon["Cumulant_Monitor_ROC_AUC"]),
        "f46_cumulant_tpr": float(ai_mon["Cumulant_Monitor_best_OP"]["tpr"]),
        "f46_cumulant_fpr": float(ai_mon["Cumulant_Monitor_best_OP"]["fpr"]),
        "f50_adaptive_savings_vs_q5_pct": savings_vs_q5_pct,
        "f50_nvg_effective_bpw": nvg_effective_bpw,
        "f50_outlier_split_mse_gain": float(f50["part_b_lossy_upgrades"]["outlier_split_heavy_q4"]["mse_improvement_factor"]),
        "f50_bf16_rotate_left1_mean_pct": bf16_rot_mean_pct,
    }


def _min_tp_gpus(hbm_gb: float, usable_gb_per_gpu: float = 72.0) -> int:
    for n in (1, 2, 4, 8, 16, 32, 64):
        if hbm_gb <= n * usable_gb_per_gpu:
            return n
    return 64


def compute_inference_decode_energy(
    *,
    weights_bpw: float,
    kv_bits: float,
    dequant_overhead: float,
    context_lengths: tuple[int, ...] = (4096, 32768, 131072),
    batch_size: int = 16,
    model_params: float = 70.0e9,
    n_layers: int = 80,
    n_kv_heads: int = 8,
    d_head: int = 128,
    gpu_tdp_w: float = 700.0,
    eff_bw_gb_s: float = 2680.0,
) -> list[dict[str, Any]]:
    """Memory-bandwidth roofline decode step energy on H100 SXM5 class GPUs."""
    weights_gb = model_params * (weights_bpw / 8.0) / BYTES_PER_GB
    kv_bytes_per_tok = n_layers * 2.0 * n_kv_heads * d_head * (kv_bits / 8.0)

    rows = []
    for l_ctx in context_lengths:
        kv_gb = (batch_size * l_ctx * kv_bytes_per_tok) / BYTES_PER_GB
        bytes_read_gb = weights_gb + kv_gb
        n_gpus = _min_tp_gpus(bytes_read_gb)
        eff_bytes_gb = bytes_read_gb * (1.0 + dequant_overhead)
        t_step_s = eff_bytes_gb / (n_gpus * eff_bw_gb_s)
        decode_tok_s = batch_size / t_step_s
        power_w = n_gpus * gpu_tdp_w
        j_per_token = power_w / decode_tok_s
        rows.append(
            {
                "context_length": l_ctx,
                "weights_GB": weights_gb,
                "kv_cache_GB": kv_gb,
                "total_HBM_GB": bytes_read_gb,
                "min_GPUs_80GB": n_gpus,
                "effective_read_GB_per_step": eff_bytes_gb,
                "decode_throughput_tok_s": decode_tok_s,
                "J_per_token": j_per_token,
            }
        )
    return rows


def compute_cumulant_failure_negawatts(
    *,
    tpr: float,
    fpr: float,
    rot_save_pct: float,
    use_two_window: bool = True,
    f_waste_train: float = 0.08,
    train_recovery_frac: float = 0.95,
    c_fp_train: float = 0.002,
    f_ckpt_stall: float = 0.04,
    f_loop_inf: float = 0.08,
    inf_tail_avoid_frac: float = 0.80,
    c_fp_inf: float = 0.25,
) -> dict[str, Any]:
    """Failure-avoidance and checkpoint energy savings from kappa*sigma^2 + rotate_left(1)."""
    eff_tpr = (tpr ** 2) if use_two_window else tpr
    eff_fpr = (fpr ** 2) if use_two_window else fpr

    saved_train_fail = f_waste_train * eff_tpr * train_recovery_frac - (1.0 - f_waste_train) * eff_fpr * c_fp_train
    saved_train_ckpt = f_ckpt_stall * (rot_save_pct / 100.0)
    net_train_saved_frac = saved_train_fail + saved_train_ckpt

    net_inf_loop_saved_frac = f_loop_inf * eff_tpr * inf_tail_avoid_frac - (1.0 - f_loop_inf) * eff_fpr * c_fp_inf

    return {
        "effective_tpr": eff_tpr,
        "effective_fpr": eff_fpr,
        "two_window_confirmation": use_two_window,
        "train_failure_saved_frac": saved_train_fail,
        "train_checkpoint_io_saved_frac": saved_train_ckpt,
        "net_training_energy_saved_frac": net_train_saved_frac,
        "net_inference_loop_saved_frac": net_inf_loop_saved_frac,
    }


def compute_cluster_and_global_negawatts(
    *,
    decode_save_frac: float,
    net_inf_loop_saved_frac: float,
    net_train_saved_frac: float,
    decode_share_of_inference: float = 0.75,
    inference_share_of_cluster: float = 0.70,
    pue: float = 1.20,
    usd_per_mwh: float = 80.0,
    tco2_per_mwh: float = 0.40,
    campus_it_mw: float = 100.0,
    global_it_gw: float = 50.0,
) -> dict[str, Any]:
    """Compute campus (100 MW_IT) and global (50 GW_IT) GWh/yr, negawatts, USD, CO2 savings."""
    # Inference compression only helps memory-bound decode, not compute-bound prefill (0% saved)
    inf_comp_frac = decode_share_of_inference * decode_save_frac
    # Combine orthogonal loop abort savings on remaining inference energy without double-counting
    net_inf_saved_frac = 1.0 - (1.0 - inf_comp_frac) * (1.0 - net_inf_loop_saved_frac)

    train_share = 1.0 - inference_share_of_cluster
    cluster_saved_frac = inference_share_of_cluster * net_inf_saved_frac + train_share * net_train_saved_frac

    # 100 MW_IT hyperscale AI campus
    campus_grid_mw = campus_it_mw * pue
    campus_grid_gwh_yr = (campus_grid_mw * HOURS_PER_YEAR) / 1000.0
    campus_gwh_saved_yr = campus_grid_gwh_yr * cluster_saved_frac
    campus_negawatts_mw = campus_grid_mw * cluster_saved_frac
    campus_usd_m_saved_yr = (campus_gwh_saved_yr * 1000.0 * usd_per_mwh) / 1.0e6
    campus_ktco2_saved_yr = campus_gwh_saved_yr * tco2_per_mwh

    # 50 GW_IT global AI fleet (1 GW_e baseload plant @ 85% CF = 7.446 TWh/yr)
    global_grid_gw = global_it_gw * pue
    global_grid_twh_yr = global_grid_gw * HOURS_PER_YEAR / 1000.0
    global_twh_saved_yr = global_grid_twh_yr * cluster_saved_frac
    global_negawatts_gw = global_grid_gw * cluster_saved_frac
    global_usd_b_saved_yr = global_twh_saved_yr * 1.0e6 * usd_per_mwh / 1.0e9
    global_mtco2_saved_yr = global_twh_saved_yr * tco2_per_mwh
    baseload_1gwe_plants_avoided = global_twh_saved_yr / (0.85 * 8.760)

    return {
        "decode_share_of_inference": decode_share_of_inference,
        "inference_share_of_cluster": inference_share_of_cluster,
        "inference_compression_saved_frac": inf_comp_frac,
        "inference_total_saved_frac": net_inf_saved_frac,
        "training_total_saved_frac": net_train_saved_frac,
        "cluster_total_saved_frac": cluster_saved_frac,
        "campus_100MW_IT": {
            "grid_power_MW": campus_grid_mw,
            "baseline_GWh_per_yr": campus_grid_gwh_yr,
            "GWh_saved_per_yr": campus_gwh_saved_yr,
            "negawatts_avg_MW": campus_negawatts_mw,
            "USD_M_saved_per_yr": campus_usd_m_saved_yr,
            "ktCO2_saved_per_yr": campus_ktco2_saved_yr,
        },
        "global_50GW_IT": {
            "grid_power_GW": global_grid_gw,
            "baseline_TWh_per_yr": global_grid_twh_yr,
            "TWh_saved_per_yr": global_twh_saved_yr,
            "negawatts_avg_GW": global_negawatts_gw,
            "USD_B_saved_per_yr": global_usd_b_saved_yr,
            "MtCO2_saved_per_yr": global_mtco2_saved_yr,
            "equivalent_1GWe_plants_avoided": baseload_1gwe_plants_avoided,
        },
    }


def build_result() -> dict[str, Any]:
    up = load_upstream_benchmarks()

    bf16_rows = compute_inference_decode_energy(weights_bpw=16.0, kv_bits=16.0, dequant_overhead=0.0)
    fp8_rows = compute_inference_decode_energy(weights_bpw=8.0, kv_bits=8.0, dequant_overhead=0.0)
    nvg_rows = compute_inference_decode_energy(
        weights_bpw=up["f50_nvg_effective_bpw"], kv_bits=4.0, dequant_overhead=0.06
    )

    decode_comparison = []
    for r_bf, r_fp8, r_nvg in zip(bf16_rows, fp8_rows, nvg_rows):
        save_vs_bf16 = 1.0 - (r_nvg["J_per_token"] / r_bf["J_per_token"])
        save_vs_fp8 = 1.0 - (r_nvg["J_per_token"] / r_fp8["J_per_token"])
        decode_comparison.append(
            {
                "context_length": r_nvg["context_length"],
                "BF16": r_bf,
                "FP8_modern": r_fp8,
                "NVG_H3_bounce": r_nvg,
                "decode_energy_saved_vs_BF16": save_vs_bf16,
                "decode_energy_saved_vs_FP8": save_vs_fp8,
                "GPU_count_reduction_vs_BF16": r_bf["min_GPUs_80GB"] / r_nvg["min_GPUs_80GB"],
                "GPU_count_reduction_vs_FP8": r_fp8["min_GPUs_80GB"] / r_nvg["min_GPUs_80GB"],
            }
        )

    part_b = compute_cumulant_failure_negawatts(
        tpr=up["f46_cumulant_tpr"],
        fpr=up["f46_cumulant_fpr"],
        rot_save_pct=up["f50_bf16_rotate_left1_mean_pct"],
        use_two_window=True,
    )

    # Nominal benchmark uses the mid 32k context point
    ctx32k = decode_comparison[1]
    rollup_vs_fp8_32k = compute_cluster_and_global_negawatts(
        decode_save_frac=ctx32k["decode_energy_saved_vs_FP8"],
        net_inf_loop_saved_frac=part_b["net_inference_loop_saved_frac"],
        net_train_saved_frac=part_b["net_training_energy_saved_frac"],
    )
    rollup_vs_bf16_32k = compute_cluster_and_global_negawatts(
        decode_save_frac=ctx32k["decode_energy_saved_vs_BF16"],
        net_inf_loop_saved_frac=part_b["net_inference_loop_saved_frac"],
        net_train_saved_frac=part_b["net_training_energy_saved_frac"],
    )
    rollup_vs_fp8_128k = compute_cluster_and_global_negawatts(
        decode_save_frac=decode_comparison[2]["decode_energy_saved_vs_FP8"],
        net_inf_loop_saved_frac=part_b["net_inference_loop_saved_frac"],
        net_train_saved_frac=part_b["net_training_energy_saved_frac"],
    )

    # Negative controls
    neg_no_comp = compute_inference_decode_energy(weights_bpw=16.0, kv_bits=16.0, dequant_overhead=0.0)
    neg_save_zero = 1.0 - (neg_no_comp[1]["J_per_token"] / bf16_rows[1]["J_per_token"])
    neg_fail_zero = compute_cumulant_failure_negawatts(
        tpr=0.0, fpr=0.0, rot_save_pct=0.0, use_two_window=True
    )
    neg_rollup_zero = compute_cluster_and_global_negawatts(
        decode_save_frac=neg_save_zero,
        net_inf_loop_saved_frac=neg_fail_zero["net_inference_loop_saved_frac"],
        net_train_saved_frac=neg_fail_zero["net_training_energy_saved_frac"],
    )
    neg_prefill_only = compute_cluster_and_global_negawatts(
        decode_save_frac=ctx32k["decode_energy_saved_vs_FP8"],
        net_inf_loop_saved_frac=0.0,
        net_train_saved_frac=0.0,
        decode_share_of_inference=0.0,
    )
    neg_false_alarm_dom = compute_cumulant_failure_negawatts(
        tpr=up["f46_cumulant_tpr"],
        fpr=1.0,
        rot_save_pct=0.0,
        use_two_window=False,
        c_fp_inf=0.5,
    )

    gates = {
        "negative_controls_fail_closed": (
            neg_save_zero == 0.0
            and neg_rollup_zero["campus_100MW_IT"]["GWh_saved_per_yr"] == 0.0
            and neg_prefill_only["inference_compression_saved_frac"] == 0.0
            and neg_false_alarm_dom["net_inference_loop_saved_frac"] < 0.0
        ),
        "decode_beats_bf16_and_fp8": (
            ctx32k["decode_energy_saved_vs_BF16"] > 0.65
            and ctx32k["decode_energy_saved_vs_FP8"] > 0.35
            and ctx32k["GPU_count_reduction_vs_FP8"] >= 2.0
        ),
        "failure_monitor_net_positive_with_fp_penalty": (
            part_b["net_training_energy_saved_frac"] > 0.05
            and part_b["net_inference_loop_saved_frac"] > 0.03
        ),
        "campus_100mw_saves_over_250_gwh_vs_fp8": (
            rollup_vs_fp8_32k["campus_100MW_IT"]["GWh_saved_per_yr"] > 250.0
            and rollup_vs_bf16_32k["campus_100MW_IT"]["GWh_saved_per_yr"] > 400.0
        ),
        "global_50gw_avoids_over_15_power_plants_vs_fp8": (
            rollup_vs_fp8_32k["global_50GW_IT"]["TWh_saved_per_yr"] > 120.0
            and rollup_vs_fp8_32k["global_50GW_IT"]["equivalent_1GWe_plants_avoided"] > 15.0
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
        "upstream_benchmarks_f46_f50": up,
        "negative_controls": {
            "no_compression_decode_saved": neg_save_zero,
            "zero_stack_campus_GWh_saved": neg_rollup_zero["campus_100MW_IT"]["GWh_saved_per_yr"],
            "prefill_only_inf_compression_saved": neg_prefill_only["inference_compression_saved_frac"],
            "fpr_1_false_alarm_dominated_inf_loop": neg_false_alarm_dom["net_inference_loop_saved_frac"],
        },
        "part_a_inference_decode_roofline": decode_comparison,
        "part_b_cumulant_failure_negawatts": part_b,
        "part_c_cluster_and_global_rollup": {
            "incremental_vs_FP8_32k": rollup_vs_fp8_32k,
            "vs_BF16_32k": rollup_vs_bf16_32k,
            "incremental_vs_FP8_128k": rollup_vs_fp8_128k,
        },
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
    parser = argparse.ArgumentParser(description="Frontier 68: AI datacenter negawatts stack (H_3 + bounce + kappa*sigma^2).")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    payload = build_result()
    val = validate_result(payload)
    if args.write:
        args.output.write_text(_canonical_json(payload), encoding="utf-8")
    if args.validate or not args.write:
        fp8_32k = payload["part_c_cluster_and_global_rollup"]["incremental_vs_FP8_32k"]
        bf16_32k = payload["part_c_cluster_and_global_rollup"]["vs_BF16_32k"]
        print(
            json.dumps(
                {
                    "valid": val["valid"],
                    "errors": val["errors"],
                    "nvg_effective_bpw": round(payload["upstream_benchmarks_f46_f50"]["f50_nvg_effective_bpw"], 3),
                    "decode_32k_saved_vs_FP8_pct": round(100.0 * payload["part_a_inference_decode_roofline"][1]["decode_energy_saved_vs_FP8"], 2),
                    "decode_32k_saved_vs_BF16_pct": round(100.0 * payload["part_a_inference_decode_roofline"][1]["decode_energy_saved_vs_BF16"], 2),
                    "campus_100MW_GWh_saved_vs_FP8": round(fp8_32k["campus_100MW_IT"]["GWh_saved_per_yr"], 1),
                    "campus_100MW_GWh_saved_vs_BF16": round(bf16_32k["campus_100MW_IT"]["GWh_saved_per_yr"], 1),
                    "global_50GW_TWh_saved_vs_FP8": round(fp8_32k["global_50GW_IT"]["TWh_saved_per_yr"], 1),
                    "global_1GWe_plants_avoided_vs_FP8": round(fp8_32k["global_50GW_IT"]["equivalent_1GWe_plants_avoided"], 1),
                },
                indent=2,
            )
        )
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
