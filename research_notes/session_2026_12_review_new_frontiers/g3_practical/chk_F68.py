"""Reviewer check F68: energy model depends only on bit-widths; any standard 4-bit scheme gives the same 'NVG' savings."""
import sys, json
sys.path.insert(0, "verification")
import nvg_frontier68_ai_datacenter_negawatts_stack_audit as f
up = f.load_upstream_benchmarks()
print("upstream (synthetic, internal) inputs:", {k: round(v,4) for k,v in up.items()})
fp8 = f.compute_inference_decode_energy(weights_bpw=8.0, kv_bits=8.0, dequant_overhead=0.0)[1]
nvg = f.compute_inference_decode_energy(weights_bpw=up["f50_nvg_effective_bpw"], kv_bits=4.0, dequant_overhead=0.06)[1]
std = f.compute_inference_decode_energy(weights_bpw=4.25, kv_bits=4.0, dequant_overhead=0.06)[1]  # generic group-wise INT4 (AWQ/GPTQ g128) + INT4 KV
for name, r in (("FP8", fp8), ("NVG H3+bounce", nvg), ("generic INT4 w4.25/kv4", std)):
    print(f"{name:24s} J/token={r['J_per_token']:.4f} GPUs={r['min_GPUs_80GB']} saved_vs_FP8={1-r['J_per_token']/fp8['J_per_token']:.3f}")
# F46: KV-cache 4-bit SQNR of each compander (H3 is not the best)
f46 = json.load(open("verification/nvg_frontier46_practical_applications_benchmarks_audit_results.json"))
kv4 = f46["study1_hayward_anti_outlier_compander"]["kv_cache_compression"]["4bit"]
print("F46 4-bit KV overall SQNR dB:", {k: round(v["overall_SQNR_dB"],2) for k,v in kv4.items() if isinstance(v, dict) and "overall_SQNR_dB" in v})
# two-window independence assumption
pb = f.compute_cumulant_failure_negawatts(tpr=up["f46_cumulant_tpr"], fpr=up["f46_cumulant_fpr"], rot_save_pct=up["f50_bf16_rotate_left1_mean_pct"], use_two_window=False)
print("single-window (no independence squaring):", {k: round(v,4) if isinstance(v,float) else v for k,v in pb.items()})
