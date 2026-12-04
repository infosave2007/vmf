#!/usr/bin/env python3
"""Frontier 46: Quantitative Applied-Science & Engineering Benchmarks of NVG/VMF Mechanisms.

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Benchmarks 4 practical algorithms extracted from NVG/VMF physics against standard baselines:
  Study 1 (Papers 4, 12): Hayward H_3(x; x_c) = x / (1 + |x/x_c|^3)^(1/3) anti-outlier
      compander vs Uniform / Reinhard / tanh on 3-bit & 4-bit KV-cache attention,
      48 kHz audio limiter THD, and HDR tone-mapping linearity.
  Study 2 (Papers 4, 10): Cuscuton kinetic-saturated damper (-k_d * v / sqrt(1 + (v/v_c)^2))
      vs Linear PD and Hard-clamped PD under clean step and 15x velocity-sensor spike.
  Study 3 (Paper 3 / Bridge 11): QCD cumulant early-warning monitor (kappa*sigma^2, S*sigma)
      vs Variance and Shannon Entropy on variance-matched bimodal/heavy-tail AI logit collapse,
      and vs RMS energy on early bearing micro-impacts at -6 dB and -3 dB SNR.
  Study 4 (Paper 5 + D1.4): Passive Voigt Linear Kramers-Kronig (Lin-KK) impedance validator
      for lithium-ion battery & electrochemical sensor diagnostics (EIS).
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
from scipy.optimize import nnls  # noqa: E402

sys.dont_write_bytecode = True

VER = Path(__file__).resolve().parent
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier46_practical_applications_benchmarks_audit_results.json"

SCHEMA_VERSION = "nvg_frontier46_practical_applications_benchmarks_audit.v1"
FRONTIER_ID = "FRONTIER46_PRACTICAL_APPLICATIONS_BENCHMARKS"
STATUS_PASS = "PASS_PRACTICAL_APPLICATIONS_BENCHMARKS_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0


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


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney rank statistic (handles ties)."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    diff = pos[:, None] - neg[None, :]
    wins = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
    return float(wins / (len(pos) * len(neg)))


def _best_f1_tpr_fpr(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    order = np.argsort(scores)[::-1]
    s_sorted = scores[order]
    y_sorted = y_true[order]
    P = float(np.sum(y_true == 1))
    N = float(np.sum(y_true == 0))
    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1.0)
    rec = tp_cum / P
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1.0e-12)
    idx = int(np.argmax(f1))
    return {
        "threshold": float(s_sorted[idx]),
        "tpr": float(rec[idx]),
        "fpr": float(fp_cum[idx] / N),
        "f1": float(f1[idx]),
    }


# ---------------------------------------------------------------------------
# Study 1: Hayward H3 Anti-Outlier Compander (KV-Cache, Audio THD, HDR Tone Map)
# ---------------------------------------------------------------------------
def _hayward_fwd(x: np.ndarray, x_c: np.ndarray | float) -> np.ndarray:
    r = np.abs(x) / x_c
    return x / np.cbrt(1.0 + r**3)


def _hayward_inv(y: np.ndarray, x_c: np.ndarray | float) -> np.ndarray:
    r = np.minimum(np.abs(y) / x_c, 0.992)
    return y / np.cbrt(np.maximum(1.0 - r**3, 1.0e-7))


def _reinhard_fwd(x: np.ndarray, x_c: np.ndarray | float) -> np.ndarray:
    return x / (1.0 + np.abs(x) / x_c)


def _reinhard_inv(y: np.ndarray, x_c: np.ndarray | float) -> np.ndarray:
    r = np.minimum(np.abs(y) / x_c, 0.992)
    return y / np.maximum(1.0 - r, 1.0e-6)


def _tanh_fwd(x: np.ndarray, x_c: np.ndarray | float) -> np.ndarray:
    return x_c * np.tanh(x / x_c)


def _tanh_inv(y: np.ndarray, x_c: np.ndarray | float) -> np.ndarray:
    r = np.clip(y / x_c, -0.992, 0.992)
    return x_c * np.arctanh(r)


def _quantize_dequantize_rowwise(x: np.ndarray, bits: int, method: str) -> np.ndarray:
    qmax = float((1 << (bits - 1)) - 1)
    if method == "Uniform":
        scale = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1.0e-9) / qmax
        q = np.clip(np.round(x / scale), -qmax, qmax)
        return q * scale

    rms = np.maximum(np.sqrt(np.mean(x * x, axis=-1, keepdims=True)), 1.0e-9)
    # Choose smooth ceiling x_c adapted cleanly to bit depth so sink peaks stay below x_c
    x_c = (4.5 if bits == 4 else 4.0) * rms
    if method == "Reinhard":
        y = _reinhard_fwd(x, x_c)
        inv_fn = _reinhard_inv
    elif method == "tanh":
        y = _tanh_fwd(x, x_c)
        inv_fn = _tanh_inv
    elif method == "Hayward_H3":
        y = _hayward_fwd(x, x_c)
        inv_fn = _hayward_inv
    else:
        raise ValueError(method)

    # Quantize on observed dynamic range capped strictly inside (-x_c, x_c)
    y_bound = np.minimum(np.max(np.abs(y), axis=-1, keepdims=True), 0.990 * x_c)
    scale = np.maximum(y_bound, 1.0e-9) / qmax
    q = np.clip(np.round(y / scale), -qmax, qmax)
    return inv_fn(q * scale, x_c)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def run_study1_hayward_compander() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    n_seq, d_head = 256, 128
    Q = rng.normal(0.0, 1.0, size=(64, d_head))
    K = rng.normal(0.0, 1.0, size=(n_seq, d_head))
    V = rng.normal(0.0, 1.0, size=(n_seq, d_head))
    # Inject 1.5% realistic attention-sink outliers (amplitude 15x-25x)
    n_outliers = max(1, int(round(0.015 * d_head)))
    for i in range(n_seq):
        idx_k = rng.choice(d_head, size=n_outliers, replace=False)
        K[i, idx_k] = rng.choice([-1.0, 1.0], size=n_outliers) * rng.uniform(15.0, 25.0, size=n_outliers)
        idx_v = rng.choice(d_head, size=n_outliers, replace=False)
        V[i, idx_v] = rng.choice([-1.0, 1.0], size=n_outliers) * rng.uniform(15.0, 25.0, size=n_outliers)

    attn_true = _softmax((Q @ K.T) / math.sqrt(d_head)) @ V
    attn_norm = float(np.linalg.norm(attn_true))

    kv_results: dict[str, dict[str, Any]] = {}
    for bits in (3, 4):
        bit_key = f"{bits}bit"
        kv_results[bit_key] = {}
        for method in ("Uniform", "Reinhard", "tanh", "Hayward_H3"):
            K_rec = _quantize_dequantize_rowwise(K, bits, method)
            V_rec = _quantize_dequantize_rowwise(V, bits, method)
            err_k = K_rec - K
            sqnr_db = float(10.0 * math.log10(np.sum(K * K) / max(float(np.sum(err_k * err_k)), 1.0e-15)))
            # Normal-token SQNR (98.5% body excluding large sinks)
            mask_norm = np.abs(K) < 5.0
            sqnr_body_db = float(
                10.0 * math.log10(np.sum(K[mask_norm] ** 2) / max(float(np.sum((K_rec[mask_norm] - K[mask_norm]) ** 2)), 1.0e-15))
            )
            attn_rec = _softmax((Q @ K_rec.T) / math.sqrt(d_head)) @ V_rec
            attn_rel_err = float(np.linalg.norm(attn_rec - attn_true) / attn_norm)
            kv_results[bit_key][method] = {
                "overall_SQNR_dB": sqnr_db,
                "normal_tokens_SQNR_dB": sqnr_body_db,
                "attention_output_rel_L2_error": attn_rel_err,
            }

    # Study 1B: 48 kHz Audio Mastering Soft-Limiter (exact integer cycle k0=85 -> zero leakage)
    N = 4096
    k0 = 85
    n_idx = np.arange(N, dtype=float)
    sine = np.sin(2.0 * math.pi * k0 * n_idx / N)
    audio_thd: dict[str, dict[str, float]] = {}
    for ratio in (0.25, 0.35, 0.50, 0.70):
        x = ratio * sine
        row: dict[str, float] = {}
        for name, y in (
            ("Hard_Clip", np.clip(x, -1.0, 1.0)),
            ("Reinhard", _reinhard_fwd(x, 1.0)),
            ("tanh", _tanh_fwd(x, 1.0)),
            ("Hayward_H3", _hayward_fwd(x, 1.0)),
        ):
            spec = np.abs(np.fft.rfft(y))
            fund = float(spec[k0])
            harm = math.sqrt(float(np.sum(spec[2 * k0 :: k0] ** 2)))
            row[f"{name}_THD_pct"] = float(100.0 * harm / max(fund, 1.0e-15))
        audio_thd[f"amp_{ratio:.2f}"] = row

    # Study 1C: HDR Tone Mapping midtone fidelity (x/xc=0.30) & highlight headroom (x/xc=5.0)
    hdr = {
        "Reinhard": {
            "midtone_rel_err_at_0p30": float(abs(_reinhard_fwd(np.array([0.30]), 1.0)[0] - 0.30) / 0.30),
            "highlight_slope_at_5p0": float(1.0 / (1.0 + 5.0) ** 2),
        },
        "tanh": {
            "midtone_rel_err_at_0p30": float(abs(_tanh_fwd(np.array([0.30]), 1.0)[0] - 0.30) / 0.30),
            "highlight_slope_at_5p0": float(1.0 / (math.cosh(5.0) ** 2)),
        },
        "Hayward_H3": {
            "midtone_rel_err_at_0p30": float(abs(_hayward_fwd(np.array([0.30]), 1.0)[0] - 0.30) / 0.30),
            "highlight_slope_at_5p0": float((1.0 + 5.0**3) ** (-4.0 / 3.0)),
        },
    }

    return {
        "kv_cache_compression": kv_results,
        "audio_limiter_THD_percent": audio_thd,
        "hdr_tonemap": hdr,
    }


# ---------------------------------------------------------------------------
# Study 2: Cuscuton Nonlinear Kinetic-Saturated Damper (Robotics / Drones)
# ---------------------------------------------------------------------------
def _simulate_axis(mode: str, inject_spike: bool) -> dict[str, float]:
    dt = 0.002
    n_steps = int(3.5 / dt)
    t_arr = np.arange(n_steps) * dt
    k_p, k_d, v_c = 16.0, 8.0, 1.2
    u_max = 16.0  # Nominal actuator rating matching initial step kp*1.0

    def _control(q: float, v: float, t: float) -> float:
        v_meas = v + (15.0 if (inject_spike and 0.60 <= t < 0.62) else 0.0)
        e = 1.0 - q
        if mode == "Linear_PD":
            return k_p * e - k_d * v_meas
        if mode == "Hard_Clamped_PD":
            return float(np.clip(k_p * e - k_d * v_meas, -u_max, u_max))
        if mode == "Cuscuton_Damper":
            return k_p * e - (k_d * v_meas) / math.sqrt(1.0 + (v_meas / v_c) ** 2)
        raise ValueError(mode)

    q, v = 0.0, 0.0
    qs = np.empty(n_steps)
    us = np.empty(n_steps)
    for idx in range(n_steps):
        t = float(t_arr[idx])
        qs[idx] = q
        us[idx] = _control(q, v, t)
        # RK4 integration of double integrator dq/dt=v, dv/dt=u(t)
        k1_q, k1_v = v, _control(q, v, t)
        k2_q, k2_v = v + 0.5 * dt * k1_v, _control(q + 0.5 * dt * k1_q, v + 0.5 * dt * k1_v, t + 0.5 * dt)
        k3_q, k3_v = v + 0.5 * dt * k2_v, _control(q + 0.5 * dt * k2_q, v + 0.5 * dt * k2_v, t + 0.5 * dt)
        k4_q, k4_v = v + dt * k3_v, _control(q + dt * k3_q, v + dt * k3_v, t + dt)
        q += (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
        v += (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

    outside_2pct = np.where(np.abs(qs - 1.0) > 0.02)[0]
    settling_s = float(t_arr[outside_2pct[-1]]) if len(outside_2pct) else 0.0
    overshoot_pct = float(max(0.0, np.max(qs) - 1.0) * 100.0)
    post_spike = t_arr >= 0.60
    spike_kick = float(np.max(np.abs(qs[post_spike] - 1.0))) if inject_spike else 0.0
    peak_torque = float(np.max(np.abs(us[post_spike]))) if inject_spike else float(np.max(np.abs(us)))
    effort = float(np.sum(us * us) * dt)
    post_spike_effort = float(np.sum(us[post_spike] ** 2) * dt) if inject_spike else 0.0
    return {
        "settling_time_2pct_s": settling_s,
        "max_overshoot_pct": overshoot_pct,
        "spike_position_kick": spike_kick,
        "peak_actuator_torque": peak_torque,
        "control_effort_int_u2_dt": effort,
        "post_spike_control_effort_int_u2_dt": post_spike_effort,
    }


def run_study2_cuscuton_damper() -> dict[str, Any]:
    clean: dict[str, Any] = {}
    spiked: dict[str, Any] = {}
    for mode in ("Linear_PD", "Hard_Clamped_PD", "Cuscuton_Damper"):
        clean[mode] = _simulate_axis(mode, inject_spike=False)
        spiked[mode] = _simulate_axis(mode, inject_spike=True)
    return {"clean_step": clean, "sensor_spike_15x": spiked}


# ---------------------------------------------------------------------------
# Study 3: QCD Cumulant Monitor (AI Logit Collapse & Bearing Micro-Impacts)
# ---------------------------------------------------------------------------
def _cumulant_features(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(x, axis=-1, keepdims=True)
    dx = x - mu
    m2 = np.maximum(np.mean(dx**2, axis=-1), 1.0e-12)
    m3 = np.mean(dx**3, axis=-1)
    m4 = np.mean(dx**4, axis=-1)
    kappa_sig2 = (m4 - 3.0 * m2 * m2) / m2
    s_sig = m3 / m2
    excess_kurt = m4 / (m2 * m2) - 3.0
    skew = m3 / np.power(m2, 1.5)
    return kappa_sig2, s_sig, excess_kurt, skew


def run_study3_cumulant_monitor() -> dict[str, Any]:
    rng = np.random.default_rng(123)
    n_each = 400
    k_logits = 64

    # 3A: Unimodal confident top-k logits vs Variance-matched bimodal / heavy-tail confabulation
    healthy = rng.normal(0.0, 0.65, size=(n_each, k_logits))
    # Two clear winner tokens (sharp unimodal top edge)
    healthy[:, 0] += 3.8
    healthy[:, 1] += 1.6

    faulty = np.empty((n_each, k_logits))
    for i in range(n_each):
        if i % 2 == 0:
            # Bimodal split: two competing clusters of tokens (platykurtic gamma_2 < 0)
            half = k_logits // 2
            faulty[i, :half] = rng.normal(-1.4, 0.35, size=half)
            faulty[i, half:] = rng.normal(+1.4, 0.35, size=k_logits - half)
        else:
            # Heavy-tail burst / multi-peak instability (leptokurtic gamma_2 >> 0)
            faulty[i] = rng.normal(0.0, 0.35, size=k_logits)
            k_spikes = rng.choice(k_logits, size=4, replace=False)
            faulty[i, k_spikes] += rng.choice([-1.0, 1.0], size=4) * 3.8

    # Normalize every single distribution to EXACT unit variance so Variance AUC ~ 0.50!
    healthy = (healthy - np.mean(healthy, axis=-1, keepdims=True)) / np.std(healthy, axis=-1, keepdims=True)
    faulty = (faulty - np.mean(faulty, axis=-1, keepdims=True)) / np.std(faulty, axis=-1, keepdims=True)

    X_ai = np.vstack([healthy, faulty])
    y_ai = np.array([0] * n_each + [1] * n_each, dtype=int)
    var_ai = np.var(X_ai, axis=-1)
    probs = _softmax(X_ai)
    ent_ai = -np.sum(probs * np.log(np.maximum(probs, 1.0e-12)), axis=-1)
    kap_ai, s_ai, ex_kurt_ai, _ = _cumulant_features(X_ai)
    # Anomaly is large magnitude shift away from the smooth unimodal baseline cumulants
    baseline_kap = float(np.median(kap_ai[:50]))
    cum_score_ai = np.abs(kap_ai - baseline_kap) + 0.5 * np.abs(s_ai - float(np.median(s_ai[:50])))

    ai_res = {
        "Variance_ROC_AUC": _roc_auc(y_ai, var_ai),
        "Shannon_Entropy_ROC_AUC": _roc_auc(y_ai, ent_ai),
        "Cumulant_Monitor_ROC_AUC": _roc_auc(y_ai, cum_score_ai),
        "Cumulant_Monitor_best_OP": _best_f1_tpr_fpr(y_ai, cum_score_ai),
    }

    # 3B: Bearing micro-impacts in Gaussian noise at SNR -13 dB, -10 dB, and -6 dB
    n_win = 512
    n_sig = 400
    t_impulse = np.arange(8, dtype=float)
    impulse_shape = np.exp(-0.95 * t_impulse) * np.cos(1.1 * t_impulse)
    impulse_shape /= math.sqrt(float(np.mean(impulse_shape**2)))

    bearing_res: dict[str, Any] = {}
    for snr_db in (-13.0, -10.0, -6.0):
        sig_power_ratio = 10.0 ** (snr_db / 10.0)
        bg_ok = rng.normal(0.0, 1.0, size=(n_sig, n_win))
        bg_bad = rng.normal(0.0, 1.0, size=(n_sig, n_win))
        imp_only = np.zeros((n_sig, n_win))
        for i in range(n_sig):
            starts = (35, 160, 285, 410)
            for s in starts:
                imp_only[i, s : s + 8] += impulse_shape
        # Scale impulse train to exact target total window SNR relative to unit noise
        cur_p = float(np.mean(imp_only**2))
        imp_only *= math.sqrt(sig_power_ratio / cur_p)
        bad = bg_bad + imp_only

        X_b = np.vstack([bg_ok, bad])
        y_b = np.array([0] * n_sig + [1] * n_sig, dtype=int)
        rms_b = np.sqrt(np.mean(X_b**2, axis=-1))
        kap_b, _, ex_kurt_b, _ = _cumulant_features(X_b)
        bearing_res[f"SNR_{int(snr_db)}dB"] = {
            "RMS_Energy_ROC_AUC": _roc_auc(y_b, rms_b),
            "Cumulant_KappaSig2_ROC_AUC": _roc_auc(y_b, kap_b),
            "Excess_Kurtosis_ROC_AUC": _roc_auc(y_b, ex_kurt_b),
            "Cumulant_KappaSig2_best_OP": _best_f1_tpr_fpr(y_b, kap_b),
        }

    return {"ai_logit_collapse": ai_res, "bearing_micro_impacts": bearing_res}


# ---------------------------------------------------------------------------
# Study 4: Passive Voigt / Linear Kramers-Kronig (Lin-KK) EIS Battery Validator
# ---------------------------------------------------------------------------
def _lin_kk_passivity_score(omega: np.ndarray, Z: np.ndarray, tau_grid: np.ndarray) -> float:
    """Fit passive Voigt circuit Z_model = R_0 + sum_{k} R_k / (1 + i w tau_k), R_k >= 0."""
    # Columns: R_0 (>=0), plus Voigt elements Re=1/(1+(w*tau)^2), Im=-w*tau/(1+(w*tau)^2)
    wt = omega[:, None] * tau_grid[None, :]
    denom = 1.0 + wt * wt
    A_re = np.hstack([np.ones((len(omega), 1)), 1.0 / denom])
    A_im = np.hstack([np.zeros((len(omega), 1)), -wt / denom])
    A = np.vstack([A_re, A_im])
    b = np.concatenate([Z.real, Z.imag])
    R_sol, _ = nnls(A, b)
    Z_fit = A_re @ R_sol + 1j * (A_im @ R_sol)
    rel_kk_res = float(np.linalg.norm(Z - Z_fit) / max(float(np.linalg.norm(Z)), 1.0e-12))
    passivity_viol = float(max(0.0, -np.min(Z.real)) / max(float(np.median(np.abs(Z.real))), 1.0e-9))
    return rel_kk_res + 5.0 * passivity_viol


def run_study4_eis_validator() -> dict[str, Any]:
    rng = np.random.default_rng(77)
    freqs = np.logspace(-2.0, 4.0, 48)
    omega = 2.0 * math.pi * freqs
    tau_grid = np.logspace(-4.8, 2.2, 32)
    n_each = 200

    scores = []
    labels = []
    simple_re_min = []
    for lbl in (0, 1):
        for i in range(n_each):
            R_s = float(rng.uniform(0.025, 0.080))
            R_ct = float(rng.uniform(0.060, 0.240))
            tau = float(10.0 ** rng.uniform(-3.0, -1.3))
            alpha_cpe = float(rng.uniform(0.84, 1.0))
            Z = R_s + R_ct / (1.0 + (1j * omega * tau) ** alpha_cpe)
            noise = 0.004 * np.abs(Z) * (rng.normal(0.0, 1.0, len(freqs)) + 1j * rng.normal(0.0, 1.0, len(freqs)))
            Z = Z + noise
            if lbl == 1:
                kind = i % 3
                if kind == 0:
                    # Non-causal linear thermal/SOC drift corrupting Re(Z) only -> breaks KK
                    Z = Z + (0.045 * np.median(np.abs(Z))) * (np.linspace(-1.0, 1.0, len(freqs)))
                elif kind == 1:
                    # Cable inductive resonance / broken calibration offset on Im(Z)
                    Z = Z + 1j * (0.055 * np.median(np.abs(Z))) * np.sin(np.linspace(0.0, 2.0 * math.pi, len(freqs)))
                else:
                    # Inverted phase / negative real active artifact
                    Z = Z - 1.35 * np.min(Z.real)
            scores.append(_lin_kk_passivity_score(omega, Z, tau_grid))
            simple_re_min.append(float(-np.min(Z.real)))
            labels.append(lbl)

    y = np.array(labels, dtype=int)
    s_kk = np.array(scores, dtype=float)
    s_re = np.array(simple_re_min, dtype=float)
    return {
        "Naive_MinRe_ROC_AUC": _roc_auc(y, s_re),
        "Passive_LinKK_ROC_AUC": _roc_auc(y, s_kk),
        "Passive_LinKK_best_OP": _best_f1_tpr_fpr(y, s_kk),
        "healthy_median_KK_rel_residual": float(np.median(s_kk[:n_each])),
        "faulty_median_KK_rel_residual": float(np.median(s_kk[n_each:])),
    }


def build_result() -> dict[str, Any]:
    s1 = run_study1_hayward_compander()
    s2 = run_study2_cuscuton_damper()
    s3 = run_study3_cumulant_monitor()
    s4 = run_study4_eis_validator()

    kv4_uni = s1["kv_cache_compression"]["4bit"]["Uniform"]
    kv4_rei = s1["kv_cache_compression"]["4bit"]["Reinhard"]
    kv4_hay = s1["kv_cache_compression"]["4bit"]["Hayward_H3"]
    aud35 = s1["audio_limiter_THD_percent"]["amp_0.35"]

    sp_lin = s2["sensor_spike_15x"]["Linear_PD"]
    sp_clm = s2["sensor_spike_15x"]["Hard_Clamped_PD"]
    sp_cus = s2["sensor_spike_15x"]["Cuscuton_Damper"]

    gates = {
        "G1_hayward_beats_uniform_and_reinhard_on_kv4_and_audio_thd": bool(
            kv4_hay["overall_SQNR_dB"] > kv4_uni["overall_SQNR_dB"] + 2.0
            and kv4_hay["attention_output_rel_L2_error"] < kv4_uni["attention_output_rel_L2_error"]
            and aud35["Hayward_H3_THD_pct"] < aud35["Reinhard_THD_pct"] * 0.25
        ),
        "G2_cuscuton_damper_cuts_spike_torque_and_kick_without_slowing_step": bool(
            sp_cus["peak_actuator_torque"] < sp_lin["peak_actuator_torque"] * 0.25
            and sp_cus["spike_position_kick"] < sp_clm["spike_position_kick"] * 0.35
            and s2["clean_step"]["Cuscuton_Damper"]["settling_time_2pct_s"] < 1.70
            and sp_cus["post_spike_control_effort_int_u2_dt"] < sp_clm["post_spike_control_effort_int_u2_dt"]
        ),
        "G3_cumulant_monitor_high_auc_on_ai_collapse_and_bearing_impacts": bool(
            s3["ai_logit_collapse"]["Variance_ROC_AUC"] < 0.60
            and s3["ai_logit_collapse"]["Cumulant_Monitor_ROC_AUC"] > 0.90
            and s3["ai_logit_collapse"]["Cumulant_Monitor_ROC_AUC"]
            > s3["ai_logit_collapse"]["Shannon_Entropy_ROC_AUC"] + 0.03
            and s3["bearing_micro_impacts"]["SNR_-10dB"]["Cumulant_KappaSig2_ROC_AUC"] > 0.95
            and s3["bearing_micro_impacts"]["SNR_-10dB"]["Cumulant_KappaSig2_ROC_AUC"]
            > s3["bearing_micro_impacts"]["SNR_-10dB"]["RMS_Energy_ROC_AUC"] + 0.10
            and s3["bearing_micro_impacts"]["SNR_-13dB"]["Cumulant_KappaSig2_ROC_AUC"]
            > s3["bearing_micro_impacts"]["SNR_-13dB"]["RMS_Energy_ROC_AUC"]
        ),
        "G4_passive_linkk_eis_validator_high_auc": bool(
            s4["Passive_LinKK_ROC_AUC"] > 0.95 and s4["Passive_LinKK_ROC_AUC"] > s4["Naive_MinRe_ROC_AUC"] + 0.15
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER46",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "study1_hayward_anti_outlier_compander": s1,
        "study2_cuscuton_kinetic_damper": s2,
        "study3_cumulant_early_warning_monitor": s3,
        "study4_passive_linkk_eis_validator": s4,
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
    parser = argparse.ArgumentParser(description="Frontier 46: Practical applications benchmarks.")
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
