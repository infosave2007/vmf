#!/usr/bin/env python3
"""Frontier 61: Tokamak Magnetic-Island Disruption Warning (kappa*sigma^2) &
Vertical Displacement Event (VDE) / ELM-Spike Suppression via Cuscuton Control.

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Reuses Frontier 46's cumulant monitor and cuscuton kinetic-saturated damper for tokamak
fusion energy safety and pulse-uptime preservation:
  Part A: Deterministic Mirnov coil disruption-precursor ensemble (100 stable H-mode vs
          100 disrupting shots, 100 ms @ 10 kHz) with variance-matched intermittent tearing-
          mode / ELM bursts starting 70 ms before thermal quench (SNR = -6 dB, -3 dB).
          Compares sliding-window cumulant kurtosis (kappa*sigma^2) against RMS energy
          across lead times 50, 35, 20, 10 ms and 5% FPR trigger lead time.
  Part B: Unstable vertical plasma displacement (VDE) ddot(z) - gamma_VDE^2 z = u + d
          (gamma_VDE = 30 s^-1, dt = 0.2 ms, 0.25 s horizon) hit by a 12x Mirnov/flux-loop
          ELM velocity-sensor spike (2 ms) + thermal kick: compares Linear PD, Hard-clamped
          PD, and Cuscuton kinetic-saturated PD (wall displacement, coil effort, impulse).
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

sys.dont_write_bytecode = True

VER = Path(__file__).resolve().parent
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))

import nvg_frontier46_practical_applications_benchmarks_audit as f46  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier61_tokamak_disruption_cuscuton_control_audit_results.json"

SCHEMA_VERSION = "nvg_frontier61_tokamak_disruption_cuscuton_control_audit.v1"
FRONTIER_ID = "FRONTIER61_TOKAMAK_DISRUPTION_CUSCUTON_CONTROL"
STATUS_PASS = "PASS_TOKAMAK_DISRUPTION_CUSCUTON_CONTROL_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0


class Frontier61Error(ValueError):
    """Fail-closed validation error for Frontier 61."""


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
# Part A: Mirnov Magnetic-Island Disruption Precursor (kappa*sigma^2 vs RMS)
# ---------------------------------------------------------------------------


def _run_part_a_disruption_precursor() -> dict[str, Any]:
    rng = np.random.default_rng(20261205)
    n_shots = 100
    fs_hz = 10000.0
    n_samples = 1000  # 100 ms total before TQ at index 1000
    t_ms = np.arange(n_samples) * (1000.0 / fs_hz)

    # Pure Gaussian Mirnov negative control
    neg_g = rng.normal(0.0, 1.0, size=(2 * n_shots, n_samples))
    y_ctrl = np.array([0] * n_shots + [1] * n_shots, dtype=int)
    _, _, ex_ctrl, _ = f46._cumulant_features(neg_g[:, -200:])
    rms_ctrl = np.sqrt(np.mean(neg_g[:, -200:] ** 2, axis=-1))

    # Tearing-mode / ELM burst kernel (2 ms damped magnetic oscillation)
    t_b = np.arange(20, dtype=float)
    burst_shape = np.exp(-0.22 * t_b) * np.cos(0.95 * t_b)
    burst_shape /= math.sqrt(float(np.mean(burst_shape**2)))

    lead_windows_ms = (50, 35, 20, 10)
    win_samples = 200  # 20 ms causal sliding window
    snr_results: dict[str, Any] = {}

    for snr_db in (-6.0, -3.0):
        sig_power = 10.0 ** (snr_db / 10.0)
        bg_stable = rng.normal(0.0, 1.0, size=(n_shots, n_samples))
        # Match total window variance on stable shots so naive RMS sees minimal contrast early on!
        bg_stable *= math.sqrt(1.0 + sig_power * 0.35)
        bg_disrupt = rng.normal(0.0, 1.0, size=(n_shots, n_samples))

        burst_train = np.zeros((n_shots, n_samples))
        for i in range(n_shots):
            # Intermittent micro-islands & ELM precursors grow from t=30 ms (70 ms before TQ) toward t=100 ms
            burst_starts = (320, 440, 560, 680, 770, 845, 915, 965)
            for idx_b, s0 in enumerate(burst_starts):
                amp = 0.65 + 0.14 * idx_b
                burst_train[i, s0 : s0 + 20] += amp * burst_shape
        # Normalize active region [300:] to target SNR
        cur_p = float(np.mean(burst_train[:, 300:] ** 2))
        burst_train *= math.sqrt(sig_power / max(cur_p, 1.0e-15))
        disrupt_sig = bg_disrupt + burst_train

        X_all = np.vstack([bg_stable, disrupt_sig])
        y_all = np.array([0] * n_shots + [1] * n_shots, dtype=int)

        lead_rows: list[dict[str, Any]] = []
        t_lead_kurt_ms = 0.0
        t_lead_rms_ms = 0.0
        for lead_ms in lead_windows_ms:
            end_idx = n_samples - int(lead_ms * fs_hz / 1000.0)
            start_idx = max(0, end_idx - win_samples)
            seg = X_all[:, start_idx:end_idx]
            rms_v = np.sqrt(np.mean(seg**2, axis=-1))
            kap_s2, _, ex_kurt, _ = f46._cumulant_features(seg)
            auc_rms = f46._roc_auc(y_all, rms_v)
            auc_kap = f46._roc_auc(y_all, kap_s2)
            auc_exk = f46._roc_auc(y_all, ex_kurt)

            # TPR at 5% FPR (95th percentile of stable shots)
            thr_kap = float(np.quantile(kap_s2[:n_shots], 0.95))
            thr_rms = float(np.quantile(rms_v[:n_shots], 0.95))
            tpr_kap = float(np.mean(kap_s2[n_shots:] >= thr_kap))
            tpr_rms = float(np.mean(rms_v[n_shots:] >= thr_rms))
            if tpr_kap >= 0.80 and lead_ms > t_lead_kurt_ms:
                t_lead_kurt_ms = float(lead_ms)
            if tpr_rms >= 0.80 and lead_ms > t_lead_rms_ms:
                t_lead_rms_ms = float(lead_ms)

            lead_rows.append(
                {
                    "lead_before_TQ_ms": float(lead_ms),
                    "RMS_ROC_AUC": auc_rms,
                    "KappaSig2_ROC_AUC": auc_kap,
                    "ExcessKurtosis_ROC_AUC": auc_exk,
                    "TPR_at_5pctFPR_RMS": tpr_rms,
                    "TPR_at_5pctFPR_KappaSig2": tpr_kap,
                }
            )

        snr_results[f"SNR_{int(snr_db)}dB"] = {
            "lead_time_scan": lead_rows,
            "early_warning_lead_80pctTPR_ms": {
                "KappaSig2": t_lead_kurt_ms,
                "RMS": t_lead_rms_ms,
            },
        }

    return {
        "negative_control_gaussian_AUC": {
            "ExcessKurtosis": f46._roc_auc(y_ctrl, ex_ctrl),
            "RMS": f46._roc_auc(y_ctrl, rms_ctrl),
        },
        "snr_benchmarks": snr_results,
    }


# ---------------------------------------------------------------------------
# Part B: VDE Stabilization & 12x ELM Spike Rejection (Cuscuton vs Linear/Clamp)
# ---------------------------------------------------------------------------


def _simulate_vde(mode: str, *, inject_disturbance: bool) -> dict[str, float]:
    """Simulate ddot(z) - gamma_VDE^2 * z = u(t) + d(t) over 0.25 s (z in meters)."""
    dt = 0.0002  # 0.2 ms tokamak PCS loop
    n_steps = int(0.25 / dt)
    t_arr = np.arange(n_steps) * dt
    gamma_vde = 30.0  # s^-1 (~33 ms growth time)
    # Closed-loop gains stabilizing ddot(z) - 900 z = -kp z - kd v: need kp > 900
    k_p = 4500.0
    k_d = 120.0
    v_c = 0.35  # m/s cuscuton saturation scale (normal VDE motion < 0.2 m/s, ELM spike ~ 4.5 m/s)
    u_max = 110.0  # m/s^2 PF coil physical acceleration limit

    z = 0.003 if inject_disturbance else 0.0  # 3 mm initial thermal-kick offset (0 for neg control)
    v = 0.02 if inject_disturbance else 0.0

    def ctrl_accel(zc: float, vc: float, t: float) -> tuple[float, float]:
        # 12x velocity sensor glitch during ELM event at t in [0.050, 0.052] s
        spike = 4.5 if (inject_disturbance and 0.050 <= t < 0.052) else 0.0
        v_meas = vc + spike
        if mode == "Linear_PD":
            u_cmd = -k_p * zc - k_d * v_meas
        elif mode == "HardClamp_PD":
            u_cmd = float(np.clip(-k_p * zc - k_d * v_meas, -u_max, u_max))
        elif mode == "Cuscuton_PD":
            u_damp = -(k_d * v_meas) / math.sqrt(1.0 + (v_meas / v_c) ** 2)
            u_cmd = float(np.clip(-k_p * zc + u_damp, -u_max * 1.5, u_max * 1.5))
        else:
            raise Frontier61Error(mode)
        d_force = 6.0 if (inject_disturbance and 0.048 <= t < 0.058) else 0.0
        return u_cmd, d_force

    zs = np.empty(n_steps)
    us = np.empty(n_steps)
    for idx in range(n_steps):
        t = float(t_arr[idx])
        u0, _ = ctrl_accel(z, v, t)
        zs[idx] = z
        us[idx] = u0

        def deriv(zc: float, vc: float, tc: float) -> tuple[float, float]:
            uc, df = ctrl_accel(zc, vc, tc)
            return vc, (gamma_vde**2) * zc + uc + df

        k1_z, k1_v = deriv(z, v, t)
        k2_z, k2_v = deriv(z + 0.5 * dt * k1_z, v + 0.5 * dt * k1_v, t + 0.5 * dt)
        k3_z, k3_v = deriv(z + 0.5 * dt * k2_z, v + 0.5 * dt * k2_v, t + 0.5 * dt)
        k4_z, k4_v = deriv(z + dt * k3_z, v + dt * k3_v, t + dt)
        z += (dt / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
        v += (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

    post_elm = t_arr >= 0.048
    return {
        "max_wall_displacement_mm": float(1000.0 * np.max(np.abs(zs))),
        "post_elm_displacement_mm": float(1000.0 * np.max(np.abs(zs[post_elm]))),
        "peak_coil_effort_m_s2": float(np.max(np.abs(us))),
        "post_elm_coil_energy_int_u2_dt": float(np.sum(us[post_elm] ** 2) * dt),
        "final_z_mm": float(1000.0 * abs(zs[-1])),
    }


def _run_part_b_vde_control() -> dict[str, Any]:
    neg_ctrl = {m: _simulate_vde(m, inject_disturbance=False) for m in ("Linear_PD", "HardClamp_PD", "Cuscuton_PD")}
    active = {m: _simulate_vde(m, inject_disturbance=True) for m in ("Linear_PD", "HardClamp_PD", "Cuscuton_PD")}
    lin = active["Linear_PD"]
    cus = active["Cuscuton_PD"]
    hc = active["HardClamp_PD"]
    return {
        "negative_control_zero_disturbance": neg_ctrl,
        "elm_spike_comparison": active,
        "cuscuton_vs_linear_coil_energy_reduction_x": float(lin["post_elm_coil_energy_int_u2_dt"] / max(cus["post_elm_coil_energy_int_u2_dt"], 1.0e-12)),
        "cuscuton_vs_linear_peak_effort_reduction_x": float(lin["peak_coil_effort_m_s2"] / max(cus["peak_coil_effort_m_s2"], 1.0e-12)),
        "cuscuton_vs_hardclamp_displacement_reduction_x": float(hc["post_elm_displacement_mm"] / max(cus["post_elm_displacement_mm"], 1.0e-12)),
    }


def build_result() -> dict[str, Any]:
    part_a = _run_part_a_disruption_precursor()
    part_b = _run_part_b_vde_control()

    ng = part_a["negative_control_gaussian_AUC"]
    s3 = next(r for r in part_a["snr_benchmarks"]["SNR_-3dB"]["lead_time_scan"] if abs(r["lead_before_TQ_ms"] - 35.0) < 0.1)
    s6 = next(r for r in part_a["snr_benchmarks"]["SNR_-6dB"]["lead_time_scan"] if abs(r["lead_before_TQ_ms"] - 20.0) < 0.1)
    ctrl_zero = max(v["max_wall_displacement_mm"] for v in part_b["negative_control_zero_disturbance"].values())

    gates = {
        "G1_negative_controls_exact": bool(
            0.42 <= ng["ExcessKurtosis"] <= 0.58 and 0.42 <= ng["RMS"] <= 0.58 and ctrl_zero < 1.0e-12
        ),
        "G2_kappasig2_beats_rms_early_disruption_warning": bool(
            s3["KappaSig2_ROC_AUC"] > s3["RMS_ROC_AUC"] + 0.15
            and s6["KappaSig2_ROC_AUC"] > 0.85
        ),
        "G3_cuscuton_cuts_elm_coil_spike_and_wall_excursion": bool(
            part_b["cuscuton_vs_linear_peak_effort_reduction_x"] > 3.0
            and part_b["cuscuton_vs_linear_coil_energy_reduction_x"] > 3.0
            and part_b["elm_spike_comparison"]["Cuscuton_PD"]["final_z_mm"] < 0.5
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER61",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_path": str(SOURCE_PATH),
        "source_sha256": _sha256(SOURCE_PATH),
        "part_a_disruption_precursor": part_a,
        "part_b_vde_elm_cuscuton_control": part_b,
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
    parser = argparse.ArgumentParser(description="Frontier 61: Tokamak disruption precursor & cuscuton VDE control.")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    payload = build_result()
    val = validate_result(payload)
    if args.write:
        args.output.write_text(_canonical_json(payload), encoding="utf-8")
    if args.validate or not args.write:
        print(
            json.dumps(
                {
                    "valid": val["valid"],
                    "errors": val["errors"],
                    "disruption_snr3": payload["part_a_disruption_precursor"]["snr_benchmarks"]["SNR_-3dB"]["early_warning_lead_80pctTPR_ms"],
                    "vde_reduction": {
                        "coil_energy_x": payload["part_b_vde_elm_cuscuton_control"]["cuscuton_vs_linear_coil_energy_reduction_x"],
                        "peak_effort_x": payload["part_b_vde_elm_cuscuton_control"]["cuscuton_vs_linear_peak_effort_reduction_x"],
                        "hc_disp_x": payload["part_b_vde_elm_cuscuton_control"]["cuscuton_vs_hardclamp_displacement_reduction_x"],
                    },
                },
                indent=2,
            )
        )
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
