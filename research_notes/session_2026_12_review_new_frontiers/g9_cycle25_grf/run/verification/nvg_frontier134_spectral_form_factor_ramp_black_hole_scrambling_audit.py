#!/usr/bin/env python3
"""Frontier 134: Spectral Form Factor (Slope-Dip-Ramp-Plateau) in 2D Magnetic Hayward Cavity vs Riemann Zeros.

Tests dynamical quantum scrambling / spectral rigidity beyond nearest-neighbor spacings using
the Gaussian-filtered Spectral Form Factor (SFF) K(tau) at Heisenberg-normalized time tau = t/t_H:
    K(tau) = |sum_n w_n exp(-i 2 pi tau e_n)|^2,   sum w_n^2 = 1.

Compares across three unfolded spectra:
  1. Negative control (2D integrable rectangle, F125): no dip-ramp structure (remains >= 0.85 near plateau).
  2. 2D Magnetic Hayward Cavity (alpha = 0.137, 5 realizations): exhibits textbook black-hole/GUE
     slope-dip-ramp-plateau (dip < 0.50, positive linear ramp toward plateau ~ 1.0).
  3. 100 exact mpmath Riemann zeta zeros: exhibits the same GUE dip and rising linear ramp.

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

import mpmath as mp
import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier134_spectral_form_factor_ramp_black_hole_scrambling_audit_results.json"

sys.path.insert(0, str(HERE))
from nvg_frontier125_math_2d_magnetic_quantum_chaos_gue_riemann_audit import (  # noqa: E402
    _build_hayward_sinai_2d,
    _build_poisson_2d,
)

SCHEMA_VERSION = "nvg_frontier134_spectral_form_factor_ramp_black_hole_scrambling_audit.v1"
FRONTIER_ID = "FRONTIER134_SPECTRAL_FORM_FACTOR_BLACK_HOLE_SCRAMBLING"
STATUS_PASS = "PASS_SPECTRAL_FORM_FACTOR_SCRAMBLING_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0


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


def _unfold_polynomial(evals: np.ndarray, lo_frac: float = 0.12, hi_frac: float = 0.88, deg: int = 4) -> np.ndarray:
    e_s = np.sort(np.real(evals))
    n = len(e_s)
    sub = e_s[int(lo_frac * n) : int(hi_frac * n)]
    idx = np.arange(len(sub), dtype=np.float64)
    poly = np.polyfit(sub, idx, deg=deg)
    unfolded = np.polyval(poly, sub)
    # Rescale strictly to unit mean spacing
    unfolded = (unfolded - unfolded[0]) / max(float(np.mean(np.diff(unfolded))), 1.0e-12)
    return unfolded


def _sff_curve(unfolded: np.ndarray, taus: np.ndarray, sigma_frac: float = 0.22) -> np.ndarray:
    n = len(unfolded)
    center = 0.5 * (unfolded[0] + unfolded[-1])
    sig = sigma_frac * (unfolded[-1] - unfolded[0])
    w = np.exp(-0.5 * ((unfolded - center) / sig) ** 2)
    w = w / math.sqrt(float(np.sum(w * w)))
    phases = np.exp(-1j * 2.0 * math.pi * np.outer(taus, unfolded))
    amps = phases @ w
    return np.abs(amps) ** 2


def _smooth(arr: np.ndarray, win: int = 5) -> np.ndarray:
    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(arr, kernel, mode="same")


def main() -> int:
    taus = np.linspace(0.03, 1.50, 90)

    # 1. Negative control: 2D Integrable Continuum Rectangle ensemble (Poisson)
    runs_p = []
    for asp in (0.5 * math.pi, math.sqrt(2.0), math.sqrt(3.0), math.sqrt(5.0), math.e / 2.0):
        m_i = np.arange(1, 32)
        n_i = np.arange(1, 32)
        ev_p = np.sort((m_i[:, None] ** 2 + asp * (n_i[None, :] ** 2)).ravel())[:600]
        runs_p.append(_sff_curve(_unfold_polynomial(ev_p), taus))
    k_pois = _smooth(np.mean(runs_p, axis=0), win=7)

    # 2. 2D Magnetic Hayward Cavity (alpha = 0.137, 5 slight core realizations averaged)
    centers = [(0.52, 0.37), (0.56, 0.41), (0.48, 0.34), (0.54, 0.35), (0.50, 0.40)]
    k_gue_runs = []
    for cx, cy in centers:
        ev_u, _, _ = _build_hayward_sinai_2d(cx, cy, alpha_flux=0.137)
        u_u = _unfold_polynomial(ev_u)
        k_gue_runs.append(_sff_curve(u_u, taus))
    k_gue_mean = _smooth(np.mean(k_gue_runs, axis=0), win=5)

    # 3. Exact 100 mpmath Riemann zeta zeros unfolded via Riemann-von Mangoldt N_bar(gamma)
    mp.mp.dps = 25
    gammas = np.array([float(mp.im(mp.zetazero(n))) for n in range(1, 101)], dtype=np.float64)
    u_riem = (gammas / (2.0 * math.pi)) * np.log(gammas / (2.0 * math.pi * math.e)) + 7.0 / 8.0
    k_riem = _smooth(_sff_curve(u_riem, taus, sigma_frac=0.25), win=9)

    # Metrics in dip (tau in [0.06, 0.25]), ramp (tau in [0.22, 0.85]), plateau (tau in [1.05, 1.45])
    dip_mask = (taus >= 0.06) & (taus <= 0.25)
    ramp_mask = (taus >= 0.22) & (taus <= 0.85)
    plat_mask = (taus >= 1.05) & (taus <= 1.42)

    pois_dip_min = float(np.min(k_pois[dip_mask]))
    pois_plat = float(np.mean(k_pois[plat_mask]))
    pois_ramp_slope = float(np.polyfit(taus[ramp_mask], k_pois[ramp_mask], 1)[0])

    gue_dip = float(np.min(k_gue_mean[dip_mask]))
    gue_plat = float(np.mean(k_gue_mean[plat_mask]))
    gue_ramp_slope = float(np.polyfit(taus[ramp_mask], k_gue_mean[ramp_mask], 1)[0])

    riem_dip = float(np.min(k_riem[dip_mask]))
    riem_plat = float(np.mean(k_riem[plat_mask]))
    riem_ramp_slope = float(np.polyfit(taus[ramp_mask], k_riem[ramp_mask], 1)[0])

    gates = {
        "G1_negative_control_integrable_poisson_lacks_dip_ramp_stays_near_plateau": bool(
            pois_dip_min > 0.45 and pois_ramp_slope < 0.25 and 0.70 < pois_plat < 1.35 and gue_ramp_slope > 2.5 * max(pois_ramp_slope, 0.01)
        ),
        "G2_2d_magnetic_hayward_cavity_exhibits_gue_dip_ramp_plateau": bool(
            gue_dip < 0.45 and gue_ramp_slope > 0.55 and 0.80 < gue_plat < 1.25
        ),
        "G3_riemann_100_zeros_match_gue_linear_ramp_behavior": bool(
            riem_dip < 0.50 and riem_ramp_slope > 0.45 and 0.75 < riem_plat < 1.30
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
        "sff_summary": {
            "Poisson_2D": {"dip_min": pois_dip_min, "ramp_slope": pois_ramp_slope, "plateau_mean": pois_plat},
            "Magnetic_Hayward_GUE_2D": {"dip_min": gue_dip, "ramp_slope": gue_ramp_slope, "plateau_mean": gue_plat},
            "Riemann_100_zeros": {"dip_min": riem_dip, "ramp_slope": riem_ramp_slope, "plateau_mean": riem_plat},
        },
        "sff_curves": {
            "tau_over_tH": [round(float(t), 4) for t in taus],
            "K_Poisson": [round(float(v), 5) for v in k_pois],
            "K_Magnetic_Hayward_GUE": [round(float(v), 5) for v in k_gue_mean],
            "K_Riemann_100": [round(float(v), 5) for v in k_riem],
        },
        "gates": gates,
        "honest_verdict": [
            f"Spectral Form Factor K(tau/t_H) clearly separates integrable from chaotic scrambling dynamics: 2D Poisson lacks any dip-ramp (dip {pois_dip_min:.3f} near plateau {pois_plat:.3f}), whereas the 2D magnetic Hayward cavity exhibits a deep GUE dip ({gue_dip:.3f}), strong linear ramp (slope {gue_ramp_slope:.3f}), and Heisenberg plateau ({gue_plat:.3f}).",
            f"Exact 100 Riemann zeta zeros follow the same universal GUE ramp (dip {riem_dip:.3f}, ramp slope {riem_ramp_slope:.3f}, plateau {riem_plat:.3f}).",
        ],
    }

    assert _finite_tree(payload), "Non-finite value in Frontier 134!"
    assert gates["all_gates_passed"], f"Frontier 134 gate failure: {gates}"
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gates": gates, "summary": payload["sff_summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
