#!/usr/bin/env python3
"""Frontier 129: GUP, BBM Entropic Uncertainty, Quantum Fisher Info & Mandelstam-Tamm QSL.

Extends nvg_heisenberg_proof.py into four fundamental quantum-information metrics:
  1. Exact Gaussian minimum-uncertainty control: saturates Robertson-Heisenberg (dx*dp = 0.5),
     Bialynicki-Birula-Mycielski (BBM) entropic sum S_x + S_p = 1 + ln(pi) = 2.14473, and
     Quantum Fisher Cramér-Rao bound (dx^2 * I_F = 1.0).
  2. Non-Gaussian Schrödinger cat & two-slit interference states: demonstrates why variance-based
     dx*dp inflates (> 1.2) while BBM entropic uncertainty stays tightly informative (>= 1 + ln(pi)).
  3. Bounded-gradient Stueckelberg-Hayward GUP (Lambda_GUP = W0 = 859 MeV) minimum length
     dx_min = hbar c / W0 = 0.2297 fm (vs zero-beta control = 0.0) and Mandelstam-Tamm QSL.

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

import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier129_gup_entropic_uncertainty_quantum_speed_limit_audit_results.json"

SCHEMA_VERSION = "nvg_frontier129_gup_entropic_uncertainty_quantum_speed_limit_audit.v1"
FRONTIER_ID = "FRONTIER129_GUP_ENTROPIC_UNCERTAINTY_QSL"
STATUS_PASS = "PASS_GUP_ENTROPIC_UNCERTAINTY_QSL_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

HBAR_C_MEV_FM = 197.3269804
HBAR_GEV_S = 6.582119569e-25
W0_MEV = 859.0
BBM_BOUND = 1.0 + math.log(math.pi)  # 2.1447298858494002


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


def _analyze_wavefunction(x: np.ndarray, psi_raw: np.ndarray) -> dict[str, float]:
    dx = float(x[1] - x[0])
    norm = math.sqrt(float(np.trapz(np.abs(psi_raw) ** 2, x)))
    psi = psi_raw / norm
    rho_x = np.abs(psi) ** 2

    mean_x = float(np.trapz(x * rho_x, x))
    var_x = float(np.trapz(((x - mean_x) ** 2) * rho_x, x))
    delta_x = math.sqrt(max(0.0, var_x))

    # Fourier transform: psi_k = (1/sqrt(2pi)) sum psi e^{-ikx} dx -> normalized int |psi_k|^2 dk = 1
    n_pts = len(x)
    k = np.fft.fftshift(np.fft.fftfreq(n_pts, d=dx)) * 2.0 * math.pi
    dk = float(k[1] - k[0])
    psi_k = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(psi))) * dx / math.sqrt(2.0 * math.pi)
    rho_k = np.abs(psi_k) ** 2
    norm_k = float(np.sum(rho_k) * dk)
    rho_k = rho_k / norm_k

    mean_k = float(np.sum(k * rho_k) * dk)
    var_k = float(np.sum(((k - mean_k) ** 2) * rho_k) * dk)
    delta_p = math.sqrt(max(0.0, var_k))

    # Differential Shannon entropies S_x and S_p
    mask_x = rho_x > 1.0e-30
    s_x = float(-np.sum(rho_x[mask_x] * np.log(rho_x[mask_x])) * dx)
    mask_k = rho_k > 1.0e-30
    s_p = float(-np.sum(rho_k[mask_k] * np.log(rho_k[mask_k])) * dk)

    # Quantum Fisher Information for spatial shift I_F = 4 Var(P)/hbar^2 for pure states
    fish_x = 4.0 * var_k
    cramer_rao_prod = var_x * fish_x

    return {
        "Delta_x": delta_x,
        "Delta_p": delta_p,
        "Heisenberg_dx_dp": delta_x * delta_p,
        "S_x": s_x,
        "S_p": s_p,
        "BBM_sum_Sx_Sp": s_x + s_p,
        "BBM_excess": (s_x + s_p) - BBM_BOUND,
        "Fisher_I_F": fish_x,
        "Cramer_Rao_varx_IF": cramer_rao_prod,
    }


def _gup_minimum_length_fm(beta: float, lam_mev: float) -> float:
    """For bounded-gradient GUP dx * dp >= (hbar/2)*(1 + beta * (dp / (lam/c))^2), dx_min = 2*(hbar*c/lam)*sqrt(beta)/2 = (hbar*c/lam)*sqrt(beta)."""
    if beta <= 0.0:
        return 0.0
    return float((HBAR_C_MEV_FM / lam_mev) * math.sqrt(beta))


def main() -> int:
    x = np.linspace(-14.0, 14.0, 2048, endpoint=False)

    # 1. Negative control: minimum-uncertainty Gaussian (sigma = 1.0)
    psi_gauss = np.exp(-0.25 * (x ** 2))
    res_gauss = _analyze_wavefunction(x, psi_gauss)

    # 2. Bimodal Schrodinger cat state (d = 2.5, sigma = 0.6)
    d_sep, sig_c = 2.5, 0.6
    psi_cat = np.exp(-((x - d_sep) ** 2) / (4.0 * sig_c ** 2)) + np.exp(-((x + d_sep) ** 2) / (4.0 * sig_c ** 2))
    res_cat = _analyze_wavefunction(x, psi_cat)

    # 3. Double-slit interference wavepacket with relative momentum kick k0 = 2.5
    k0 = 2.5
    psi_slit = np.exp(-((x - 1.5) ** 2) / 1.2 + 1j * k0 * x) + np.exp(-((x + 1.5) ** 2) / 1.2 - 1j * k0 * x)
    res_slit = _analyze_wavefunction(x, psi_slit)

    # 4. Bounded-gradient Stueckelberg-Hayward GUP minimum length & Mandelstam-Tamm QSL
    dx_min_beta0 = _gup_minimum_length_fm(0.0, W0_MEV)
    dx_min_hadronic = _gup_minimum_length_fm(1.0, W0_MEV)
    dx_min_planck = _gup_minimum_length_fm(1.0, 1.22089e22)

    qsl_rows = []
    for label, dE_gev in (
        ("QCD_Condensate_W0_859MeV", 0.859),
        ("Dark_Vector_WD_350MeV", 0.350),
        ("Atomic_Optical_2eV", 2.0e-9),
        ("Superconducting_Qubit_5GHz", 2.068e-14),
    ):
        tau_qsl_s = (math.pi * HBAR_GEV_S) / (2.0 * dE_gev)
        qsl_rows.append({"system": label, "Delta_E_GeV": dE_gev, "tau_QSL_s": tau_qsl_s})

    # Verify QSL scaling tau_QSL(W0) / tau_QSL(2eV) == 2e-9 / 0.859
    qsl_ratio_ok = abs((qsl_rows[0]["tau_QSL_s"] / qsl_rows[2]["tau_QSL_s"]) - (2.0e-9 / 0.859)) < 1.0e-12

    gates = {
        "G1_negative_control_gaussian_saturates_heisenberg_bbm_and_cramer_rao": bool(
            abs(res_gauss["Heisenberg_dx_dp"] - 0.5) < 1.0e-4
            and abs(res_gauss["BBM_sum_Sx_Sp"] - BBM_BOUND) < 1.0e-4
            and abs(res_gauss["Cramer_Rao_varx_IF"] - 1.0) < 1.0e-3
        ),
        "G2_cat_and_double_slit_satisfy_bbm_and_show_strict_entropic_tightness": bool(
            res_cat["Heisenberg_dx_dp"] > 1.2
            and res_cat["BBM_sum_Sx_Sp"] >= BBM_BOUND - 1.0e-6
            and res_slit["Heisenberg_dx_dp"] > 2.0
            and res_slit["BBM_sum_Sx_Sp"] >= BBM_BOUND - 1.0e-6
            and res_cat["BBM_excess"] < (res_cat["Heisenberg_dx_dp"] - 0.5)
        ),
        "G3_gup_minimum_length_and_qsl_scaling_verified": bool(
            dx_min_beta0 == 0.0
            and abs(dx_min_hadronic - (HBAR_C_MEV_FM / W0_MEV)) < 1.0e-12
            and dx_min_planck < 1.0e-18
            and qsl_ratio_ok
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
        "BBM_theoretical_lower_bound_1_plus_ln_pi": BBM_BOUND,
        "wavepacket_audits": {
            "gaussian_control": res_gauss,
            "schrodinger_cat": res_cat,
            "double_slit_interference": res_slit,
        },
        "gup_minimum_length_fm": {
            "beta0_control_fm": dx_min_beta0,
            "hadronic_W0_859MeV_fm": dx_min_hadronic,
            "planck_scale_fm": dx_min_planck,
        },
        "quantum_speed_limits": qsl_rows,
        "gates": gates,
        "honest_verdict": [
            f"Gaussian negative control saturates Heisenberg dx*dp = {res_gauss['Heisenberg_dx_dp']:.5f}, BBM entropic bound S_x+S_p = {res_gauss['BBM_sum_Sx_Sp']:.5f} (exact {BBM_BOUND:.5f}), and Fisher Cramer-Rao var(x)*I_F = {res_gauss['Cramer_Rao_varx_IF']:.5f}.",
            f"Schrodinger cat variance product inflates to dx*dp = {res_cat['Heisenberg_dx_dp']:.3f}, whereas BBM entropic excess remains tight ({res_cat['BBM_excess']:.3f}); bounded Stueckelberg gradient (W0 = 859 MeV) fixes hadronic minimal scale dx_min = {dx_min_hadronic:.4f} fm and Mandelstam-Tamm QSL tau_QSL(W0) = {qsl_rows[0]['tau_QSL_s']:.2e} s.",
        ],
    }

    assert _finite_tree(payload), "Non-finite value in Frontier 129!"
    assert gates["all_gates_passed"], f"Frontier 129 gate failure: {gates}"
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gates": gates, "cat": res_cat, "dx_min_fm": dx_min_hadronic}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
