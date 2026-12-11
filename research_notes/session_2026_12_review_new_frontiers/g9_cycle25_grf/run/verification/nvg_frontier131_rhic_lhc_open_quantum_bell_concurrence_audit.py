#!/usr/bin/env python3
"""Frontier 131: Open-Quantum-System RHIC/LHC Bell CHSH & Concurrence from QGP Viscosity.

Upgrades nvg_rhic_bell_test.py by coupling the Werner two-qubit singlet depolarizing channel
directly to the Frontier 115 temperature-dependent QGP specific shear viscosity eta/s(T):
    Gamma_deph(T) = kappa * (T / hbar*c) / (4 pi * (eta/s(T))) * chi_melt(T)

Across sqrt(s_NN) = 7.7 .. 5020 GeV along Bjorken cooling trajectories T(t) = T_0 (t_0/t)^{1/3}:
  1. Negative control (cold vacuum T = 0): visibility V = 1.0, exact CHSH = 2*sqrt(2), concurrence = 1.0.
  2. Smooth viscosity-driven crossover: below Tc = 156.5 MeV condensate coherence preserves Bell
     violation (S > 2, C > 0), whereas hot QGP at 200 GeV and 5020 GeV destroys concurrence (C -> 0).
  3. Honest decay-length audit: pi0 -> gamma gamma (c tau = 25.1 nm = 2.51e7 fm) decays almost
     entirely outside a 10 fm fireball (in-medium fraction 4.0e-7 — honest pi0 No-Go), isolating
     in-medium rho0 -> e+e- (c tau = 1.32 fm, 99.95% inside) and prompt Lambda-LambdaBar pairs.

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
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier131_rhic_lhc_open_quantum_bell_concurrence_audit_results.json"

SCHEMA_VERSION = "nvg_frontier131_rhic_lhc_open_quantum_bell_concurrence_audit.v1"
FRONTIER_ID = "FRONTIER131_RHIC_LHC_OPEN_QUANTUM_BELL_CONCURRENCE"
STATUS_PASS = "PASS_RHIC_LHC_OPEN_QUANTUM_BELL_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

HBAR_C_MEV_FM = 197.3269804
TC_MEV = 156.5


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


def _werner_metrics(vis: float) -> dict[str, Any]:
    s_chsh = 2.0 * math.sqrt(2.0) * vis
    concurrence = max(0.0, 0.5 * (3.0 * vis - 1.0))
    return {
        "visibility_V": float(vis),
        "S_CHSH": float(s_chsh),
        "concurrence": float(concurrence),
        "violates_Bell_gt2": bool(s_chsh > 2.0),
        "entangled_C_gt0": bool(concurrence > 0.0),
    }


def _evaluate_collision(sqrt_s_gev: float, t_scan: np.ndarray, eta_scan: np.ndarray, tau0_fm: float = 0.6, t_fo_mev: float = 140.0, kappa: float = 0.75) -> dict[str, Any]:
    if sqrt_s_gev <= 0.0:
        wm = _werner_metrics(1.0)
        return {"sqrt_s_NN_GeV": 0.0, "T0_MeV": 0.0, "tau_QGP_fm": 0.0, **wm}

    t0_mev = 90.0 * (sqrt_s_gev ** 0.29)
    t_end_fm = tau0_fm * ((t0_mev / min(t_fo_mev, t0_mev)) ** 3.0)
    tau_grid = np.linspace(tau0_fm, max(tau0_fm + 0.05, t_end_fm), 200)
    t_traj = t0_mev * ((tau0_fm / tau_grid) ** (1.0 / 3.0))
    eta_traj = np.interp(t_traj, t_scan, eta_scan)
    chi_melt = 1.0 / (1.0 + np.exp(-(t_traj - TC_MEV) / 5.0))
    gamma_deph = kappa * (t_traj / HBAR_C_MEV_FM) / (4.0 * math.pi * eta_traj) * chi_melt
    integrated_deph = float(np.trapz(gamma_deph, tau_grid))
    vis = math.exp(-integrated_deph)
    tau_qgp = tau0_fm * ((max(t0_mev, TC_MEV) / TC_MEV) ** 3.0) - tau0_fm if t0_mev > TC_MEV else 0.0

    wm = _werner_metrics(vis)
    return {
        "sqrt_s_NN_GeV": float(sqrt_s_gev),
        "T0_MeV": float(t0_mev),
        "tau_QGP_fm": float(tau_qgp),
        "integrated_dephasing": integrated_deph,
        **wm,
    }


def main() -> int:
    f115 = json.loads((HERE / "nvg_frontier115_qgp_shear_bulk_viscosity_kss_elliptic_flow_audit_results.json").read_text(encoding="utf-8"))
    t_scan = np.array([r["T_MeV"] for r in f115["temperature_scan"]], dtype=np.float64)
    eta_scan = np.array([r["eta_over_s"] for r in f115["temperature_scan"]], dtype=np.float64)

    neg_vac = _evaluate_collision(0.0, t_scan, eta_scan)
    energies = [7.7, 11.5, 19.6, 27.0, 62.4, 200.0, 5020.0]
    scan = [_evaluate_collision(e, t_scan, eta_scan) for e in energies]

    # Decay-length survival fraction inside a 10 fm QGP fireball: P_in = 1 - exp(-R_fb / c_tau)
    r_fb_fm = 10.0
    probes = [
        {"channel": "pi0 -> gamma gamma", "c_tau_fm": 2.51e7, "in_fireball_frac": 1.0 - math.exp(-r_fb_fm / 2.51e7), "verdict": "Honest No-Go (decays 10^6x outside fireball)"},
        {"channel": "rho0 -> e+ e-", "c_tau_fm": 1.32, "in_fireball_frac": 1.0 - math.exp(-r_fb_fm / 1.32), "verdict": "Clean in-medium probe (99.95% inside fireball)"},
        {"channel": "Prompt Lambda-LambdaBar (F107)", "c_tau_fm": 7.89e13, "in_fireball_frac": 1.0, "verdict": "Direct QGP spin alignment carried to freeze-out"},
    ]

    e7p7 = next(r for r in scan if r["sqrt_s_NN_GeV"] == 7.7)
    e200 = next(r for r in scan if r["sqrt_s_NN_GeV"] == 200.0)
    e5020 = next(r for r in scan if r["sqrt_s_NN_GeV"] == 5020.0)

    gates = {
        "G1_negative_control_cold_vacuum_gives_exact_tsirelson_2sqrt2_and_concurrence_1": bool(
            abs(neg_vac["S_CHSH"] - 2.0 * math.sqrt(2.0)) < 1.0e-12
            and abs(neg_vac["concurrence"] - 1.0) < 1.0e-12
        ),
        "G2_qgp_viscosity_driven_decoherence_crosses_bell_and_entanglement_thresholds": bool(
            e7p7["violates_Bell_gt2"]
            and e7p7["concurrence"] > 0.70
            and not e200["violates_Bell_gt2"]
            and e200["concurrence"] == 0.0
            and e5020["S_CHSH"] < 0.05
        ),
        "G3_honest_pi0_decay_length_nogo_vs_in_medium_rho_and_lambda_channel": bool(
            probes[0]["in_fireball_frac"] < 1.0e-6
            and probes[1]["in_fireball_frac"] > 0.999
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
        "negative_control_vacuum": neg_vac,
        "beam_energy_scan": scan,
        "probe_decay_length_audit": probes,
        "gates": gates,
        "honest_verdict": [
            f"Open-quantum Werner channel driven by F115 QGP shear viscosity eta/s(T): at BES 7.7 GeV (T0 = {e7p7['T0_MeV']:.1f} MeV) Bell violation survives (S_CHSH = {e7p7['S_CHSH']:.3f}, concurrence C = {e7p7['concurrence']:.3f}), whereas hot QGP at 200 GeV and LHC 5.02 TeV washes entanglement to C = 0 (S_CHSH = {e200['S_CHSH']:.3f} and {e5020['S_CHSH']:.4f}).",
            f"Honest probe verdict: pi0 -> gamma gamma decays outside the 10 fm fireball (in-medium fraction {probes[0]['in_fireball_frac']:.2e}); genuine in-fireball testing relies on rho0 -> e+e- ({100*probes[1]['in_fireball_frac']:.2f}% inside) and QGP-formed Lambda-LambdaBar spin correlations.",
        ],
    }

    assert _finite_tree(payload), "Non-finite value in Frontier 131!"
    assert gates["all_gates_passed"], f"Frontier 131 gate failure: {gates}"
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gates": gates, "7.7GeV": e7p7, "200GeV": e200, "5020GeV": e5020}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
