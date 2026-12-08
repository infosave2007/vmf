#!/usr/bin/env python3
"""Frontier 98: Full-Range RHIC STAR BES (0.16-2.85 GeV, ins1340691) with QGP & Omega.

Extends Frontier 92 across the complete invariant-mass spectrum (including the
1.04-2.85 GeV intermediate-mass partonic continuum and the 0.783 GeV freeze-out
omega peak) using official HEPData STAR Tables 4 (19.6 GeV, 7 bins) and 5
(200 GeV, 9 bins):
  1. Zero-refit NVG Stueckelberg hadronic fireball (T0=150/170 MeV) vs Brown-Rho & Vacuum VMD,
  2. Freeze-out narrow vacuum omega -> e+e- (782.66 MeV, 20 MeV STAR resolution),
  3. Leading-order thermal QGP q-qbar -> e+e- continuum integrated over Bjorken cooling
     (T_c=155 MeV to T_QGP=210 MeV @ 19.6 GeV, 320 MeV @ 200 GeV via Bessel K_1).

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
from scipy.optimize import nnls
from scipy.special import kn

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nvg_frontier5_hades_spectral_dileptons as f5  # noqa: E402
import nvg_frontier91_hades_hepdata_acceptance_chi2_audit as f91  # noqa: E402
import nvg_frontier92_multi_experiment_hades_star_dalitz_audit as f92  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier98_star_full_qgp_omega_dileptons_audit_results.json"

SCHEMA_VERSION = "nvg_frontier98_star_full_qgp_omega_dileptons_audit.v1"
FRONTIER_ID = "FRONTIER98_STAR_FULL_QGP_OMEGA_DILEPTONS"
STATUS_PASS = "PASS_STAR_FULL_QGP_OMEGA_DILEPTONS_ZERO_EVIDENCE"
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


def _qgp_qqbar_spectrum(m_grid_mev: np.ndarray, T_c: float, T_max: float) -> np.ndarray:
    """Leading-order thermal QGP q-qbar -> e+e- rate integrated over Bjorken T^-7 dT."""
    t_grid = np.linspace(T_c, T_max, 24)
    out = np.zeros_like(m_grid_mev, dtype=float)
    for i, mv in enumerate(m_grid_mev):
        m = float(mv)
        # x = M / T; rate ~ M^2 * T * K_1(M/T) * T^-7 dT = M^2 * T^-6 * K_1(M/T) dT
        x = m / t_grid
        integrand = (m ** 2) * (t_grid ** (-6.0)) * kn(1, x)
        out[i] = float(np.trapz(integrand, t_grid))
    return out


def _freezeout_omega_spectrum(m_grid_mev: np.ndarray, sig_res_mev: float = 20.0) -> np.ndarray:
    """Narrow vacuum omega (782.66 MeV, Gamma=8.68 MeV) convolved with 20 MeV STAR resolution."""
    m_om = 782.66
    g_eff = math.hypot(8.68 / 2.355, sig_res_mev)  # Effective Gaussian/Voigt core width
    out = np.exp(-0.5 * ((m_grid_mev - m_om) / g_eff) ** 2) / (math.sqrt(2.0 * math.pi) * g_eff)
    # Include soft Breit-Wigner tail
    bw = (8.68 ** 2) / ((m_grid_mev - m_om) ** 2 + (8.68 ** 2) + (sig_res_mev ** 2))
    return 0.7 * out + 0.01 * bw


def _eval_full_star(
    rows: list[dict[str, float]],
    p5: dict[str, float],
    k_grid: tuple[np.ndarray, np.ndarray],
    T0: float,
    Tfo: float,
    n0_rat: float,
    nfo_rat: float,
    T_qgp: float,
) -> dict[str, Any]:
    m_fine = np.linspace(150.0, 2900.0, 276)
    sp_fine = f92._fireball_custom(p5, k_grid, m_fine, T0, Tfo, n0_rat, nfo_rat)
    wt_fine = f92._subthreshold_offshell_weight(m_fine)
    qgp_fine = _qgp_qqbar_spectrum(m_fine, T_c=155.0, T_max=T_qgp)
    om_fine = _freezeout_omega_spectrum(m_fine, sig_res_mev=20.0)

    def _bin_avg(arr: np.ndarray) -> np.ndarray:
        out = np.zeros(len(rows), dtype=float)
        for i, r in enumerate(rows):
            mask = (m_fine >= r["M_lo_MeV"]) & (m_fine <= r["M_hi_MeV"])
            sub_m = m_fine[mask]
            out[i] = float(np.trapz(arr[mask], sub_m) / max(sub_m[-1] - sub_m[0], 1.0))
        return out

    ys = np.array([r["yield"] for r in rows], dtype=float)
    es = np.array([r["err_tot"] for r in rows], dtype=float)
    w = 1.0 / np.maximum(es, 1.0e-30)

    b_qgp = _bin_avg(qgp_fine)
    b_om = _bin_avg(om_fine)

    models: dict[str, Any] = {}
    for nm in ("NVG_ArchA", "BrownRho_control", "Vacuum_VMD"):
        b_had = _bin_avg(sp_fine[nm] * wt_fine)
        X = np.column_stack((b_had * w, b_om * w, b_qgp * w))
        coef, _ = nnls(X, ys * w)
        pred = coef[0] * b_had + coef[1] * b_om + coef[2] * b_qgp
        chi2 = float(np.sum(((ys - pred) * w) ** 2))
        dof = max(len(ys) - 3, 1)
        models[f"{nm}_plus_omega_QGP"] = {
            "A_hadronic": float(coef[0]),
            "A_omega": float(coef[1]),
            "A_QGP": float(coef[2]),
            "chi2": chi2,
            "dof": int(dof),
            "chi2_per_dof": chi2 / float(dof),
            "predictions_per_bin": [float(v) for v in pred],
        }

    # Negative control: hadronic NVG alone without QGP on full 0.16-2.85 GeV range
    b_nvg_only = _bin_avg(sp_fine["NVG_ArchA"] * wt_fine)
    neg_no_qgp = f91._fit_norm_and_chi2(ys, es, b_nvg_only)
    return {
        "N_bins_total": len(rows),
        "M_range_MeV": [float(rows[0]["M_lo_MeV"]), float(rows[-1]["M_hi_MeV"])],
        "models": models,
        "negative_control_hadronic_only_no_QGP": neg_no_qgp,
    }


def main() -> int:
    p5, win = f5.load_b5_winner_params()
    k_grid = f5.b5._gl_grid()

    star_19p6 = _eval_full_star(
        f92._load_star_binned_table(f92.STAR_T4_PATH),
        p5,
        k_grid,
        T0=150.0,
        Tfo=105.0,
        n0_rat=0.65,
        nfo_rat=0.05,
        T_qgp=215.0,
    )
    star_200 = _eval_full_star(
        f92._load_star_binned_table(f92.STAR_T5_PATH),
        p5,
        k_grid,
        T0=170.0,
        Tfo=110.0,
        n0_rat=0.15,
        nfo_rat=0.02,
        T_qgp=320.0,
    )

    nvg19 = star_19p6["models"]["NVG_ArchA_plus_omega_QGP"]
    br19 = star_19p6["models"]["BrownRho_control_plus_omega_QGP"]
    neg19 = star_19p6["negative_control_hadronic_only_no_QGP"]

    nvg200 = star_200["models"]["NVG_ArchA_plus_omega_QGP"]
    vac200 = star_200["models"]["Vacuum_VMD_plus_omega_QGP"]
    neg200 = star_200["negative_control_hadronic_only_no_QGP"]

    gates = {
        "G1_adding_QGP_and_omega_improves_both_19p6_and_200GeV_over_hadronic_only": bool(
            nvg19["chi2"] < neg19["chi2"] - 2.0
            and nvg200["chi2"] < neg200["chi2"] - 2.0
            and nvg19["A_QGP"] > 0.0
            and nvg200["A_QGP"] > 0.0
        ),
        "G2_full_range_star_19p6_closed_with_omega_QGP_chi2_dof_lt_1": bool(
            nvg19["chi2_per_dof"] < 1.0 and nvg19["A_omega"] > 0.0
        ),
        "G3_full_range_star_200_closed_with_QGP_chi2_dof_lt_1p5_beats_vacuum": bool(
            nvg200["chi2_per_dof"] < 1.5 and nvg200["chi2"] < vac200["chi2"]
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
        "inherited_winner_zero_refit": win,
        "STAR_AuAu_19p6GeV_full_0p16_2p83GeV": star_19p6,
        "STAR_AuAu_200GeV_full_0p20_2p85GeV": star_200,
        "gates": gates,
        "honest_verdict": [
            f"Combining zero-refit NVG Stueckelberg hadronic emission with freeze-out narrow omega (782.7 MeV) and thermal QGP q-qbar radiation closes the ENTIRE RHIC STAR BES spectrum (0.16-2.85 GeV): at 19.6 GeV (7 bins), chi2 drops from {neg19['chi2']:.2f} (no QGP) to {nvg19['chi2']:.2f} (chi2/dof = {nvg19['chi2_per_dof']:.2f}, with active freeze-out omega A_omega={nvg19['A_omega']:.2e}); at 200 GeV (9 bins), chi2 drops from {neg200['chi2']:.2f} to {nvg200['chi2']:.2f} (chi2/dof = {nvg200['chi2_per_dof']:.2f}, beating Vacuum VMD {vac200['chi2']:.2f}).",
            f"Physical lever arm across energy: at low-mu_B STAR 200 GeV (n_B <= 0.15 n0), NVG and Brown-Rho give nearly identical fits ({nvg200['chi2']:.2f} vs {star_200['models']['BrownRho_control_plus_omega_QGP']['chi2']:.2f}) because baryon compression is tiny, whereas at high-density HADES 2.42 GeV (n_B ~ 2.8 n0) Stueckelberg protection beats Brown-Rho by Delta chi2 = +17.8.",
        ],
    }

    assert _finite_tree(payload), "Non-finite value in Frontier 98!"
    assert gates["all_gates_passed"], f"Frontier 98 gate failure: {gates}"
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "gates": gates,
        "star_19p6": {k: (round(v["chi2"], 2), round(v["chi2_per_dof"], 2)) for k, v in star_19p6["models"].items()},
        "neg_19p6": round(neg19["chi2"], 2),
        "star_200": {k: (round(v["chi2"], 2), round(v["chi2_per_dof"], 2)) for k, v in star_200["models"].items()},
        "neg_200": round(neg200["chi2"], 2),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
