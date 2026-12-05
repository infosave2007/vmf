#!/usr/bin/env python3
"""Frontier 64: Hybrid Muon-Catalyzed Fusion (muCF + Subcritical Thorium-232 Blanket)
and Nuclear Isomer Batteries (229mTh vs 178m2Hf vs 180mTa vs 238Pu RTG).

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
  Part A: Pure D-T muon-catalyzed fusion Q_pure across alpha-sticking omega_s in [0.0005, 0.01]
          and muon energy cost E_mu in {5.0, 3.0} GeV vs subcritical Thorium-232 / U-233
          hybrid fission multiplication (k_eff in [0, 0.98]), quantifying net engineering gain Q_eng.
  Part B: Exact gravimetric energy density [MJ/kg], thermal power, production-cost barrier,
          and triggering risk for 229mTh (8.356 eV), 178m2Hf (2.446 MeV), 180mTa (77.2 keV),
          and 238Pu RTG vs NMC Li-ion (0.9 MJ/kg).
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
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier64_hybrid_muon_catalysis_and_isomer_batteries_audit_results.json"

SCHEMA_VERSION = "nvg_frontier64_hybrid_muon_catalysis_and_isomer_batteries_audit.v1"
FRONTIER_ID = "FRONTIER64_HYBRID_MUCF_THORIUM_AND_ISOMER_BATTERIES"
STATUS_PASS = "PASS_HYBRID_MUCF_THORIUM_AND_ISOMER_BATTERIES_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

TAU_MU_S = 2.1969811e-6
LAMBDA_C_S_INV = 1.50e8  # Dense D-T liquid/solid cycling rate ~ 1.5e8 s^-1
OMEGA_S_EXP = 0.0045  # Standard effective alpha-sticking loss ~ 0.45%
E_DT_MEV = 17.59
E_FISS_MEV = 200.0
NU_FISS = 2.50
U_TO_KG = 1.66053906660e-27
EV_TO_J = 1.602176634e-19
YR_TO_S = 3.15576e7


class Frontier64Error(ValueError):
    """Fail-closed validation error for Frontier 64."""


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


def _mucf_eval(omega_s: float, e_mu_gev: float, k_eff: float, *, eta_th: float = 0.40, eta_acc: float = 0.50) -> dict[str, float]:
    # Yield X_c fusions per muon
    inv_xc = omega_s + 1.0 / (LAMBDA_C_S_INV * TAU_MU_S)
    x_c = 1.0 / inv_xc
    n_fiss_per_dt = (1.0 / NU_FISS) * (k_eff / (1.0 - k_eff)) if k_eff > 0.0 else 0.0
    e_per_dt_mev = E_DT_MEV + n_fiss_per_dt * E_FISS_MEV
    e_total_mev = x_c * e_per_dt_mev
    q_th = e_total_mev / (e_mu_gev * 1000.0)
    q_eng = eta_th * eta_acc * q_th
    return {
        "omega_s": float(omega_s),
        "E_mu_GeV": float(e_mu_gev),
        "k_eff": float(k_eff),
        "X_c_fusions_per_muon": float(x_c),
        "fissions_per_DT_neutron": float(n_fiss_per_dt),
        "E_total_per_muon_GeV": float(e_total_mev / 1000.0),
        "Q_thermal": float(q_th),
        "Q_engineering_net": float(q_eng),
        "net_electric_positive": bool(q_eng > 1.0),
    }


def _isomer_density(name: str, energy_ev: float, mass_num: int, half_life_s: float | None, viable_for_power: bool, note: str) -> dict[str, Any]:
    if energy_ev <= 0.0:
        return {"name": name, "energy_density_MJ_kg": 0.0, "specific_power_W_kg": 0.0}
    n_per_kg = 1.0 / (float(mass_num) * U_TO_KG)
    u_mj_kg = (n_per_kg * energy_ev * EV_TO_J) / 1.0e6
    p_w_kg = (u_mj_kg * 1.0e6) * math.log(2.0) / half_life_s if (half_life_s is not None and half_life_s > 0.0) else 0.0
    return {
        "name": name,
        "energy_ev": float(energy_ev),
        "mass_number": int(mass_num),
        "energy_density_MJ_kg": float(u_mj_kg),
        "ratio_to_LiIon_0p9MJkg": float(u_mj_kg / 0.9),
        "spontaneous_power_W_kg": float(p_w_kg),
        "practical_for_bulk_energy": bool(viable_for_power),
        "note": note,
    }


def build_result() -> dict[str, Any]:
    neg_keff0 = _mucf_eval(OMEGA_S_EXP, 5.0, 0.0)
    neg_iso0 = _isomer_density("Zero_ctrl", 0.0, 229, None, False, "control")

    pure_5gev = _mucf_eval(OMEGA_S_EXP, 5.0, 0.0)
    pure_3gev = _mucf_eval(OMEGA_S_EXP, 3.0, 0.0)
    # Breakeven omega_s for Q_eng > 1 in pure muCF at E_mu = 5 GeV: X_c > 5000 / (0.2 * 17.59) = 1421 => impossible since lambda_c*tau_mu = 329.5!
    # Check Q_th > 1 at E_mu = 3 GeV: X_c > 3000 / 17.59 = 170.5 => omega_s < 1/170.5 - 1/329.5 = 0.00283
    omega_scan = [_mucf_eval(om, 3.0, 0.0) for om in (0.0045, 0.0030, 0.0020, 0.0010, 0.0005)]

    hybrid_thorium = [_mucf_eval(OMEGA_S_EXP, 5.0, keff) for keff in (0.0, 0.90, 0.94, 0.96, 0.97, 0.98)]

    isomers = [
        _isomer_density("229mTh_clock_isomer", 8.356, 229, 7.0, False, "Nuclear-clock UV scale (3.52 MJ/kg = chemical, not bulk fuel)"),
        _isomer_density("178m2Hf_isomer", 2.446e6, 178, 31.0 * YR_TO_S, False, "1.33e6 MJ/kg, but >$1e7/g production cost & unproven net-gain triggering"),
        _isomer_density("180mTa_isomer", 7.72e4, 180, 1.0e15 * YR_TO_S, False, "Virtually stable primordial state, trace abundance"),
        _isomer_density("238Pu_RTG_baseline", 5.593e6, 238, 87.7 * YR_TO_S, True, "Proven deep-space/remote continuous RTG (~567 W_th/kg)"),
    ]

    hyb_96 = next(r for r in hybrid_thorium if abs(r["k_eff"] - 0.96) < 1e-6)
    hyb_97 = next(r for r in hybrid_thorium if abs(r["k_eff"] - 0.97) < 1e-6)
    th229 = isomers[0]
    hf178 = isomers[1]

    gates = {
        "G1_negative_controls_exact": bool(neg_keff0["fissions_per_DT_neutron"] == 0.0 and neg_iso0["energy_density_MJ_kg"] == 0.0),
        "G2_pure_mucf_honest_subunity_at_5GeV": bool(pure_5gev["Q_thermal"] < 1.0 and pure_5gev["Q_engineering_net"] < 0.25),
        "G3_subcritical_thorium_hybrid_achieves_net_electric_gain": bool(
            hyb_96["Q_engineering_net"] > 5.0 and hyb_97["Q_engineering_net"] > 10.0
        ),
        "G4_th229_chemical_scale_and_hf178_extreme_density": bool(
            2.0 < th229["energy_density_MJ_kg"] < 5.0 and hf178["energy_density_MJ_kg"] > 1.0e6
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER64",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_path": str(SOURCE_PATH),
        "source_sha256": _sha256(SOURCE_PATH),
        "negative_controls": {"zero_keff_fissions": neg_keff0["fissions_per_DT_neutron"], "zero_energy_isomer": neg_iso0["energy_density_MJ_kg"]},
        "part_a_mucf_and_thorium_hybrid": {
            "pure_5GeV": pure_5gev,
            "pure_3GeV": pure_3gev,
            "omega_s_scan_3GeV": omega_scan,
            "subcritical_thorium_5GeV_scan": hybrid_thorium,
        },
        "part_b_isomer_batteries": isomers,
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
    parser = argparse.ArgumentParser(description="Frontier 64: Hybrid muCF + Thorium & nuclear isomer batteries.")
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
                    "pure_Q": payload["part_a_mucf_and_thorium_hybrid"]["pure_5GeV"]["Q_thermal"],
                    "hybrid_keff_096_097": [
                        payload["part_a_mucf_and_thorium_hybrid"]["subcritical_thorium_5GeV_scan"][3]["Q_engineering_net"],
                        payload["part_a_mucf_and_thorium_hybrid"]["subcritical_thorium_5GeV_scan"][4]["Q_engineering_net"],
                    ],
                    "isomers_MJ_kg": {r["name"]: round(r["energy_density_MJ_kg"], 2) for r in payload["part_b_isomer_batteries"]},
                },
                indent=2,
            )
        )
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
