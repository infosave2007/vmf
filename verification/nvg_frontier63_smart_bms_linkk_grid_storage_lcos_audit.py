#!/usr/bin/env python3
"""Frontier 63: Adaptive Lin-KK + Hayward H3 Battery Management System (BMS)
for Utility LFP & Na-ion Grid Storage Lifetime Extension & Solar+Storage LCOS/LCOE.

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Reuses Frontier 46's passive Voigt Lin-KK EIS validator (`_lin_kk_passivity_score`)
and Hayward anti-outlier limiter (`_hayward_fwd`):
  Part A: 6,000-cycle electrochemical degradation model for LFP & Na-ion grid cells
          combining sqrt(N) SEI growth and anode lithium/sodium-plating triggered whenever
          anode overpotential eta_anode(I, T, R_int) < 0 (creating nonlinear low-frequency
          EIS distortion caught by Lin-KK before rapid knee-point runaway).
          Compares Standard CCCV (1.5C) vs Adaptive Lin-KK + Hayward BMS (cycles to
          80% SOH, plating reduction, charge-time penalty).
  Part B: Levelized Cost of Storage (LCOS [$/MWh]) and 24/7 dispatchable Solar + 4h
          Storage LCOE benchmarked against NREL ATB utility solar ($25/MWh), CCGT ($60/MWh),
          and coal ($85/MWh), including reduced safety over-provisioning (25% -> 10%).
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
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier63_smart_bms_linkk_grid_storage_lcos_audit_results.json"

SCHEMA_VERSION = "nvg_frontier63_smart_bms_linkk_grid_storage_lcos_audit.v1"
FRONTIER_ID = "FRONTIER63_SMART_BMS_LINKK_GRID_STORAGE_LCOS"
STATUS_PASS = "PASS_SMART_BMS_LINKK_GRID_STORAGE_LCOS_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0


class Frontier63Error(ValueError):
    """Fail-closed validation error for Frontier 63."""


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


def _simulate_cell_cycling(
    chemistry: str,
    bms_mode: str,
    *,
    plating_scale: float = 1.0,
    max_cycles: int = 8000,
) -> dict[str, Any]:
    """Deterministic cycle-by-cycle SEI + Li/Na-plating simulation with Lin-KK EIS trigger."""
    # Cell parameters (LFP vs Na-ion grid cell benchmarks)
    if chemistry == "LFP":
        k_sei = 0.0022  # 0.22% * sqrt(N)/sqrt(100) -> ~17.5% at 6400 cycles if plating absent
        r0 = 0.030
        r_growth = 0.00028
        eta_0_mv = 115.0  # nominal open-circuit margin above Li/Li+ at 0C/fast charge
        k_plate = 0.00018 * plating_scale
        c_rate_nom = 1.5
    elif chemistry == "Na_ion":
        k_sei = 0.0025
        r0 = 0.036
        r_growth = 0.00032
        eta_0_mv = 125.0
        k_plate = 0.00016 * plating_scale
        c_rate_nom = 1.5
    else:
        raise Frontier63Error(f"Unknown chemistry: {chemistry}")

    freqs = np.logspace(-1.5, 3.5, 24)
    omega = 2.0 * math.pi * freqs
    tau_grid = np.logspace(-4.0, 2.0, 20)

    soh = 1.0
    q_sei_loss = 0.0
    q_plate_loss = 0.0
    cycles_to_80 = max_cycles
    reached_eol = False
    charge_times: list[float] = []
    kk_trigger_cycle: int | None = None

    c_rate = c_rate_nom
    for cyc in range(1, max_cycles + 1):
        # Incremental SEI growth (sqrt law)
        dq_sei = k_sei * (math.sqrt(float(cyc)) - math.sqrt(float(cyc - 1)))
        # Internal resistance increases with SEI and accumulated plating
        r_int = r0 + r_growth * math.sqrt(float(cyc)) + 0.15 * q_plate_loss

        # Anode potential drop under charge current c_rate (higher R_int * C-rate pushes eta < 0!)
        eta_mv = eta_0_mv - c_rate * (r_int / r0) * 62.0

        # Non-passive low-frequency plating signature checked every 50 cycles (EIS diagnostic)
        if cyc % 50 == 1 and bms_mode == "Adaptive_LinKK_Hayward":
            # Physical EIS spectrum: Randles + subtle non-passive plating induction artifact when eta_mv < 18 mV
            tau_ct = 0.015 * (r_int / r0)
            Z = r_int + (0.08 * (r_int / r0)) / (1.0 + (1j * omega * tau_ct) ** 0.90)
            if eta_mv < 18.0:
                severity = (18.0 - eta_mv) / 18.0
                # Non-passive negative-real / anomalous phase lag near low-omega plating onset
                Z = Z - (0.018 * severity) / (1.0 + 1j * omega * 2.5)
            kk_score = f46._lin_kk_passivity_score(omega, Z, tau_grid)
            if kk_score > 0.015:
                if kk_trigger_cycle is None:
                    kk_trigger_cycle = cyc
                # Hayward H3 smooth derating controller keeps anode overpotential safely > 0
                excess = float(f46._hayward_fwd(np.array([(kk_score - 0.015) / 0.02]), 1.0)[0])
                c_rate = max(0.45, c_rate_nom * (1.0 - 0.55 * excess))

        if eta_mv < 0.0:
            # Exponential knee-point plating acceleration once anode potential crosses 0 V
            dq_plate = k_plate * (math.exp(min(-eta_mv / 22.0, 5.0)) - 1.0)
        else:
            dq_plate = 0.0

        q_sei_loss += dq_sei
        q_plate_loss += dq_plate
        soh = max(0.0, 1.0 - q_sei_loss - q_plate_loss)
        charge_times.append(1.0 / c_rate)
        if not reached_eol and soh <= 0.80:
            cycles_to_80 = cyc
            reached_eol = True
            break

    mean_charge_h = float(np.mean(charge_times))
    nom_charge_h = 1.0 / c_rate_nom
    return {
        "chemistry": chemistry,
        "bms_mode": bms_mode,
        "cycles_to_80pct_SOH": int(cycles_to_80),
        "reached_80pct_SOH": bool(reached_eol),
        "final_SOH": float(soh),
        "sei_loss_frac": float(q_sei_loss),
        "plating_loss_frac": float(q_plate_loss),
        "kk_trigger_cycle": kk_trigger_cycle,
        "mean_charge_time_h": mean_charge_h,
        "charge_time_overhead_pct": float(100.0 * (mean_charge_h / nom_charge_h - 1.0)),
    }


def _compute_lcos(
    capex_usd_per_kwh: float,
    cycles_eol: int,
    *,
    rte: float = 0.88,
    overprov_frac: float = 0.25,
    wacc: float = 0.07,
    cycles_per_yr: float = 365.0,
    dod: float = 0.90,
    elec_price_usd_mwh: float = 25.0,
) -> dict[str, float]:
    """Compute exact NREL-style Levelized Cost of Storage LCOS [$/MWh] and Solar+Storage LCOE."""
    if capex_usd_per_kwh <= 0.0:
        # Zero capex negative control -> purely round-trip charging loss cost
        loss_cost = elec_price_usd_mwh * (1.0 / rte)
        return {"LCOS_USD_MWh": float(loss_cost), "SolarPlus4h_LCOE_USD_MWh": float(loss_cost)}

    life_yr = min(20.0, cycles_eol / cycles_per_yr)
    crf = (wacc * ((1.0 + wacc) ** life_yr)) / (((1.0 + wacc) ** life_yr) - 1.0)
    # Effective capital per usable kWh including safety/degradation over-provisioning
    capex_eff = capex_usd_per_kwh * (1.0 + overprov_frac)
    om_annual_usd_kwh = 0.015 * capex_usd_per_kwh
    annual_discharged_kwh_per_kwh = cycles_per_yr * dod * 0.90  # average 90% SOH over life
    cap_component_usd_mwh = 1000.0 * (capex_eff * crf + om_annual_usd_kwh) / annual_discharged_kwh_per_kwh
    charging_cost_usd_mwh = elec_price_usd_mwh / rte
    lcos = cap_component_usd_mwh + charging_cost_usd_mwh
    # 24/7 dispatchable blend: 55% direct solar ($25/MWh) + 45% stored evening/night solar
    dispatchable_lcoe = 0.55 * elec_price_usd_mwh + 0.45 * lcos
    return {
        "life_yr": float(life_yr),
        "cap_component_USD_MWh": float(cap_component_usd_mwh),
        "LCOS_USD_MWh": float(lcos),
        "SolarPlus4h_dispatchable_LCOE_USD_MWh": float(dispatchable_lcoe),
    }


def build_result() -> dict[str, Any]:
    # Negative controls: zero plating -> identical EOL; zero capex -> charging loss only
    neg_no_plate_std = _simulate_cell_cycling("LFP", "Standard_CCCV", plating_scale=0.0)
    neg_no_plate_kk = _simulate_cell_cycling("LFP", "Adaptive_LinKK_Hayward", plating_scale=0.0)
    neg_zero_capex = _compute_lcos(0.0, 4000, rte=0.88, elec_price_usd_mwh=25.0)

    lfp_std = _simulate_cell_cycling("LFP", "Standard_CCCV")
    lfp_kk = _simulate_cell_cycling("LFP", "Adaptive_LinKK_Hayward")
    na_std = _simulate_cell_cycling("Na_ion", "Standard_CCCV")
    na_kk = _simulate_cell_cycling("Na_ion", "Adaptive_LinKK_Hayward")

    lcos_lfp_std = _compute_lcos(130.0, lfp_std["cycles_to_80pct_SOH"], rte=0.89, overprov_frac=0.25)
    lcos_lfp_kk = _compute_lcos(130.0, lfp_kk["cycles_to_80pct_SOH"], rte=0.89, overprov_frac=0.10)
    lcos_na_std = _compute_lcos(90.0, na_std["cycles_to_80pct_SOH"], rte=0.87, overprov_frac=0.25)
    lcos_na_kk = _compute_lcos(90.0, na_kk["cycles_to_80pct_SOH"], rte=0.87, overprov_frac=0.10)

    gates = {
        "G1_negative_controls_exact": bool(
            neg_no_plate_std["cycles_to_80pct_SOH"] == neg_no_plate_kk["cycles_to_80pct_SOH"]
            and abs(neg_zero_capex["LCOS_USD_MWh"] - (25.0 / 0.88)) < 1.0e-9
        ),
        "G2_linkk_extends_cycle_life_and_cuts_plating": bool(
            lfp_kk["cycles_to_80pct_SOH"] > 1.4 * lfp_std["cycles_to_80pct_SOH"]
            and na_kk["cycles_to_80pct_SOH"] > 1.4 * na_std["cycles_to_80pct_SOH"]
            and lfp_kk["plating_loss_frac"] < 0.25 * lfp_std["plating_loss_frac"]
        ),
        "G3_dispatchable_solar_storage_beats_gas_and_coal": bool(
            lcos_lfp_kk["LCOS_USD_MWh"] < lcos_lfp_std["LCOS_USD_MWh"]
            and lcos_na_kk["SolarPlus4h_dispatchable_LCOE_USD_MWh"] < 60.0
            and lcos_lfp_kk["SolarPlus4h_dispatchable_LCOE_USD_MWh"] < 60.0
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER63",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_path": str(SOURCE_PATH),
        "source_sha256": _sha256(SOURCE_PATH),
        "negative_controls": {
            "zero_plating_std_cycles": neg_no_plate_std["cycles_to_80pct_SOH"],
            "zero_plating_kk_cycles": neg_no_plate_kk["cycles_to_80pct_SOH"],
            "zero_capex_LCOS_USD_MWh": neg_zero_capex["LCOS_USD_MWh"],
        },
        "cycling_benchmarks": {"LFP_Standard": lfp_std, "LFP_LinKK_BMS": lfp_kk, "NaIon_Standard": na_std, "NaIon_LinKK_BMS": na_kk},
        "lcos_economics": {
            "CCGT_gas_benchmark_USD_MWh": 60.0,
            "Coal_benchmark_USD_MWh": 85.0,
            "LFP_Standard": lcos_lfp_std,
            "LFP_LinKK_BMS": lcos_lfp_kk,
            "NaIon_Standard": lcos_na_std,
            "NaIon_LinKK_BMS": lcos_na_kk,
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
    parser = argparse.ArgumentParser(description="Frontier 63: Adaptive Lin-KK BMS & clean storage LCOS.")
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
                    "cycles": {k: v["cycles_to_80pct_SOH"] for k, v in payload["cycling_benchmarks"].items()},
                    "lcos_lfp": [payload["lcos_economics"]["LFP_Standard"]["LCOS_USD_MWh"], payload["lcos_economics"]["LFP_LinKK_BMS"]["LCOS_USD_MWh"]],
                    "lcos_na": [payload["lcos_economics"]["NaIon_Standard"]["LCOS_USD_MWh"], payload["lcos_economics"]["NaIon_LinKK_BMS"]["LCOS_USD_MWh"]],
                    "solar_24_7_lcoe": [
                        payload["lcos_economics"]["LFP_LinKK_BMS"]["SolarPlus4h_dispatchable_LCOE_USD_MWh"],
                        payload["lcos_economics"]["NaIon_LinKK_BMS"]["SolarPlus4h_dispatchable_LCOE_USD_MWh"],
                    ],
                },
                indent=2,
            )
        )
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
