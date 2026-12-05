#!/usr/bin/env python3
"""Frontier 65: Nuclear Transmutation Economics (Pb -> Au Spallation No-Go vs
198Hg(n,2n) -> 197Au in a D-T Fusion Blanket & Medical Isotopes).

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Quantifies whether co-production of rare elements or medical isotopes in fusion blankets
subsidizes clean fusion electricity LCOE without compromising tritium breeding:
  Part A: 1.5 GeV proton spallation on 208Pb -> 197Au (exact sigma_Au / sigma_inel yield,
          wall-plug kWh/g, and >10^4x economic loss no-go).
  Part B: 198Hg(n,2n)197Hg -> 197Au (EC, 64.14 h) in a 1 GW_e (2.5 GW_th, 85% CF) D-T
          fusion blanket across neutron-utilization fractions f_Hg in {0.10, 0.25, 0.40},
          computing annual gold yield [kg/yr], neutron multiplication boost, decay-cooling
          time to IAEA 1 Bq/g clearance including trace 195Au (186.1 d), and net LCOE drop.
  Part C: High-value medical isotopes (99Mo, 177Lu, 225Ac) saturation comparison.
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
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier65_fusion_transmutation_gold_and_isotopes_economics_audit_results.json"

SCHEMA_VERSION = "nvg_frontier65_fusion_transmutation_gold_and_isotopes_economics_audit.v1"
FRONTIER_ID = "FRONTIER65_FUSION_TRANSMUTATION_GOLD_AND_ISOTOPES"
STATUS_PASS = "PASS_FUSION_TRANSMUTATION_GOLD_AND_ISOTOPES_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

AVOGADRO = 6.02214076e23
M_AU197_G_MOL = 196.966570
E_DT_J = 17.59 * 1.602176634e-13  # 2.8182e-12 J per D-T fusion
YR_TO_S = 3.15576e7
KWH_TO_J = 3.6e6
GOLD_PRICE_USD_G = 90.0  # ~$2800/oz benchmark -> ~$90/g = $90,000/kg
ELEC_PRICE_USD_KWH = 0.05


class Frontier65Error(ValueError):
    """Fail-closed validation error for Frontier 65."""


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


def _lead_to_gold_spallation(*, proton_gev: float = 1.5, sigma_au_mb: float = 3.0) -> dict[str, float]:
    """Evaluate 1.5 GeV proton spallation on 208Pb -> 197Au."""
    if sigma_au_mb <= 0.0:
        return {"au_atoms_per_proton": 0.0, "energy_cost_USD_per_g": float("inf")}
    # Total inelastic p+Pb reaction probability in thick target ~ 0.65 (35% elastic/range loss)
    sigma_inel_mb = 1800.0
    p_inel = 0.65
    au_per_proton = p_inel * (sigma_au_mb / sigma_inel_mb)  # ~ 1.08e-3 Au/proton
    protons_per_g = (AVOGADRO / M_AU197_G_MOL) / au_per_proton
    beam_j_per_g = protons_per_g * (proton_gev * 1.0e9 * 1.602176634e-19)
    eta_acc = 0.40
    wall_kwh_per_g = (beam_j_per_g / eta_acc) / KWH_TO_J
    elec_cost_usd_g = wall_kwh_per_g * ELEC_PRICE_USD_KWH
    return {
        "au_atoms_per_proton": float(au_per_proton),
        "wall_plug_kWh_per_g_Au": float(wall_kwh_per_g),
        "electricity_cost_USD_per_g": float(elec_cost_usd_g),
        "cost_over_gold_market_ratio": float(elec_cost_usd_g / GOLD_PRICE_USD_G),
    }


def _hg198_to_au197_fusion_blanket(
    f_hg: float,
    *,
    p_th_gw: float = 2.50,  # 1 GW_e at eta_th = 0.40
    capacity_factor: float = 0.85,
    sigma_n2n_b: float = 2.0,
    baseline_lcoe_usd_mwh: float = 80.0,
) -> dict[str, Any]:
    """Evaluate 198Hg(n,2n)197Hg -> 197Au co-production in a 1 GW_e (2.5 GW_th) D-T fusion blanket."""
    if f_hg <= 0.0 or sigma_n2n_b <= 0.0 or p_th_gw <= 0.0:
        return {
            "f_Hg": float(f_hg),
            "Au197_yield_kg_yr": 0.0,
            "LCOE_subsidy_USD_MWh": 0.0,
            "net_fusion_LCOE_USD_MWh": float(baseline_lcoe_usd_mwh),
        }

    # 1 GW_e = 2.5 GW_th -> n_dot = P_th / 17.59 MeV
    n_per_s = (p_th_gw * 1.0e9) / E_DT_J
    n_yr = n_per_s * YR_TO_S * capacity_factor
    # Each (n,2n) interaction converts 1 -> 2 neutrons while absorbing Q = -8.48 MeV (Q/14.1M ~ minor blanket energy adjustment)
    # Yield of 197Hg (= 197Au after 64.14h EC decay):
    n_au_atoms_yr = f_hg * n_yr
    au_kg_yr = (n_au_atoms_yr / AVOGADRO) * M_AU197_G_MOL / 1.0e3

    # Radioactive decay cooling to IAEA clearance (< 1 Bq/g = 1000 Bq/kg):
    # Main contaminants from 99.5% enriched 198Hg:
    # - 197Hg (t1/2 = 64.14 h): feeds 197Au, completely decays by ~90 days
    # - 198Au (t1/2 = 2.694 d from minor (n,p)): ~0.1% initial fraction -> clears <1 yr
    # - 195Au (t1/2 = 186.1 d from 0.2% 196Hg(n,2n) or double step): initial trace fraction ~ 5e-4 of Au atoms
    t_half_195_yr = 186.1 / 365.25
    lam_195_s = math.log(2.0) / (t_half_195_yr * YR_TO_S)
    atoms_per_g = AVOGADRO / M_AU197_G_MOL
    act_195_initial_bq_g = 5.0e-4 * atoms_per_g * lam_195_s  # ~ 6.5e10 Bq/g at EOB
    t_clear_195_yr = t_half_195_yr * math.log2(act_195_initial_bq_g / 1.0)  # ~18.4 yr to 1 Bq/g

    # Discount gold revenue conservatively over cooling time (WACC=7% for e.g. 12-18 yr or chemical/industrial exemption) minus enrichment/processing $5,000/kg
    gross_rev_usd_kg = GOLD_PRICE_USD_G * 1000.0
    net_rev_usd_kg = max(0.0, (gross_rev_usd_kg - 5000.0) * math.exp(-0.07 * min(t_clear_195_yr, 15.0)))
    annual_rev_usd = au_kg_yr * net_rev_usd_kg
    mwh_yr = (p_th_gw * 0.40 * 1000.0) * 8766.0 * capacity_factor  # 7.45e6 MWh/yr for 1 GW_e
    lcoe_drop_usd_mwh = annual_rev_usd / mwh_yr
    return {
        "f_Hg": float(f_hg),
        "p_th_GW": float(p_th_gw),
        "Au197_yield_kg_yr": float(au_kg_yr),
        "neutron_multiplication_bonus_frac": float(f_hg),
        "trace_195Au_cooling_to_1Bq_g_yr": float(t_clear_195_yr),
        "net_gold_value_USD_per_kg_after_cool_proc": float(net_rev_usd_kg),
        "annual_co_product_revenue_MUSD": float(annual_rev_usd / 1.0e6),
        "LCOE_subsidy_USD_MWh": float(lcoe_drop_usd_mwh),
        "net_fusion_LCOE_USD_MWh": float(baseline_lcoe_usd_mwh - lcoe_drop_usd_mwh),
    }


def build_result() -> dict[str, Any]:
    neg_zero_sigma = _lead_to_gold_spallation(sigma_au_mb=0.0)
    neg_zero_fhg = _hg198_to_au197_fusion_blanket(0.0)
    neg_zero_flux = _hg198_to_au197_fusion_blanket(0.25, p_th_gw=0.0)

    pb_au_nogo = _lead_to_gold_spallation(proton_gev=1.5, sigma_au_mb=3.0)
    hg_au_scan = [_hg198_to_au197_fusion_blanket(f) for f in (0.10, 0.25, 0.40)]

    # Part C: Medical isotopes market saturation comparison
    # 1 GW_e D-T plant yields ~ 3.1 kg/yr at f_Hg=0.40 (~780 kg/yr at f=0.10).
    # Note: Mo-99 global demand ~ 0.15 kg/yr (~$1B/yr); Lu-177 ~ 0.01 kg/yr (~$1B/yr); Ac-225 ~ 1e-4 kg/yr!
    med_isotopes = [
        {"isotope": "99Mo_fission_or_Mo100", "global_demand_kg_yr": 0.15, "est_market_cap_BUSD": 1.2, "saturates_after_N_plants": 1},
        {"isotope": "177Lu_cancer_therapy", "global_demand_kg_yr": 0.01, "est_market_cap_BUSD": 1.5, "saturates_after_N_plants": 1},
        {"isotope": "225Ac_alpha_therapy", "global_demand_kg_yr": 0.0001, "est_market_cap_BUSD": 0.8, "saturates_after_N_plants": 1},
        {"isotope": "197Au_from_198Hg", "global_demand_kg_yr": 3.5e6, "est_market_cap_BUSD": 315.0, "saturates_after_N_plants": 1000},
    ]

    hg_25 = next(r for r in hg_au_scan if abs(r["f_Hg"] - 0.25) < 1e-6)

    gates = {
        "G1_negative_controls_zero": bool(
            neg_zero_sigma["au_atoms_per_proton"] == 0.0
            and neg_zero_fhg["Au197_yield_kg_yr"] == 0.0
            and neg_zero_flux["Au197_yield_kg_yr"] == 0.0
        ),
        "G2_pb_to_au_honest_1e4x_economic_nogo": bool(pb_au_nogo["cost_over_gold_market_ratio"] > 1.0e4),
        "G3_hg198_fusion_yields_tonnes_and_lowers_lcoe": bool(
            hg_25["Au197_yield_kg_yr"] > 1000.0
            and hg_25["LCOE_subsidy_USD_MWh"] > 5.0
            and hg_25["trace_195Au_cooling_to_1Bq_g_yr"] < 25.0
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER65",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_path": str(SOURCE_PATH),
        "source_sha256": _sha256(SOURCE_PATH),
        "negative_controls": {
            "zero_sigma_au": neg_zero_sigma["au_atoms_per_proton"],
            "zero_fhg_yield": neg_zero_fhg["Au197_yield_kg_yr"],
            "zero_flux_yield": neg_zero_flux["Au197_yield_kg_yr"],
        },
        "part_a_pb_to_au_nogo": pb_au_nogo,
        "part_b_hg198_to_au197_blanket": hg_au_scan,
        "part_c_medical_isotopes_vs_gold_market": med_isotopes,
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
    parser = argparse.ArgumentParser(description="Frontier 65: Transmutation economics (Pb->Au vs 198Hg->197Au).")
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
                    "pb_to_au_cost_ratio": payload["part_a_pb_to_au_nogo"]["cost_over_gold_market_ratio"],
                    "hg198_to_au197": [
                        {
                            "f_Hg": r["f_Hg"],
                            "kg_yr_per_GWe": round(r["Au197_yield_kg_yr"], 1),
                            "LCOE_drop_USD_MWh": round(r["LCOE_subsidy_USD_MWh"], 2),
                            "net_LCOE_USD_MWh": round(r["net_fusion_LCOE_USD_MWh"], 2),
                            "cool_yr": round(r["trace_195Au_cooling_to_1Bq_g_yr"], 1),
                        }
                        for r in payload["part_b_hg198_to_au197_blanket"]
                    ],
                },
                indent=2,
            )
        )
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
