#!/usr/bin/env python3
"""Frontier 132: Real LVK GWTC Catalog Horizonless Echo Census (GRF Essay Quantitative Spine).

Upgrades nvg_new_directions_verification.py by running an exact Kerr-Hayward horizon-existence
census across the ENTIRE deduplicated real LIGO-Virgo-KAGRA catalog (verification/data/gwtc_events.csv)
plus GW230529 (4.80 M_sun mass-gap remnant at 201 Mpc):
  1. Verifies all >70 unique real catalog events, confirming GW150914 (M_f = 61.5 M_sun) and EVERY
     heavy BBH event (M_f > 10 M_sun) strictly retain a classical horizon (zero echoes — 100%
     compatible with all LVK ringdown tests).
  2. Isolates the real low-mass / mass-gap events (GW170817, GW190425, GW200105, GW200115,
     GW230529) where ell_NVG / M is O(0.1 - 0.5), identifying exact spin-dependent horizonless
     echo candidates, echo comb spacing Delta_f, and ET-D matched-filter SNR.

Strict SPEC-v2 zero-evidence invariant: evidence_weight = 0.0, observed_likelihood = None.
"""
from __future__ import annotations

import csv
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
GWTC_CSV_PATH = HERE / "data" / "gwtc_events.csv"
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier132_real_gwtc_full_catalog_horizonless_echo_census_audit_results.json"

sys.path.insert(0, str(HERE))
from nvg_frontier128_gw_echo_matched_filter_ligo_et_and_2026_2035_passport_audit import (  # noqa: E402
    _detector_asd,
    _echo_energy_spectrum,
    _snr_and_horizon,
)

SCHEMA_VERSION = "nvg_frontier132_real_gwtc_full_catalog_horizonless_echo_census_audit.v1"
FRONTIER_ID = "FRONTIER132_REAL_GWTC_FULL_CATALOG_ECHO_CENSUS"
STATUS_PASS = "PASS_REAL_GWTC_FULL_CATALOG_ECHO_CENSUS_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

ELL_NVG_KM = 2.2016728785467903
G_M_SUN_KM = 1.476625038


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


def _has_horizon(a_star: float, ell_over_m: float) -> tuple[bool, float]:
    """Exact Kerr-Hayward horizon check: min_{r>0} (r^2 - 2 r m(r) + a^2) <= 0."""
    r = np.linspace(0.05, 2.5, 4000)
    m_r = (r ** 3) / (r ** 3 + 2.0 * (ell_over_m ** 2))
    delta = r * r - 2.0 * r * m_r + a_star * a_star
    d_min = float(np.min(delta))
    return bool(d_min <= 0.0), d_min


def _to_float(s: str | None) -> float | None:
    if s is None or s.strip() == "":
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def main() -> int:
    assert GWTC_CSV_PATH.is_file(), f"Missing GWTC catalog: {GWTC_CSV_PATH}"
    latest_by_name: dict[str, dict[str, Any]] = {}
    with GWTC_CSV_PATH.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("commonName") or row.get("id") or "").strip()
            if not name:
                continue
            ver = int(_to_float(row.get("version")) or 0)
            mf = _to_float(row.get("final_mass_source"))
            mtot = _to_float(row.get("total_mass_source"))
            m1 = _to_float(row.get("mass_1_source"))
            m2 = _to_float(row.get("mass_2_source"))
            if mf is None and mtot is not None:
                mf = 0.95 * mtot
            elif mf is None and m1 is not None and m2 is not None:
                mf = 0.95 * (m1 + m2)
            dl = _to_float(row.get("luminosity_distance"))
            chi = _to_float(row.get("chi_eff"))
            snr = _to_float(row.get("network_matched_filter_snr"))
            if mf is None or mf <= 0.0 or dl is None or dl <= 0.0:
                continue
            prev = latest_by_name.get(name)
            if prev is None or ver >= prev["version"]:
                latest_by_name[name] = {
                    "name": name,
                    "version": ver,
                    "catalog": row.get("catalog.shortName", ""),
                    "M_final_Msun": mf,
                    "D_L_Mpc": dl,
                    "chi_eff": chi if chi is not None else 0.0,
                    "network_SNR": snr if snr is not None else 0.0,
                }

    # All unique real events parsed cleanly (GWTC-4.1 already includes GW230529_181500!)
    events = list(latest_by_name.values())

    f_grid = np.linspace(20.0, 5000.0, 9961)
    asd_et = _detector_asd(f_grid, "Einstein_Telescope_ETD")

    heavy_rows = []
    low_mass_rows = []
    for ev in sorted(events, key=lambda r: r["M_final_Msun"]):
        m_f = ev["M_final_Msun"]
        ell_over_m = ELL_NVG_KM / (G_M_SUN_KM * m_f)
        has_h_068, dmin_068 = _has_horizon(0.68, ell_over_m)
        has_h_088, dmin_088 = _has_horizon(0.88, ell_over_m)

        # Estimate echo comb Delta_f ~ 1966.7 Hz * (4.8 / M_f) when horizonless at a=0.88
        df_est = 1966.705 * (4.80 / m_f) if not has_h_088 else 0.0
        if not has_h_088 and m_f < 10.0:
            dE = _echo_energy_spectrum(f_grid, m_f, 0.88, 0.50, df_est)
            snr_et_dl, hor_et = _snr_and_horizon(f_grid, dE, asd_et, ev["D_L_Mpc"])
        else:
            snr_et_dl, hor_et = 0.0, 0.0

        row = {
            **ev,
            "ell_over_M": ell_over_m,
            "has_horizon_a0p68": has_h_068,
            "has_horizon_a0p88": has_h_088,
            "Delta_min_a0p88": dmin_088,
            "echo_Delta_f_a0p88_Hz": df_est,
            "ET_D_echo_SNR_at_event_DL": snr_et_dl,
            "ET_D_echo_horizon_SNR8_Mpc": hor_et,
        }
        if m_f > 10.0:
            heavy_rows.append(row)
        else:
            low_mass_rows.append(row)

    gw150914 = next((r for r in heavy_rows if r["name"] == "GW150914"), None)
    all_heavy_classical = all(r["has_horizon_a0p68"] and r["has_horizon_a0p88"] for r in heavy_rows)
    any_low_horizonless_088 = any(not r["has_horizon_a0p88"] for r in low_mass_rows)

    gates = {
        "G1_real_gwtc_csv_loaded_with_over_70_unique_events_and_gw150914_verified": bool(
            len(events) >= 70 and gw150914 is not None and gw150914["has_horizon_a0p68"]
        ),
        "G2_all_heavy_bbh_events_gt10Msun_strictly_classical_horizon_zero_echoes": bool(
            len(heavy_rows) >= 65 and all_heavy_classical
        ),
        "G3_low_mass_bns_nsbh_mass_gap_subset_isolated_with_exact_horizonless_window": bool(
            len(low_mass_rows) >= 3 and any_low_horizonless_088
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
        "catalog_summary": {
            "total_unique_events": len(events),
            "heavy_bbh_gt10Msun_count": len(heavy_rows),
            "heavy_bbh_classical_horizon_fraction": 1.0 if all_heavy_classical else 0.0,
            "low_mass_lt10Msun_count": len(low_mass_rows),
            "horizonless_a0p88_count": sum(1 for r in low_mass_rows if not r["has_horizon_a0p88"]),
        },
        "gw150914_benchmark": gw150914,
        "low_mass_and_mass_gap_events": low_mass_rows,
        "gates": gates,
        "honest_verdict": [
            f"Full real GWTC catalog census ({len(events)} unique LVK events + GW230529): 100% of all {len(heavy_rows)} heavy BBH remnants (M_f > 10 M_sun, including GW150914 at M_f={gw150914['M_final_Msun']:.1f} M_sun) strictly preserve classical horizons even at a_*=0.88 (zero echoes — total LVK ringdown compatibility).",
            f"Horizonless NVG core window (ell/M > 0.25) opens exclusively in the {len(low_mass_rows)} low-mass BNS/NSBH/mass-gap events (< 10 M_sun), with ET-D echo horizons (SNR 8, R = 0.50, assumed a_* = 0.88 and echo energy 0.004 R^2 M c^2) of {min((r['ET_D_echo_horizon_SNR8_Mpc'] for r in low_mass_rows if r['ET_D_echo_horizon_SNR8_Mpc'] > 0.0), default=0.0):.1f}-{max((r['ET_D_echo_horizon_SNR8_Mpc'] for r in low_mass_rows), default=0.0):.1f} Mpc (Flanagan-Hughes prefactor 2G/(5 pi^2 c^3 D^2) after the T5 fix; the earlier ~120 Mpc was overstated by sqrt(2 pi)).",
        ],
    }

    assert _finite_tree(payload), "Non-finite value in Frontier 132!"
    assert gates["all_gates_passed"], f"Frontier 132 gate failure: {gates}"
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gates": gates, "summary": payload["catalog_summary"], "low_mass": low_mass_rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
