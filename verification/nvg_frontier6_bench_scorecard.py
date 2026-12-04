#!/usr/bin/env python3
"""Frontier 6: NVG-Bench 10-Test Multi-Scale Scorecard Across All 6 Covariant EOS Sets.

Executes the reusable ``nvg_bench`` package across NVG-Bridge8 and all 5 classic
Chen-Piekarewicz / Lalazissis / Fattoyev RMF models (NL3, FSUGold, IU-FSU, FSUGold2,
FSUGarnet) on one uniform 10-gate pipeline from vacuum stability and finite nuclei
to GW170817, FFM conformality, BNS post-merger thermal index, and RHIC BES cumulants.

SPEC-v2 fail-closed audit: evidence_weight = 0.0, observed_likelihood = None.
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

for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import nvg_bench  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier6_bench_scorecard_results.json"

SCHEMA_VERSION = "nvg_frontier6_bench_scorecard.v1"
FRONTIER_ID = "FRONTIER6_NVG_BENCH_OPEN_SUITE_SCORECARD"
STATUS_PASS = "PASS_NVG_BENCH_10_GATE_MULTI_MODEL_SCORECARD_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0


class Frontier6Error(ValueError):
    """Fail-closed error in Frontier 6."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, Mapping):
        return all(_finite_tree(k) and _finite_tree(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_finite_tree(v) for v in obj)
    return False


def build_result() -> dict[str, Any]:
    rows = nvg_bench.run_benchmark_suite()
    by_model = {r["model"]: r for r in rows}
    nvg_row = by_model["NVG-Bridge8"]
    other_max = max(r["gates_passed"] for k, r in by_model.items() if k != "NVG-Bridge8")

    # Strip non-deterministic wall-clock runtime from canonical validation tree while recording inside runtime_telemetry
    canonical_rows = []
    runtimes = {}
    for r in rows:
        runtimes[r["model"]] = r["runtime_seconds"]
        rcopy = dict(r)
        rcopy.pop("runtime_seconds", None)
        canonical_rows.append(rcopy)

    gates = {
        "G1_all_six_models_evaluated": bool(len(rows) == 6),
        "G2_nvg_bridge8_clears_all_10_gates": bool(nvg_row["gates_passed"] == 10),
        "G3_nvg_strictly_outperforms_all_5_rmfs": bool(nvg_row["gates_passed"] > other_max),
        "all_gates_passed": False,
    }
    gates["all_gates_passed"] = all(v for k, v in gates.items() if k != "all_gates_passed")
    if not gates["all_gates_passed"]:
        raise Frontier6Error(f"Frontier 6 gate failure: {gates}")

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS,
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "gate_names": list(nvg_bench.GATE_NAMES),
        "scorecard": canonical_rows,
        "runtime_seconds_by_model": runtimes,
        "gates": gates,
        "honest_caveats": [
            "evidence_weight = 0.0: multi-scale mathematical, microphysical, and in-sample/forward consistency benchmark suite across 6 models.",
            "G6 distinguishes zero finite-nucleus refitting (k_fin_nuc = 0) from standard RMF parameterizations calibrated to finite nuclear masses and radii.",
        ],
    }


def validate_artifact(path: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not path.exists():
        return False, [f"Artifact missing: {path}"]
    raw = path.read_text(encoding="utf-8")
    loaded = json.loads(raw)
    if loaded.get("evidence_weight") != 0.0:
        errors.append("evidence_weight must be 0.0")
    if loaded.get("source_sha256") != _sha256(SOURCE_PATH):
        errors.append("source_sha256 mismatch")
    if raw != _canonical_json(loaded):
        errors.append("Non-canonical JSON")
    if not _finite_tree(loaded):
        errors.append("Non-finite numbers")
    if not loaded.get("gates", {}).get("all_gates_passed", False):
        errors.append("all_gates_passed is not True")
    expected = build_result()
    for r_act, r_exp in zip(loaded["scorecard"], expected["scorecard"]):
        if r_act["model"] != r_exp["model"] or r_act["gates_passed"] != r_exp["gates_passed"]:
            errors.append(f"Scorecard mismatch for {r_exp['model']}")
        if abs(r_act["neutron_star"]["M_max_Msun"] - r_exp["neutron_star"]["M_max_Msun"]) > 1.0e-6:
            errors.append(f"M_max mismatch for {r_exp['model']}")
    return len(errors) == 0, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--validate", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.validate is not None:
        ok, errs = validate_artifact(args.validate)
        print(json.dumps({"valid": ok, "errors": errs}, indent=2))
        return 0 if ok else 1
    res = build_result()
    txt = _canonical_json(res)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(txt, encoding="utf-8")
        print(f"WROTE_FRONTIER6_JSON: {args.output}")
    else:
        print(txt, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
