"""Command-line entry point for NVG-Bench (python3 -m nvg_bench)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .models import list_builtin_models
from .suite import run_benchmark, run_benchmark_suite


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NVG-Bench: 10-Test Standardized Covariant EOS Benchmark")
    parser.add_argument("--models", nargs="*", default=None, help=f"Built-in models to run (default: all: {list_builtin_models()})")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    rows = run_benchmark_suite(args.models) if args.models is None else [run_benchmark(m) for m in args.models]
    text = json.dumps({"benchmark": "nvg_bench", "results": rows}, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
        print(f"WROTE_NVG_BENCH: {args.output}")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
