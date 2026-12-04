"""NVG-Bench: Open-source multi-scale verification benchmark for covariant RMF and two-condensate EOS models."""

from __future__ import annotations

import os

for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

from .models import CovariantModelSpec, get_builtin_model, list_builtin_models
from .suite import GATE_NAMES, run_benchmark, run_benchmark_suite

__all__ = [
    "CovariantModelSpec",
    "GATE_NAMES",
    "get_builtin_model",
    "list_builtin_models",
    "run_benchmark",
    "run_benchmark_suite",
]
