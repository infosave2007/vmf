#!/usr/bin/env python3
"""Run a repo frontier script without touching tracked files.

The module is imported from verification/, every module-level DEFAULT_*_PATH
is redirected into this directory (reruns/), then main() is called.
Input paths (other *_RESULTS_PATH, data bundles) stay read-only.
Usage: python run_repo_copy.py <module_name> [args passed to script]
"""
import importlib, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VER = HERE.parents[2] / "verification"
OUT = HERE / "reruns"
OUT.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(VER))
name = sys.argv[1]
sys.argv = [name + ".py"] + sys.argv[2:]
mod = importlib.import_module(name)
for attr in dir(mod):
    if attr.startswith("DEFAULT_") and attr.endswith("_PATH"):
        p = getattr(mod, attr)
        if isinstance(p, Path):
            setattr(mod, attr, OUT / p.name)
            print(f"[redirect] {attr} -> {OUT / p.name}", file=sys.stderr)
try:
    import camb
    print(f"[camb] {camb.__version__}", file=sys.stderr)
except Exception as exc:  # pragma: no cover
    print(f"[camb] not importable: {exc}", file=sys.stderr)
t0 = time.time()
rc = mod.main()
print(f"[done] rc={rc} wall={time.time()-t0:.1f}s", file=sys.stderr)
