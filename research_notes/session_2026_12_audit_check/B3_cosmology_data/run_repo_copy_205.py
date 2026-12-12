#!/usr/bin/env python3
"""Same as run_repo_copy.py but writes into reruns_camb205/ (run without the private CAMB 1.6.0 path)."""
import importlib, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / "reruns_camb205"; OUT.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(HERE.parents[2] / "verification"))
name = sys.argv[1]; sys.argv = [name + ".py"] + sys.argv[2:]
mod = importlib.import_module(name)
for attr in dir(mod):
    if attr.startswith("DEFAULT_") and attr.endswith("_PATH") and isinstance(getattr(mod, attr), Path):
        setattr(mod, attr, OUT / getattr(mod, attr).name)
import camb; print("[camb]", camb.__version__, file=sys.stderr)
mod.main()
