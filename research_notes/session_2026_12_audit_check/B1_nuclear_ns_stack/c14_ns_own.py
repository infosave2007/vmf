#!/usr/bin/env python3
"""Own nuclear-matter + neutron-star recomputation for the NVG-Bridge8 winner and the five RMF sets.
Parameters of NVG winner come from repo calibration (c11 json); all physics below is own code (own_rmf.py)."""
import json, math, os, sys, time
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import own_rmf as o

fp = json.load(open(os.path.join(HERE, "c11_w_field.json")))["winner_params_recomputed"]
OUT = {}
nvg = o.nvg_state_factory(fp)
nvg_fr = o.nvg_state_factory(fp, freezeW=True)
OUT["NVG_saturation_own"] = o.saturation(nvg)
OUT["NVG_saturation_own_frozenW_no_recal"] = o.saturation(nvg_fr)
print("NVG sat", OUT["NVG_saturation_own"]); print("NVG sat frozenW", OUT["NVG_saturation_own_frozenW_no_recal"])
# causality / cs2 in SNM-free beta matter up to 10 n0 computed inside star_summary
stars = {}
t0 = time.time()
stars["NVG-Bridge8 (join n=0.075)"] = o.star_summary(nvg, n_start=0.075, n_max=1.6)
print(time.time() - t0, "NVG", stars["NVG-Bridge8 (join n=0.075)"])
stars["NVG-Bridge8 (join n=0.0785)"] = o.star_summary(nvg, n_start=0.0785, n_max=1.6)
stars["NVG-Bridge8 (join n=0.09)"] = o.star_summary(nvg, n_start=0.09, n_max=1.6)
stars["NVG-Bridge8 (join n=0.0785, crust mask 1.0)"] = o.star_summary(nvg, n_start=0.0785, n_max=1.6, join_frac=1.0)
stars["NVG frozen W (no recal, join 0.0785)"] = o.star_summary(nvg_fr, n_start=0.0785, n_max=1.6)
for k in list(stars)[1:]: print(k, stars[k])
for name, par in o.SETS.items():
    st = lambda a, b, par=par: o.rmf_state(par, a, b)
    try:
        stars[name] = o.star_summary(st, n_start=0.075, n_max=1.45)
    except Exception as e:
        stars[name] = {"error": repr(e)}
    print(name, stars[name])
OUT["stars_own"] = stars
json.dump(OUT, open(os.path.join(HERE, "c14_ns_own.json"), "w"), indent=1, default=float)
