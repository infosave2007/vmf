"""The fitted P of the map is the true root: phi_freeze solved with P larger by 1.5 and 3 gives the same freeze point (the switches then act later)."""
from cfit import *
M = json.load(open(HERE/"c6_map.json")); st = FITS["pd_dovekie_d1"]; out = {}
for k, r in M.items():
    if "P" in r and r["alpha"] in (1e-6, 1e-14, 1e-20):
        v = [float(early(st, r["P"]+d, r["m"], r["alpha"], r["R0_over_hbar"]*HB(2.2e16), .5, 1.30907, 2.2e16, {**SHAPES[MAIN], "C": r["C"]})[0]["phi_freeze"]) for d in (0, 1.5, 3)]; out[k] = v; print(k, v, flush=True)
json.dump(out, open(HERE/"c14_root_check.json", "w"), indent=0)
