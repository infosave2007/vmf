#!/usr/bin/env python3
"""N2b (informational): E(r) of prograde circular orbits for a Kerr-Hayward object just above the
horizon threshold (horizonless). Shows whether the efficiency is bounded by the 'limit curve'."""
import json, sys
from pathlib import Path
import importlib.util, mpmath as mp
here = Path(__file__).resolve().parent
src = (here/"n2_kh_spin.py").read_text().split("f = lambda x: None if x is None else float(x)")[0]
ns = {"__file__": str(here/"n2_kh_spin.py")}
exec(compile(src, "n2_kh_spin_head", "exec"), ns)   # own code, definitions only
energy, a_hor, L_of, metric = ns["energy"], ns["a_hor"], ns["L_of"], ns["metric"]
out = {}
for M, fac in [(10, "1.01"), (5, "1.05"), (3, "1.2")]:
    L = L_of(M); ah, rdeg = a_hor(L); a = ah*mp.mpf(fac)
    rows = []
    for r in ["6", "4", "3", "2", "1.5", "1.2", "1.1", "1.0", "0.9", "0.8", "0.7", "0.6", "0.55", "0.52", "0.5", "0.4", "0.3", "0.2", "0.1"]:
        r = mp.mpf(r)
        gtt, gtp, gpp, dgtt, dgtp, dgpp = metric(r, a, L)
        disc = dgtp*dgtp - dgtt*dgpp
        E = energy(r, a, L)
        Delta = r*r - 2*r*ns["m_of"](r, L) + a*a
        rows.append({"r": float(r), "E": None if E is None else float(E), "disc": float(disc), "g_tt": float(gtt), "Delta": float(Delta)})
    out[f"M{M}_a{fac}ahor"] = {"L": float(L), "a_hor": float(ah), "r_deg": float(rdeg), "a": float(a), "profile": rows}
    print(M, fac, "a_hor", float(ah), "r_deg", float(rdeg))
    for x in rows: print("  r=%.2f E=%s gtt=%.3f Delta=%.4f disc=%.3g" % (x["r"], "None" if x["E"] is None else "%.4f" % x["E"], x["g_tt"], x["Delta"], x["disc"]))
# Kerr naked-singularity control (ell = 0, a = 1.01): known E_ISCO < 0 for 1 < a < sqrt(32/27)
rows = []
for r in ["2", "1.5", "1.2", "1.0", "0.9", "0.8", "0.7", "0.6"]:
    E = energy(mp.mpf(r), mp.mpf("1.01"), mp.mpf(0)); rows.append({"r": float(r), "E": None if E is None else float(E)})
out["kerr_control_a1p01"] = rows
print("Kerr a=1.01:", rows)
(here/"n2b_horizonless_profile.json").write_text(json.dumps(out, indent=1))
