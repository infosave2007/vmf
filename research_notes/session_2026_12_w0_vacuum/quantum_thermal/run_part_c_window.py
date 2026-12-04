#!/usr/bin/env python3
"""Hot metastability windows: T* where S3/T reaches the core threshold (t_U, V_core = 4 pi ell^3/3), and the EOS there.

MS dilaton (favourable variant) for E^1/4 = 517 and 250 MeV; quartic LO3/LO2s/AE_q/AE_g from part (b) rows."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qt_core as Q  # noqa: E402

src = (HERE / "run_part_c_ms.py").read_text()
src = src[:src.index("res = {\"c_FV\"")]
g = {"__file__": str(HERE / "run_part_c_ms.py"), "__name__": "cms"}
exec(compile(src, "cms", "exec"), g)
MSThermal, core_threshold = g["MSThermal"], g["core_threshold"]
OUT = HERE / "partial_part_c_window.json"
PI = math.pi
W0 = Q.W0
G_STAR = 25.25
t0 = time.time()


def ms_s3(ms, T):
    ext = ms.structure(T)
    maxima = [e for e in ext if e[0] == "max"]
    minima = [e for e in ext if e[0] == "min"]
    if not maxima:
        return None
    wb, vb = maxima[0][1], maxima[0][2]
    deeper = [m for m in minima if m[1] > wb and m[2] < 0]
    if not deeper:
        return None
    wt, vt = deeper[0][1], deeper[0][2]
    wesc = brentq(lambda w: ms.dV(w, T), wb, wt)
    cap = min(40.0 * wesc, wt)
    hh = 1e-3 * wb
    m2b = abs((ms.dV(wb + hh, T) - 2 * ms.dV(wb, T) + ms.dV(wb - hh, T)) / hh ** 2)
    grid = np.linspace(0.0, 1.02 * cap, 6001)
    Vs = CubicSpline(grid, [ms.dV(w, T) for w in grid])
    dVs = CubicSpline(grid, [ms.d1(w, T) if w > 0 else 0.0 for w in grid])
    m2t = (ms.dV(wt * 1.001, T) - 2 * ms.dV(wt, T) + ms.dV(wt * 0.999, T)) / (1e-3 * wt) ** 2 if cap == wt else None
    b = Q.bounce(lambda w: float(Vs(w)), lambda w: float(dVs(w)), wesc, cap, 3, wb, 1 / math.sqrt(m2b),
                 tol=1e-9, m2_true=m2t, rtol=1e-10, r_max_factor=3e3)
    return {"T": T, "S3_over_T": b["S"] / T, "virial_dev": b["S"] / b["S_virial"] - 1, "W_b": wb, "W_true": wt, "DeltaV": vt}


res = {}
for Elab, E, Tc in (("E517", Q.LAM * W0 ** 4 / 8, None), ("E250", 250.0 ** 4, None)):
    ms = MSThermal(E)
    prev = json.loads((HERE / "partial_part_c_ms.json").read_text())[Elab]
    Tc = prev["Tc_global_MeV"]
    ell = Q.hayward_scales(E)["ell_km"]
    rows = []
    for x in (0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995):
        T = x * Tc
        r = ms_s3(ms, T)
        if r is None:
            continue
        r["x"] = x
        r["need_core_tU"] = core_threshold(T, r["S3_over_T"], ell)
        rho_r = PI ** 2 / 30 * G_STAR * T ** 4
        r["one_plus_w"] = (4 / 3) * rho_r / (rho_r + E)
        rows.append(r)
        print(Elab, "T=%.2f S3/T=%.3f need=%.2f vir=%.1e 1+w=%.4f" % (T, r["S3_over_T"], r["need_core_tU"], r["virial_dev"], r["one_plus_w"]), flush=True)
    good = [r for r in rows if abs(r["virial_dev"]) < 1e-2]
    Tstar = None
    for r1, r2 in zip(good, good[1:]):
        f1, f2 = r1["S3_over_T"] - r1["need_core_tU"], r2["S3_over_T"] - r2["need_core_tU"]
        if f1 < 0 <= f2:
            Tstar = r1["T"] + (r2["T"] - r1["T"]) * (-f1) / (f2 - f1)
            break
    rho_r = PI ** 2 / 30 * G_STAR * Tstar ** 4 if Tstar else None
    res[Elab] = {"Tc_global_MeV": Tc, "ell_km_rho_E": ell, "rows": rows, "T_star_MeV": Tstar,
                 "window_MeV": [Tstar, Tc] if Tstar else None,
                 "one_plus_w_at_T_star": (4 / 3) * rho_r / (rho_r + E) if Tstar else None,
                 "rho_rad_over_E_at_T_star": rho_r / E if Tstar else None}
    OUT.write_text(json.dumps(res, indent=1, default=float))

# quartic: core threshold from part (b) rows
pb = json.loads((HERE / "partial_part_b.json").read_text())
ell_q = Q.hayward_scales(Q.LAM / 4 * W0 ** 4)["ell_km"]
U0 = pb["U_eff_0_S3ms"]
res["quartic"] = {}
for var, o in pb["variants"].items():
    rows = [r for r in o.get("S3_rows", []) if r.get("converged")]
    for r in rows:
        r["need_core_tU"] = core_threshold(r["T"], r["S3_over_T"], ell_q)
    Tstar = None
    for r1, r2 in zip(rows, rows[1:]):
        f1, f2 = r1["S3_over_T"] - r1["need_core_tU"], r2["S3_over_T"] - r2["need_core_tU"]
        if f1 < 0 <= f2:
            Tstar = r1["T"] + (r2["T"] - r1["T"]) * (-f1) / (f2 - f1)
            break
    rho_r = PI ** 2 / 30 * G_STAR * Tstar ** 4 if Tstar else None
    res["quartic"][var] = {"Tc_MeV": o["Tc_MeV"], "T_star_MeV": Tstar,
                           "window_fraction_(Tc-T*)/Tc": (o["Tc_MeV"] - Tstar) / o["Tc_MeV"] if Tstar else None,
                           "need_core_at_T_star": [r["need_core_tU"] for r in rows if Tstar and r["T"] >= Tstar][:1],
                           "one_plus_w_at_T_star": (4 / 3) * rho_r / (rho_r + U0) if Tstar else None}
    print(var, res["quartic"][var], flush=True)
res["wall_s"] = time.time() - t0
OUT.write_text(json.dumps(res, indent=1, default=float))
print("wall", res["wall_s"])
