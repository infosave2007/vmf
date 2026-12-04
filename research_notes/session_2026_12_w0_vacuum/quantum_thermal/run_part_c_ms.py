#!/usr/bin/env python3
"""Parts (b)+(c) for the Paper-2 Migdal-Shifman dilaton U_MS: thermal structure near W = 0 and bounces.

Zero-T one-loop in the D3 (scale-Ward-identity) scheme with nucleon + vector loops equals the tree U_MS exactly
(part a), so V(W,T) - V(0,T) = E y^4 (4 ln y - 1) + T^4/(2 pi^2) [3 dJ_B(q^2 W^2/T^2) - 8 dJ_F(g_s^2 W^2/T^2)]
('favourable' variant: scalar loops omitted).  The complete variant (scalar loops) is treated analytically at small W.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qt_core as Q  # noqa: E402

OUT = HERE / "partial_part_c_ms.json"
t_start = time.time()
PI = math.pi
W0, GS, QP = Q.W0, Q.G_S, Q.Q_PHI
G_STAR = 25.25
C_FV = QP ** 2 / 4 + GS ** 2 / 3

print("building J tables ...", flush=True)
JT = Q.JTables(umax=70.0, n_pos=3001)
JB0, JF0 = -PI ** 4 / 45, 7 * PI ** 4 / 360
print("tables done", time.time() - t_start, flush=True)


def dJB(y):
    return Q.J_B_highT(y, 3) - JB0 if y < 0.25 else float(JT.JB(y)) - JB0


def dJF(y):
    return Q.J_F_highT(y, 3) - JF0 if y < 0.25 else float(JT.JF(y)) - JF0


# table accuracy check at random points
rng = np.random.default_rng(1)
chk = []
for u in rng.uniform(0.5, 40.0, 12):
    y = u * u
    chk.append(max(abs(float(JT.JB(y)) - Q.J_B_quad(y)), abs(float(JT.JF(y)) - Q.J_F_quad(y))))
table_err = max(chk)
print("table max abs err", table_err, flush=True)


class MSThermal:
    def __init__(self, E):
        self.E = E

    def dV(self, W, T):
        if W <= 0:
            return 0.0
        y = W / W0
        tree = self.E * y ** 4 * (4 * math.log(y) - 1)
        if T <= 0:
            return tree
        T2 = T * T
        return tree + T2 * T2 / (2 * PI * PI) * (3 * dJB((QP * W) ** 2 / T2) - 8 * dJF((GS * W) ** 2 / T2))

    def d1(self, W, T):
        h = 1e-6 * W if W > 0 else 1e-12
        return (self.dV(W + h, T) - self.dV(max(W - h, 0.0), T)) / (W + h - max(W - h, 0.0))

    def structure(self, T):
        grid = np.geomspace(1e-4 * T, 1.3 * W0, 5000)
        vals = np.array([self.dV(w, T) for w in grid])
        ext = []
        for i in range(1, len(grid) - 1):
            if vals[i] >= vals[i - 1] and vals[i] > vals[i + 1]:
                r = minimize_scalar(lambda w: -self.dV(w, T), bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                                    options={"xatol": 1e-12 * grid[i]})
                ext.append(("max", float(r.x), float(self.dV(r.x, T))))
            if vals[i] <= vals[i - 1] and vals[i] < vals[i + 1]:
                r = minimize_scalar(lambda w: self.dV(w, T), bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                                    options={"xatol": 1e-12 * grid[i]})
                ext.append(("min", float(r.x), float(self.dV(r.x, T))))
        return ext


def core_threshold(T, S3T, ell_km):
    V_core = 4 * PI / 3 * (ell_km * 1e18 / Q.HBARC) ** 3       # MeV^-3
    return math.log(T ** 4 * V_core * Q.T_UNIVERSE_INV_MEV * max(S3T / (2 * PI), 1e-300) ** 1.5)


res = {"c_FV": C_FV, "g_star": G_STAR, "J_table_max_abs_err": table_err,
       "favourable_variant": "zero-T one-loop = tree U_MS (D3, part a); thermal nucleon (8) + vector (3) loops; scalar loops omitted"}
T_list = [1e-17, 1e-9, 1e-3, 0.1, 1.0, 10.0, 30.0, 50.0, 100.0, 200.0, 300.0, 400.0]
for Elab, E in (("E517", Q.LAM * W0 ** 4 / 8), ("E250", 250.0 ** 4)):
    ms = MSThermal(E)
    hs = Q.hayward_scales(E)
    rr = {"E_MeV4": E, "hayward_scales_rho_E": hs, "rows": []}
    # global transition: T at which V(W_true) = V(0)
    def gap(T):
        ext = [e for e in ms.structure(T) if e[0] == "min"]
        return min(e[2] for e in ext) if ext else 1.0
    try:
        Tc = brentq(gap, 50.0, 2000.0, xtol=1e-6)
    except ValueError as exc:
        Tc = None
        rr["Tc_error"] = repr(exc)
    rr["Tc_global_MeV"] = Tc
    print(Elab, "Tc", Tc, flush=True)
    for T in T_list:
        ext = ms.structure(T)
        row = {"T_MeV": T, "extrema": ext, "W0_local_min": None}
        h = 1e-3 * T
        curv = 2 * ms.dV(h, T) / h ** 2
        row["curvature_at_0_MeV2"] = curv
        row["curvature_at_0_over_cFV_T2"] = curv / (C_FV * T * T)
        row["W0_local_min"] = bool(curv > 0)
        maxima = [e for e in ext if e[0] == "max"]
        minima = [e for e in ext if e[0] == "min"]
        if row["W0_local_min"] and maxima:
            wb, vb = maxima[0][1], maxima[0][2]
            row["barrier_W_MeV"] = wb
            row["barrier_W_over_T"] = wb / T
            row["barrier_height_MeV4"] = vb
            row["barrier_height_over_T4"] = vb / T ** 4
            row["barrier_height_over_E"] = vb / E
            deeper = [m for m in minima if m[1] > wb]
            if deeper and deeper[0][2] < 0:
                wt, vt = deeper[0][1], deeper[0][2]
                row["true_min_W_MeV"] = wt
                row["DeltaV_true_MeV4"] = vt
                wesc = brentq(lambda w: ms.dV(w, T), wb, wt)
                cap = min(40.0 * wesc, wt)
                hh = 1e-3 * wb
                m2b = abs((ms.dV(wb + hh, T) - 2 * ms.dV(wb, T) + ms.dV(wb - hh, T)) / hh ** 2)
                grid = np.linspace(0.0, 1.02 * cap, 6001)
                Vs = CubicSpline(grid, [ms.dV(w, T) for w in grid])
                dVs = CubicSpline(grid, [ms.d1(w, T) if w > 0 else 0.0 for w in grid])
                m2t = None
                if cap == wt:
                    m2t = (ms.dV(wt * 1.001, T) - 2 * ms.dV(wt, T) + ms.dV(wt * 0.999, T)) / (1e-3 * wt) ** 2
                for d in (3, 4):
                    try:
                        b = Q.bounce(lambda w: float(Vs(w)), lambda w: float(dVs(w)), wesc, cap, d, wb, 1 / math.sqrt(m2b),
                                     tol=1e-9, m2_true=m2t, rtol=1e-10, r_max_factor=3e3)
                        row[f"bounce_O{d}"] = b
                    except Exception as exc:
                        row[f"bounce_O{d}"] = {"error": repr(exc)}
                if "S" in row["bounce_O3"]:
                    s3t = row["bounce_O3"]["S"] / T
                    row["S3_over_T"] = s3t
                    row["S3_over_T_needed_core_tU"] = core_threshold(T, s3t, hs["ell_km"])
                    row["S3_virial_dev"] = row["bounce_O3"]["S"] / row["bounce_O3"]["S_virial"] - 1
                if "S" in row["bounce_O4"]:
                    row["B4"] = row["bounce_O4"]["S"]
                    row["B4_virial_dev"] = row["bounce_O4"]["S"] / row["bounce_O4"]["S_virial"] - 1
                    row["B4_needed_vacuum"] = math.log(W0 ** 4 * Q.T_UNIVERSE_INV_MEV ** 4)
                    V_core = 4 * PI / 3 * (hs["ell_km"] * 1e18 / Q.HBARC) ** 3
                    row["B4_needed_core_tU_A_Wb4"] = math.log(wb ** 4 * V_core * Q.T_UNIVERSE_INV_MEV)
        # EOS of the W = 0 phase at this T
        rho_r = PI ** 2 / 30 * G_STAR * T ** 4
        row["one_plus_w_W0_phase"] = (4 / 3) * rho_r / (rho_r + E)
        rr["rows"].append(row)
        print(Elab, "T=%g" % T, "minW0=", row["W0_local_min"], "Wb/T=", row.get("barrier_W_over_T"), "Vb/T4=", row.get("barrier_height_over_T4"),
              "S3/T=", row.get("S3_over_T"), "need=", row.get("S3_over_T_needed_core_tU"), "B4=", row.get("B4"),
              "vir3=", row.get("S3_virial_dev"), "1+w=", row["one_plus_w_W0_phase"], flush=True)
        res[Elab] = rr
        OUT.write_text(json.dumps(res, indent=1, default=float))
    # complete variant (scalar loops): small-W thermal bracket c_FV + (kappa/12)(4 ln y + 1)
    kappa = 16 * E / W0 ** 4
    ystar = math.exp(-3 * C_FV / kappa - 0.25)
    rr["complete_variant_small_W"] = {
        "kappa_16E_over_W0^4": kappa,
        "thermal_curvature_bracket": "d2V_T/dW2 -> T^2 [c_FV + (kappa/12)(4 ln y + 1)] for |m_i(W)| << T (scalar masses m_h^2 + m_G^2 = kappa W0^2 y^2 (4 ln y + 1))",
        "bracket_negative_for_y_below": ystar, "W_star_MeV": ystar * W0,
        "statement": "the bracket -> -infinity as W -> 0 at every T > 0: with the scalar loops W = 0 is a maximum at every temperature; a shallow thermal minimum can sit at W ~ W* e^-1/2, and its decay runs through the same nucleon/vector thermal barrier as the favourable variant",
    }
    res[Elab] = rr
    OUT.write_text(json.dumps(res, indent=1, default=float))

res["wall_s"] = time.time() - t_start
OUT.write_text(json.dumps(res, indent=1, default=float))
print("wall", res["wall_s"])
