#!/usr/bin/env python3
"""Part (b)+(c) for the quartic U: finite-T effective potential, transition, nucleation, astrophysical reach."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qt_core as Q  # noqa: E402

OUT = HERE / "partial_part_b.json"
t_start = time.time()
PI = math.pi
W0, LAM, GS, QP, GOM = Q.W0, Q.LAM, Q.G_S, Q.Q_PHI, Q.G_OM
K64 = Q.K64
G_STAR = 25.25
G_STAR_QGP = 61.75

c_coef = LAM / 3 + QP ** 2 / 4 + GS ** 2 / 3
c_parts = {"scalar_lambda_over_3": LAM / 3, "vector_q2_over_4": QP ** 2 / 4, "nucleon_gs2_over_3": GS ** 2 / 3}
E3 = 3 * QP ** 3 / (12 * PI)
E2 = 2 * QP ** 3 / (12 * PI)

# ---------------------------------------------------------------- T = 0 one-loop (S3, Goldstone 'ms' so that thermal logs cancel)
tree = Q.quartic()
mh = math.sqrt(2 * LAM) * W0
L1 = Q.OneLoop(tree, Q.species_list(tree, goldstone="ms"), "S3", mu=mh)
a2, a4 = L1.coef["a2"], L1.coef["a4"]
mu2 = mh * mh

# series coefficients beyond y^2 ln y (Dolan-Jackiw, validated in V3), precomputed
_CB = [-2 * PI ** 3.5 * (-1) ** l * float(mp.zeta(2 * l + 1)) / math.factorial(l + 2) * math.gamma(l + 0.5) / (4 * PI * PI) ** (l + 2)
       for l in range(1, 4)]
_CF = [-(PI ** 3.5 / 4) * (-1) ** l * float(mp.zeta(2 * l + 1)) / math.factorial(l + 2) * (1 - 2.0 ** (-2 * l - 1)) * math.gamma(l + 0.5) / (PI * PI) ** (l + 2)
       for l in range(1, 4)]


def ser_B(y):
    return _CB[0] * y ** 3 + _CB[1] * y ** 4 + _CB[2] * y ** 5


def ser_F(y):
    return _CF[0] * y ** 3 + _CF[1] * y ** 4 + _CF[2] * y ** 5


# species: (name, n, sign, c_MS, m2(W), zero_mode_Pi_coefficient or None)
def m2_h(W): return LAM * (3 * W * W - W0 * W0)
def m2_G(W): return LAM * (W * W - W0 * W0)
def m2_A(W): return (QP * W) ** 2
def m2_N(W): return (GS * W) ** 2


class ThermalQuartic:
    """V(W,T) - V(0,T) for the quartic with one of the declared variants."""

    def __init__(self, variant: str):
        self.variant = variant
        if variant == "LO3":
            self.c, self.E = c_coef, E3
        elif variant == "LO2s":
            self.c, self.E = c_coef - QP ** 2 / 12, E2
        elif variant in ("AE_q", "AE_g"):
            self.PiL = (QP ** 2 + (2 * GOM ** 2 if variant == "AE_g" else 0.0)) / 3   # x T^2
            self.Pis = c_coef
        else:
            raise ValueError(variant)

    def dV(self, W: float, T: float) -> float:
        if self.variant.startswith("LO"):
            return LAM / 4 * W * W * (W * W - 2 * W0 * W0) + 0.5 * self.c * T * T * W * W - self.E * T * W ** 3
        # complete one-loop high-T expansion + Arnold-Espinosa daisy (differences taken term by term)
        tot = LAM / 4 * W * W * (W * W - 2 * W0 * W0) + a2 * W * W + a4 * W ** 4
        T2 = T * T
        lb = math.log(math.exp(Q.LN_AB) * T2 / mu2)
        lf = math.log(math.exp(Q.LN_AF) * T2 / mu2)
        pref = T2 * T2 / (2 * PI * PI)
        for name, n, sgn, cms, m2f in (("N", 8, -1, 1.5, m2_N), ("A", 3, 1, 5 / 6, m2_A), ("h", 1, 1, 1.5, m2_h), ("G", 1, 1, 1.5, m2_G)):
            mW, m0 = m2f(W), m2f(0.0)
            dm4 = (mW - m0) * (mW + m0)
            if sgn < 0:
                tot += -n * K64 * dm4 * (lf - cms) + n * T2 * (mW - m0) / 48 - n * pref * (ser_F(mW / T2) - ser_F(m0 / T2))
            else:
                tot += n * K64 * dm4 * (lb - cms) + n * T2 * (mW - m0) / 24 + n * pref * (ser_B(mW / T2) - ser_B(m0 / T2))
        # zero-mode cubic terms
        cub = lambda x: max(x, 0.0) ** 1.5
        tot += -(T / (12 * PI)) * 2 * (cub(m2_A(W)) - cub(m2_A(0.0)))                                       # transverse
        tot += -(T / (12 * PI)) * (cub(m2_A(W) + self.PiL * T2) - cub(m2_A(0.0) + self.PiL * T2))            # longitudinal
        for m2f in (m2_h, m2_G):
            tot += -(T / (12 * PI)) * (cub(m2f(W) + self.Pis * T2) - cub(m2f(0.0) + self.Pis * T2))
        return tot

    def dVdW(self, W, T):
        h = 1e-5 * max(abs(W), 1.0)
        return (self.dV(W + h, T) - self.dV(W - h, T)) / (2 * h)

    def curv0(self, T):
        h = 1e-2
        return 2 * self.dV(h, T) / h ** 2

    def broken_min(self, T, wmax=None):
        wmax = wmax or 1.2 * W0
        grid = np.geomspace(0.05, wmax, 3000)
        vals = np.array([self.dV(w, T) for w in grid])
        loc = [i for i in range(1, len(grid) - 1) if vals[i] <= vals[i - 1] and vals[i] < vals[i + 1]]
        if not loc:
            return None
        i = min(loc, key=lambda k: vals[k])      # interior local minimum (the broken phase)
        r = minimize_scalar(lambda w: self.dV(w, T), bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": 1e-10 * grid[i]})
        wmin = float(r.x)
        # make sure there is a barrier between 0 and wmin when 0 is a local minimum
        return wmin, float(self.dV(wmin, T))

    def barrier(self, T, wmin):
        r = minimize_scalar(lambda w: -self.dV(w, T), bounds=(1e-6, wmin), method="bounded", options={"xatol": 1e-10})
        return float(r.x), float(self.dV(r.x, T))


def analyse_variant(var: str) -> dict:
    th = ThermalQuartic(var)
    out = {"variant": var}
    # T0: curvature at 0 vanishes
    T0 = brentq(th.curv0, 100.0, 5000.0, xtol=1e-9)
    out["T0_MeV"] = T0
    # T1: broken minimum disappears (above T0 the broken min exists until T1)
    def has_broken(T):
        bm = th.broken_min(T, wmax=min(1.2 * W0, 3.0 * T))
        if bm is None:
            return -1.0
        wmin, vmin = bm
        wb, vb = th.barrier(T, wmin)
        return 1.0 if (vb > 1e-9 * abs(vmin) + 1e-12 and wmin > 1e-3) else -1.0
    lo, hi = T0 * (1 + 1e-9), T0 * 1.2
    if has_broken(hi) > 0:
        hi = T0 * 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if has_broken(mid) > 0:
            lo = mid
        else:
            hi = mid
    T1 = 0.5 * (lo + hi)
    out["T1_MeV"] = T1

    def dmin(T):
        bm = th.broken_min(T, wmax=min(1.2 * W0, 3.0 * T))
        return bm[1] if bm else 1.0
    Tc = brentq(dmin, T0 * (1 + 1e-9), T1 * (1 - 1e-9), xtol=1e-10)
    wc, _ = th.broken_min(Tc, wmax=min(1.2 * W0, 3.0 * Tc))
    out["Tc_MeV"] = Tc
    out["Wc_MeV"] = wc
    out["Wc_over_Tc"] = wc / Tc
    out["window_(Tc-T0)/Tc"] = (Tc - T0) / Tc
    # latent heat L = Tc d/dT [V(Wc,T) - V(0,T)] (envelope theorem)
    dT = 1e-4 * Tc
    out["latent_heat_MeV4"] = Tc * (th.dV(wc, Tc + dT) - th.dV(wc, Tc - dT)) / (2 * dT)
    out["latent_heat_over_Tc4"] = out["latent_heat_MeV4"] / Tc ** 4
    out["latent_heat_over_rho_c"] = out["latent_heat_MeV4"] / tree.U0
    rho_rad = PI ** 2 / 30 * G_STAR * Tc ** 4
    out["latent_heat_over_rho_rad(Tc)"] = out["latent_heat_MeV4"] / rho_rad
    wb, vb = th.barrier(Tc, wc)
    out["barrier_at_Tc"] = {"W_MeV": wb, "height_MeV4": vb, "height_over_rho_c": vb / tree.U0}
    # analytic LO cross-check
    if var.startswith("LO"):
        D = th.c / 2
        T0a = W0 * math.sqrt(LAM / th.c)
        out["analytic"] = {"T0": T0a, "Tc": T0a / math.sqrt(1 - th.E ** 2 / (LAM * D)), "Wc_over_Tc": 2 * th.E / LAM,
                           "L": 8 * th.E ** 2 / LAM ** 2 * (D - th.E ** 2 / LAM) * (T0a / math.sqrt(1 - th.E ** 2 / (LAM * D))) ** 4}
    return out, th


def s3_over_T(th: ThermalQuartic, T: float):
    from scipy.interpolate import CubicSpline
    bm = th.broken_min(T, wmax=min(1.2 * W0, 3.0 * T))
    wmin, vmin = bm
    if vmin >= 0:
        return None
    wb, vb = th.barrier(T, wmin)
    wesc = brentq(lambda w: th.dV(w, T), wb, wmin)
    h = 1e-3 * wmin
    m2t = (th.dV(wmin + h, T) - 2 * th.dV(wmin, T) + th.dV(wmin - h, T)) / h ** 2
    m2b = abs((th.dV(wb + h, T) - 2 * th.dV(wb, T) + th.dV(wb - h, T)) / h ** 2)
    # spline the potential on [0, 1.05 wmin] (exact values; the bounce stays inside this range)
    grid = np.linspace(0.0, 1.05 * wmin, 6001)
    Vs = CubicSpline(grid, [th.dV(w, T) for w in grid])
    dVs = CubicSpline(grid, [th.dVdW(w, T) if w > 0 else 0.0 for w in grid])
    b = Q.bounce(lambda w: float(Vs(w)), lambda w: float(dVs(w)), wesc, wmin, 3, wmin, 1 / math.sqrt(m2b),
                 tol=1e-9, m2_true=m2t, rtol=1e-10, r_max_factor=3e3)
    b["T"] = T
    b["S3_over_T"] = b["S"] / T
    b["W_min"] = wmin
    b["W_barrier"] = wb
    b["barrier_height"] = vb
    b["DeltaV"] = vmin
    # thin-wall estimate: sigma from the Tc-like profile at this T, S3 = 16 pi sigma^3/(3 DeltaV^2)
    ws = np.linspace(0.0, wmin, 4001)
    vv = np.array([max(th.dV(w, T) - vmin * w / wmin, 0.0) for w in ws])     # tilt removed linearly
    sigma = float(np.trapz(np.sqrt(2 * vv), ws))
    b["thin_wall_S3_over_T"] = 16 * PI * sigma ** 3 / (3 * vmin ** 2) / T
    return b


def nucleation_rhs(T, S3T, gstar):
    H = math.sqrt(8 * PI * Q.G_N_MEV / 3 * PI ** 2 / 30 * gstar * T ** 4)
    return 4 * math.log(T / H) + 1.5 * math.log(max(S3T / (2 * PI), 1e-30))


res = {"c": c_coef, "c_parts": c_parts, "E3_three_polarisations": E3, "E2_transverse_only": E2,
       "Debye_mass_over_T": {"q_only": math.sqrt(QP ** 2 / 3), "with_nucleons_g_omega": math.sqrt((QP ** 2 + 2 * GOM ** 2) / 3)},
       "alpha_omega": GOM ** 2 / (4 * PI),
       "T0_LO_analytic_MeV": W0 * math.sqrt(LAM / c_coef),
       "S3ms_counterterms": L1.coef, "U_eff_0_S3ms": L1.Vf(0.0), "U_eff''(0)_S3ms": L1.curvature_at_zero(),
       "g_star": G_STAR}
print("c =", c_coef, c_parts, "E3", E3, "E2", E2, "T0_LO", res["T0_LO_analytic_MeV"])
OUT.write_text(json.dumps(res, indent=1, default=float))

res["variants"] = {}
ths = {}
for var in ("LO3", "LO2s", "AE_q", "AE_g"):
    try:
        out, th = analyse_variant(var)
    except Exception as exc:  # report, do not hide
        out, th = {"variant": var, "error": repr(exc)}, None
    res["variants"][var] = out
    ths[var] = th
    print(var, time.time() - t_start, {k: v for k, v in out.items() if k in ("T0_MeV", "T1_MeV", "Tc_MeV", "Wc_over_Tc", "latent_heat_over_Tc4", "window_(Tc-T0)/Tc", "error")})
    OUT.write_text(json.dumps(res, indent=1, default=float))

# ---------------------------------------------------------------- nucleation (O(3) thermal bounce) per variant
for var, th in ths.items():
    out = res["variants"][var]
    if th is None or "Tc_MeV" not in out:
        continue
    T0, Tc = out["T0_MeV"], out["Tc_MeV"]
    xs = [0.5, 0.8, 0.9, 0.95, 0.97, 0.98, 0.985, 0.99, 0.995, 0.998]
    rows = []
    for x in xs:
        T = T0 + x * (Tc - T0)
        try:
            b = s3_over_T(th, T)
        except Exception as exc:
            b = {"T": T, "error": repr(exc)}
        if b:
            b["x"] = x
            if "S3_over_T" in b:
                b["nucleation_rhs_gstar25"] = nucleation_rhs(T, b["S3_over_T"], G_STAR)
                b["converged"] = bool(abs(b["S"] / b["S_virial"] - 1) < 1e-2 and b["S"] > 0)
            rows.append(b)
            print(var, "x=%.3f T=%.4f S3/T=%s thin=%s rhs=%s vir=%s" % (x, T, b.get("S3_over_T"), b.get("thin_wall_S3_over_T"), b.get("nucleation_rhs_gstar25"),
                                                               (b["S"] / b["S_virial"] - 1) if "S" in b else None))
        out["S3_rows"] = rows
        OUT.write_text(json.dumps(res, indent=1, default=float))
    ok = [r for r in rows if "S3_over_T" in r and r.get("converged")]
    # T_n: S3/T = rhs (interpolate in x)
    Tn = None
    for r1, r2 in zip(ok, ok[1:]):
        f1 = r1["S3_over_T"] - r1["nucleation_rhs_gstar25"]
        f2 = r2["S3_over_T"] - r2["nucleation_rhs_gstar25"]
        if f1 * f2 <= 0:
            Tn = r1["T"] + (r2["T"] - r1["T"]) * f1 / (f1 - f2)
            break
    if Tn is None and ok and ok[0]["S3_over_T"] > ok[0]["nucleation_rhs_gstar25"]:
        Tn = T0   # spinodal: barrier vanishes before nucleation
    out["T_n_MeV"] = Tn
    out["supercooling_(Tc-Tn)/Tc"] = (Tc - Tn) / Tc if Tn else None
    if Tn:
        out["U0_over_rho_rad_at_Tn"] = L1.Vf(0.0) / (PI ** 2 / 30 * G_STAR * Tn ** 4)
    OUT.write_text(json.dumps(res, indent=1, default=float))

# ---------------------------------------------------------------- early universe: is there a de Sitter era?
U0 = L1.Vf(0.0)
eu = {}
for var, out in res["variants"].items():
    if "Tc_MeV" not in out:
        continue
    Tc, T0 = out["Tc_MeV"], out["T0_MeV"]
    rr = {}
    for lab, T in (("Tc", Tc), ("T0", T0)):
        for gl, g in (("g25", G_STAR), ("g62", G_STAR_QGP)):
            rho_r = PI ** 2 / 30 * g * T ** 4
            w = (rho_r / 3 - U0) / (rho_r + U0)
            rr[f"{lab}_{gl}"] = {"T_MeV": T, "U0_over_rho_rad": U0 / rho_r, "w_of_W0_phase": w, "one_plus_w": 1 + w}
    eu[var] = rr
res["early_universe"] = eu
T_eq = (30 * U0 / (PI ** 2 * G_STAR)) ** 0.25
res["vacuum_radiation_equality_T_MeV"] = {"g25": T_eq, "g62": (30 * U0 / (PI ** 2 * G_STAR_QGP)) ** 0.25,
                                          "note": "a de Sitter (vacuum dominated) W = 0 era needs supercooling below this T; the spinodal T0 is above it"}

# ---------------------------------------------------------------- astrophysical reach
Tc_lo = res["variants"]["LO3"]["Tc_MeV"]
Tc_all = [v["Tc_MeV"] for v in res["variants"].values() if "Tc_MeV" in v]
hs = Q.hayward_scales(tree.U0)
astro = {
    "Tc_range_MeV": [min(Tc_all), max(Tc_all)],
    "core_collapse_T_MeV": [30, 100],
    "ratio_Tc_over_T_SN": [min(Tc_all) / 100.0, max(Tc_all) / 30.0],
    "Hayward_core_Gibbons_Hawking_T_MeV": hs["T_GH_MeV"],
    "thermal_core_at_rho_c_T_MeV": {"g25": (30 * tree.U0 / (PI ** 2 * G_STAR)) ** 0.25, "g62": (30 * tree.U0 / (PI ** 2 * G_STAR_QGP)) ** 0.25},
    "rho_rad(Tc)/rho_c": {"g25": PI ** 2 / 30 * G_STAR * min(Tc_all) ** 4 / tree.U0, "g62": PI ** 2 / 30 * G_STAR_QGP * min(Tc_all) ** 4 / tree.U0},
}
# degenerate relativistic baryon matter compressed to rho_c: mu = (8 pi^2 rho/g)^(1/4), T = (s/n) mu / pi^2
for g, lab in ((2, "neutron_matter"), (4, "symmetric_matter")):
    mu = (8 * PI ** 2 * tree.U0 / g) ** 0.25
    astro[f"adiabatic_collapse_to_rho_c_{lab}"] = {"mu_MeV": mu, "T_for_s=1_MeV": mu / PI ** 2, "T_for_s=2_MeV": 2 * mu / PI ** 2,
                                                   "s_per_baryon_needed_for_Tc": PI ** 2 * min(Tc_all) / mu}
res["astrophysics"] = astro
res["hayward_scales_tree"] = hs
res["wall_s"] = time.time() - t_start
OUT.write_text(json.dumps(res, indent=1, default=float))
print(json.dumps({k: res[k] for k in ("early_universe", "vacuum_radiation_equality_T_MeV", "astrophysics")}, indent=1, default=float))
print("wall", res["wall_s"])
