#!/usr/bin/env python3
"""Part (a): one-loop Coleman-Weinberg potential near W = 0 for the quartic U and the Paper-2 dilaton U_MS."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qt_core as Q  # noqa: E402

OUT = HERE / "partial_part_a.json"
t0 = time.time()
W0 = Q.W0
K = 8 * Q.K64 * Q.M_N ** 4          # nucleon: 8 M_N^4/(64 pi^2)
KA = 3 * Q.K64 * Q.M_OM ** 4        # vector: 3 m_om^4/(64 pi^2)
B_FV = Q.K64 * (3 * Q.Q_PHI ** 4 - 8 * Q.G_S ** 4)   # coefficient of W^4 ln(W^2) from nucleon + vector at small W


def analyse(label, L: Q.OneLoop, wmax=1.5 * W0):
    U0mp = L.V(mp.mpf(0))
    f = lambda w: float(L.V(mp.mpf(w)) - U0mp)      # U_eff(W) - U_eff(0), differences taken at 40 digits
    pts, grid, vals = Q.stationary_points(f, wmax, n=4000, wmin=0.05)
    for p in pts:
        p["U_minus_U0_MeV4"] = p.pop("U_MeV4")
    U0 = float(U0mp)
    rec = {"label": label, "tree": L.tree.name, "scheme": L.scheme, "species": [s.name for s in L.species],
           "mu_MeV": math.sqrt(L.mu2), "counterterms": L.coef,
           "U_eff_0_MeV4": U0, "U_eff_0_over_tree": U0 / L.tree.U0,
           "U_eff_W0_MeV4": L.Vf(W0), "U_eff_prime_W0": L.dV(W0, 1), "U_eff_2nd_W0_MeV2": L.dV(W0, 2),
           "tree_2nd_W0_MeV2": float(L.tree.U2(mp.mpf(W0))),
           "stationary_points": pts, "ImV_at_0_MeV4": L.imag_at(0.0) if L.tree.name.startswith("quartic") else 0.0}
    if L.scheme == "T4":
        rec["U_eff_slope_at_0plus_MeV3"] = L.slope_at_zero_plus()
        rec["note"] = "T4 contains odd powers of W: W = 0 is a corner (non-zero slope), not a stationary point"
        rec["W0_is_local_min_at_0"] = rec["U_eff_slope_at_0plus_MeV3"] > 0
    else:
        c0 = L.curvature_at_zero()
        rec["U_eff_2nd_at_0_MeV2"] = c0
        rec["tachyon_mass_at_0_MeV"] = math.sqrt(-c0) if c0 < 0 else 0.0
        rec["tree_2nd_at_0_MeV2"] = float(L.tree.U2(mp.mpf(0)))
        # sign of U_eff - U_eff(0) at small W (decides for degenerate curvature)
        small = [1e-3, 1e-2, 0.1, 1.0, 10.0, 50.0]
        rec["U_eff_minus_U0_small_W"] = {str(w): f(w) for w in small}
        rec["W0_is_local_min_at_0"] = bool(c0 > 1e-6 or (abs(c0) <= 1e-6 and all(f(w) > 0 for w in small[:3])))
    # barrier if W = 0 is a local minimum: first max on (0, ...)
    maxima = [p for p in pts if p["type"] == "max"]
    rec["barrier"] = ({"W_MeV": maxima[0]["W_MeV"], "height_MeV4": maxima[0]["U_minus_U0_MeV4"]}
                      if rec["W0_is_local_min_at_0"] and maxima else None)
    return rec


res: dict = {"B_FV_coeff_W4_lnW2": B_FV, "K_nucleon_MeV4": K, "K_vector_MeV4": KA,
             "supertrace_M4_FV_MeV4": 3 * Q.M_OM ** 4 - 8 * Q.M_N ** 4,
             "S3_curvature_shift_FV_formula_MeV2": (3 * Q.M_OM ** 4 - 8 * Q.M_N ** 4) / (16 * math.pi ** 2 * W0 ** 2)}

# ------------------------------------------------------------------ quartic
tree = Q.quartic()
mh = math.sqrt(2 * Q.LAM) * W0
runs = {}
runs["quartic_S3_drop"] = Q.OneLoop(tree, Q.species_list(tree, goldstone="drop"), "S3", mu=mh)
runs["quartic_S3_ms"] = Q.OneLoop(tree, Q.species_list(tree, goldstone="ms"), "S3", mu=mh)
runs["quartic_S3_FV_only"] = Q.OneLoop(tree, Q.species_list(tree, scalars=False), "S3", mu=mh)
runs["quartic_S3_drop_muW0"] = Q.OneLoop(tree, Q.species_list(tree, goldstone="drop"), "S3", mu=W0)
runs["quartic_T4_drop"] = Q.OneLoop(tree, Q.species_list(tree, goldstone="drop"), "T4", mu=mh)
res["quartic"] = {}
for k, L in runs.items():
    res["quartic"][k] = analyse(k, L)
    r = res["quartic"][k]
    print(k, r["U_eff_0_over_tree"], r.get("U_eff_2nd_at_0_MeV2"), r.get("U_eff_slope_at_0plus_MeV3"),
          [(round(p["W_over_W0"], 4), p["type"]) for p in r["stationary_points"]])
    OUT.write_text(json.dumps(res, indent=1, default=float))

qs = res["quartic"]["quartic_S3_drop"]
c0 = qs["U_eff_2nd_at_0_MeV2"]
# relative size of the W^4 ln W term against the W^2 term
rows = []
for y in (0.01, 0.05, 0.1, 0.3):
    W = y * W0
    rows.append({"W_over_W0": y, "ratio_|B W^4 ln(W^2/W0^2)|_to_|U''(0) W^2/2|": abs(B_FV * W ** 4 * math.log(y * y)) / abs(0.5 * c0 * W * W)})
res["quartic_small_W"] = {
    "tree_U''(0)_MeV2": -Q.LAM * W0 ** 2,
    "S3_drop_U''(0)_MeV2": c0,
    "loop_shift_fraction": c0 / (-Q.LAM * W0 ** 2) - 1,
    "FV_only_shift_check_vs_supertrace_formula": [res["quartic"]["quartic_S3_FV_only"]["U_eff_2nd_at_0_MeV2"] + Q.LAM * W0 ** 2,
                                                  res["S3_curvature_shift_FV_formula_MeV2"]],
    "W4lnW_vs_W2_rows": rows,
    "statement": "the nucleon + vector W^4 ln W term (B < 0: fermion dominated, stabilising sign in the CW sense) is < 1e-3 of the tachyonic W^2 term at W <= 0.1 W0; it cannot produce a minimum or barrier near W = 0",
}

# ------------------------------------------------------------------ Migdal-Shifman dilaton (Paper 2)
res["MS"] = {}
for Elab, E in (("E517", Q.LAM * W0 ** 4 / 8), ("E250", 250.0 ** 4)):
    ms = Q.migdal_shifman(E)
    mhv = math.sqrt(16 * E) / W0
    mr = {}
    mr["D3_FV_only"] = Q.OneLoop(ms, Q.species_list(ms, scalars=False), "D3", mu=mhv)
    mr["D3_drop_mu_mh"] = Q.OneLoop(ms, Q.species_list(ms, goldstone="drop"), "D3", mu=mhv)
    mr["D3_drop_mu_half"] = Q.OneLoop(ms, Q.species_list(ms, goldstone="drop"), "D3", mu=0.5 * mhv)
    mr["D3_drop_mu_twice"] = Q.OneLoop(ms, Q.species_list(ms, goldstone="drop"), "D3", mu=2 * mhv)
    mr["D3_ms_mu_mh"] = Q.OneLoop(ms, Q.species_list(ms, goldstone="ms"), "D3", mu=mhv)
    mr["S3_FV_only"] = Q.OneLoop(ms, Q.species_list(ms, scalars=False), "S3", mu=mhv)
    mr["S3_drop_mu_mh"] = Q.OneLoop(ms, Q.species_list(ms, goldstone="drop"), "S3", mu=mhv)
    res["MS"][Elab] = {"E_MeV4": E, "E_quarter_MeV": E ** 0.25, "vacuum_scalar_mass_MeV": mhv}
    for k, L in mr.items():
        r = analyse(k, L)
        res["MS"][Elab][k] = r
        print(Elab, k, r["U_eff_0_over_tree"], r.get("U_eff_2nd_at_0_MeV2"),
              [(round(p["W_over_W0"], 4), p["type"]) for p in r["stationary_points"]], r["W0_is_local_min_at_0"])
        OUT.write_text(json.dumps(res, indent=1, default=float))
    # identity check: D3 with FV loops equals the tree MS potential
    devs = [abs(mr["D3_FV_only"].Vf(w) - float(ms.U(mp.mpf(w)))) / E for w in (1.0, 50.0, 300.0, 700.0, 1200.0)]
    res["MS"][Elab]["D3_FV_equals_tree_max_rel_dev"] = max(devs)
    # small-W: coefficient of y^4 ln y in the tree, the FV loops before absorption, and the scalar ln^3 term
    res["MS"][Elab]["small_W_coefficients_W0^4_units"] = {
        "tree_y4lny": 4 * E / W0 ** 4,
        "FV_loops_y4lny_before_conditions": 2 * B_FV,
        "scalar_loops_y4ln3y": 20 * (16 * E / W0 ** 4) ** 2 * Q.K64,
        "y_below_which_scalar_ln3_term_exceeds_tree": math.exp(-math.sqrt((4 * E / W0 ** 4) / (20 * (16 * E / W0 ** 4) ** 2 * Q.K64))),
        "critical_g_s_if_loops_added_without_reimposing_vacuum_conditions": ((4 * E / W0 ** 4) / (2 * Q.K64) + 3 * Q.Q_PHI ** 4) ** 0.25 / 8 ** 0.25,
    }

# ------------------------------------------------------------------ theorem check for the anomaly-only class
res["theorem_anomaly_class"] = {
    "statement": "Any U = a0 + a4 W^4 + b W^4 ln W with U'(W0) = 0 and U''(W0) = m^2 > 0 equals (m^2 W0^2/16)[y^4(4 ln y - 1) + 1] + U(W0): b = m^2/(4 W0^2) > 0, so U - U(0) = b W^4 [ln(W/W0) - 1/4] < 0 near 0. In the scale-Ward-identity (D3) class W = 0 is always a (degenerate) maximum, whatever the loops; a local minimum at W = 0 would require b < 0, which makes W0 a maximum. Nucleon and vector loops (masses proportional to W) only renormalise b and are absorbed by the vacuum-mass condition.",
    "numerical_identity_dev": {k: res["MS"][k]["D3_FV_equals_tree_max_rel_dev"] for k in ("E517", "E250")},
}

# ------------------------------------------------------------------ minimal new parameter in this direction (S3 logic)
need_quartic = 16 * math.pi ** 2 * W0 ** 2 * abs(c0)
need_ms = 8 * Q.M_N ** 4 - 3 * Q.M_OM ** 4
res["minimal_parameter"] = {
    "quartic": {"required_extra_supertrace_sum_n_m4_MeV4": need_quartic,
                "boson_with_mass_prop_W_n1_mass_at_W0_MeV": need_quartic ** 0.25,
                "boson_n3_mass_at_W0_MeV": (need_quartic / 3) ** 0.25,
                "note": "S3 scheme: Delta U''(0) = n m_X(W0)^4/(16 pi^2 W0^2) for a new boson with mass proportional to W; one new coupling (or a new tree mass term)"},
    "MS_S3": {"required_extra_boson_sum_n_m4_MeV4": need_ms, "n1_mass_MeV": need_ms ** 0.25, "n3_mass_MeV": (need_ms / 3) ** 0.25,
              "note": "only in the S3 scheme (W^2 counterterm, breaks the scale Ward identity); impossible in D3 for any loop content"},
}
res["wall_s"] = time.time() - t0
OUT.write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res["minimal_parameter"], indent=1))
print(json.dumps(res["quartic_small_W"], indent=1, default=float))
for k in ("E517", "E250"):
    print(k, res["MS"][k]["small_W_coefficients_W0^4_units"], res["MS"][k]["D3_FV_equals_tree_max_rel_dev"])
print("wall", res["wall_s"])
