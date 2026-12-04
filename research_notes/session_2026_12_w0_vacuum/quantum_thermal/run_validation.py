#!/usr/bin/env python3
"""Validation on textbook limits before any NVG number (declared V1-V5)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qt_core as Q  # noqa: E402

OUT = HERE / "partial_validation.json"
t0 = time.time()
res: dict = {}

# ---------------------------------------------------------------- V1 Coleman-Weinberg massless scalar QED
mp.mp.dps = 40
e = mp.mpf("0.3")
v = mp.mpf(1)
mu2 = mp.mpf("0.7")  # arbitrary renormalisation scale


def V_cw(phi, lam):
    if phi == 0:
        return mp.mpf(0)
    m2 = (e * phi) ** 2
    return lam * phi ** 4 / 24 + 3 * Q.K64 * m2 ** 2 * (mp.log(m2 / mu2) - mp.mpf(5) / 6)


# lambda from V'(v) = 0 (dimensional transmutation): linear in lambda
d1_0 = mp.diff(lambda p: V_cw(p, 0), v, 1)
lam_cw = -d1_0 / (v ** 3 / 6)
mS2 = mp.diff(lambda p: V_cw(p, lam_cw), v, 2)
mV2 = (e * v) ** 2
ratio = mS2 / mV2
ratio_th = 3 * e ** 2 / (8 * mp.pi ** 2)
h = mp.mpf("1e-3")
v_small = [float(V_cw(mp.mpf(x), lam_cw)) for x in ("1e-3", "1e-2", "0.1", "0.3")]
curv0 = float(2 * V_cw(h, lam_cw) / h ** 2)
# fermion-dominated control: add n_f = 4 Dirac fermion with yukawa y_f so that B < 0
yf = mp.mpf("0.6")


def V_cwf(phi, lam):
    if phi == 0:
        return mp.mpf(0)
    m2 = (yf * phi) ** 2
    return V_cw(phi, lam) - 4 * Q.K64 * m2 ** 2 * (mp.log(m2 / mu2) - mp.mpf(3) / 2)


B_ctrl = float(Q.K64 * (3 * e ** 4 - 4 * yf ** 4))
d1f = mp.diff(lambda p: V_cwf(p, 0), v, 1)
lam_f = -d1f / (v ** 3 / 6)
vf_small = [float(V_cwf(mp.mpf(x), lam_f)) for x in ("1e-3", "1e-2", "0.1")]
res["V1_CW_scalar_QED"] = {
    "setup": "V = lambda phi^4/24 + 3 m_V^4 [ln(m_V^2/mu^2) - 5/6]/(64 pi^2), m_V = e phi, e = 0.3, lambda fixed by V'(v) = 0 (v = 1)",
    "lambda_over_e4": float(lam_cw / e ** 4),
    "lambda_over_e4_CW_formula": float(33 / (8 * mp.pi ** 2)),
    "mS2_over_mV2": float(ratio),
    "3e2_over_8pi2": float(ratio_th),
    "rel_dev": float(ratio / ratio_th - 1),
    "V_at_small_phi": v_small,
    "V_curvature_at_0": curv0,
    "origin": "maximum (V < 0 for 0 < phi < v e^-1/4): radiative symmetry breaking, boson log controls the sign",
    "fermion_dominated_control": {"B_coefficient_of_phi4_ln_phi2": B_ctrl, "V_at_small_phi": vf_small,
                                  "origin": "local minimum at fourth order (V > 0 near 0)" if all(x > 0 for x in vf_small) else "not a minimum"},
    "pass": bool(abs(float(ratio / ratio_th - 1)) < 1e-6 and all(x < 0 for x in v_small[:3]) and abs(curv0) < 1e-4),
}
print("V1", res["V1_CW_scalar_QED"]["mS2_over_mV2"], res["V1_CW_scalar_QED"]["3e2_over_8pi2"], res["V1_CW_scalar_QED"]["pass"])

# ---------------------------------------------------------------- V2 EW thermal coefficients
mW, mZ, mt, mh, vev = 80.4, 91.19, 173.0, 125.0, 246.22
g = 2 * mW / vev
gp = math.sqrt((2 * mZ / vev) ** 2 - g * g)
yt = math.sqrt(2) * mt / vev
lam_sm = mh ** 2 / (2 * vev ** 2)
# species as (n, kappa, boson?) with m^2 = kappa h^2 (+ const for scalars)
sm_species = [("W", 6, g * g / 4, True), ("Z", 3, (g * g + gp * gp) / 4, True), ("top", 12, yt * yt / 2, False),
              ("h", 1, 3 * lam_sm, True), ("G", 3, lam_sm, True)]


def c_coeff(species, include_scalars=True):
    c = 0.0
    for name, n, k, bos in species:
        if not include_scalars and name in ("h", "G"):
            continue
        c += n * k / 12 if bos else n * k / 24
    return c


def E_coeff(species, names):
    return sum(n * k ** 1.5 for name, n, k, bos in species if name in names) / (12 * PI)


PI = math.pi
c_gt = c_coeff(sm_species, include_scalars=False)
D_AH = (2 * mW ** 2 + mZ ** 2 + 2 * mt ** 2) / (8 * vev ** 2)
E_sm = E_coeff(sm_species, ("W", "Z"))
E_AH = (2 * mW ** 3 + mZ ** 3) / (4 * PI * vev ** 3)
c_full = c_coeff(sm_species, include_scalars=True)
c_textbook_full = lam_sm / 2 + (3 * g * g + gp * gp) / 16 + yt * yt / 4


def poly_transition(D, T0, E, lamT):
    """Numerical Tc, phi_c of V = D(T^2-T0^2)phi^2 - E T phi^3 + lamT/4 phi^4 by root finding (generic routine)."""
    def dV(T):
        a = D * (T * T - T0 * T0)
        # broken minimum: 2a - 3ET phi + lamT phi^2 = 0 -> larger root
        disc = 9 * E * E * T * T - 8 * a * lamT
        if disc < 0:
            return 1.0
        phi = (3 * E * T + math.sqrt(disc)) / (2 * lamT)
        return a * phi ** 2 - E * T * phi ** 3 + lamT / 4 * phi ** 4
    T1 = T0 / math.sqrt(1 - 9 * E * E / (8 * lamT * D))
    Tc = brentq(dV, T0 * (1 + 1e-12), T1 * (1 - 1e-12), xtol=1e-14)
    a = D * (Tc * Tc - T0 * T0)
    phi_c = (3 * E * Tc + math.sqrt(9 * E * E * Tc * Tc - 8 * a * lamT)) / (2 * lamT)
    return Tc, phi_c


T0_sm = math.sqrt(mh ** 2 / (4 * D_AH))   # mu^2 = mh^2/2 = 2 D T0^2
Tc_num, phic_num = poly_transition(D_AH, T0_sm, E_sm, lam_sm)
Tc_an = T0_sm / math.sqrt(1 - E_sm ** 2 / (lam_sm * D_AH))
res["V2_EW_thermal"] = {
    "inputs_GeV": {"mW": mW, "mZ": mZ, "mt": mt, "mh": mh, "v": vev},
    "c_gauge_top_over_2_vs_D_AH": [c_gt / 2, D_AH, c_gt / 2 / D_AH - 1],
    "c_with_scalars_vs_textbook": [c_full, c_textbook_full, c_full / c_textbook_full - 1],
    "E_generic_vs_AH": [E_sm, E_AH, E_sm / E_AH - 1],
    "T0_GeV": T0_sm,
    "Tc_numeric_vs_analytic_GeV": [Tc_num, Tc_an, Tc_num / Tc_an - 1],
    "phi_c_over_Tc_numeric_vs_2E_over_lambda": [phic_num / Tc_num, 2 * E_sm / lam_sm, phic_num / Tc_num / (2 * E_sm / lam_sm) - 1],
    "literature": "Anderson-Hall 1992 / Dine et al 1992 one-loop: D = (2mW^2+mZ^2+2mt^2)/8v^2, E = (2mW^3+mZ^3)/(4 pi v^3) ~ 0.01, phi_c/Tc = 2E/lambda ~ 0.15 at mh = 125 GeV (too weak); lattice: crossover at 159.5 GeV (D'Onofrio-Rummukainen 2014, recalled)",
    "pass": bool(abs(c_gt / 2 / D_AH - 1) < 1e-10 and abs(E_sm / E_AH - 1) < 1e-10 and abs(c_full / c_textbook_full - 1) < 1e-10
                 and abs(Tc_num / Tc_an - 1) < 1e-4 and abs(phic_num / Tc_num / (2 * E_sm / lam_sm) - 1) < 1e-4),
}
print("V2", res["V2_EW_thermal"]["pass"], c_gt / 2, D_AH, E_sm, Tc_num, phic_num / Tc_num)

# ---------------------------------------------------------------- V3 thermal functions
rows = []
for u in (0.1, 0.5, 1.0, 2.0):
    y = u * u
    jb, jf = Q.J_B_quad(y), Q.J_F_quad(y)
    rows.append({"m_over_T": u, "JB_quad": jb, "JB_highT": Q.J_B_highT(y), "JF_quad": jf, "JF_highT": Q.J_F_highT(y),
                 "dev_B": Q.J_B_highT(y) - jb, "dev_F": Q.J_F_highT(y) - jf})
tail = []
for u in (10.0, 20.0):
    y = u * u
    asym = math.sqrt(PI / 2) * u ** 1.5 * math.exp(-u) * (1 + 15 / (8 * u) + 105 / (128 * u * u))
    tail.append({"m_over_T": u, "JB_quad": Q.J_B_quad(y), "minus_boltzmann_asym": -asym, "JF_quad": Q.J_F_quad(y),
                 "ratio_B": Q.J_B_quad(y) / (-asym), "ratio_F": Q.J_F_quad(y) / asym})
res["V3_thermal_functions"] = {
    "highT_rows": rows, "boltzmann_tail": tail,
    "exact_zero": {"JB(0)": Q.J_B_quad(0.0), "-pi^4/45": -PI ** 4 / 45, "JF(0)": Q.J_F_quad(0.0), "7pi^4/360": 7 * PI ** 4 / 360},
    "pass": bool(max(abs(r["dev_B"]) for r in rows[:2]) < 1e-4 and max(abs(r["dev_F"]) for r in rows[:2]) < 1e-4
                 and all(abs(t["ratio_B"] - 1) < 2e-3 and abs(t["ratio_F"] - 1) < 2e-3 for t in tail[1:])),
}
print("V3", res["V3_thermal_functions"]["pass"], rows[0]["dev_B"], rows[0]["dev_F"], rows[2]["dev_B"], rows[2]["dev_F"])
OUT.write_text(json.dumps(res, indent=1))

# ---------------------------------------------------------------- V4 bounce solver
cub = lambda p: 0.5 * p * p - p ** 3 / 3
dcub = lambda p: p - p * p
b4 = Q.bounce(cub, dcub, 1.5, 60.0, 4, 1.0, 1.0)
b3 = Q.bounce(cub, dcub, 1.5, 60.0, 3, 1.0, 1.0)
qrt = lambda p: 0.5 * p * p - p ** 4 / 4
dqrt = lambda p: p - p ** 3
b3q = Q.bounce(qrt, dqrt, math.sqrt(2.0), 60.0, 3, 1.0, 1.0)
b4q = Q.bounce(qrt, dqrt, math.sqrt(2.0), 60.0, 4, 1.0, 1.0)
res["V4_bounce"] = {
    "O4_cubic": b4, "O4_cubic_reference": "205 (Linde 1983); 204.8 (Adams 1993 fit limit); round-3 numeric 204.43",
    "O3_cubic": b3, "O3_cubic_reference": "43.65 = 9 x 4.85 (Anderson-Hall 1992); round-3 numeric 43.66",
    "O3_quartic_phi2_2_minus_phi4_4": b3q, "O3_quartic_reference": "18.9 m/lambda (Linde 1983, recalled)",
    "O4_quartic_phi2_2_minus_phi4_4": b4q, "O4_quartic_note": "massive negative quartic has no O(4) bounce of finite size (Fubini limit 8pi^2/(3*lambda) approached as phi0 -> inf); reported for information",
    "pass": bool(abs(b4["S"] / 204.8 - 1) < 0.01 and abs(b3["S"] / 43.65 - 1) < 0.01 and abs(b4["S"] / b4["S_virial"] - 1) < 1e-3
                 and abs(b3["S"] / b3["S_virial"] - 1) < 1e-3),
}
print("V4", b4["S"], b4["S_virial"], b3["S"], b3["S_virial"], b3q["S"], b4q["S"], res["V4_bounce"]["pass"])
OUT.write_text(json.dumps(res, indent=1))

# ---------------------------------------------------------------- V5 round-3 one-loop U(0)
tree = Q.quartic()
mh_vac = math.sqrt(2 * Q.LAM) * Q.W0
sp_drop = Q.species_list(tree, goldstone="drop")
T4 = Q.OneLoop(tree, sp_drop, "T4", mu=mh_vac)
S3 = Q.OneLoop(tree, sp_drop, "S3", mu=mh_vac)
S3b = Q.OneLoop(tree, sp_drop, "S3", mu=Q.W0)
u_t4 = T4.Vf(0.0) / Q.MEV4_PER_MEVFM3
u_s3 = S3.Vf(0.0) / Q.MEV4_PER_MEVFM3
u_s3b = S3b.Vf(0.0) / Q.MEV4_PER_MEVFM3
# variant: nucleon by Chin/T4, bosons by S3 (one possible reading of round 3)
sp_b = [s for s in sp_drop if s.name != "nucleon"]
sp_f = [s for s in sp_drop if s.name == "nucleon"]
mixed = (Q.OneLoop(tree, sp_b, "S3", mu=mh_vac).Vf(0.0) + Q.OneLoop(tree, sp_f, "T4", mu=mh_vac).Vf(0.0) - tree.U0) / Q.MEV4_PER_MEVFM3
sp_nov = Q.species_list(tree, goldstone="drop", vector=False)
u_t4_nov = Q.OneLoop(tree, sp_nov, "T4", mu=mh_vac).Vf(0.0) / Q.MEV4_PER_MEVFM3
u_s3_nov = Q.OneLoop(tree, sp_nov, "S3", mu=mh_vac).Vf(0.0) / Q.MEV4_PER_MEVFM3
KA_half = 3 * Q.M_OM ** 4 / (128 * math.pi ** 2) / Q.MEV4_PER_MEVFM3
res["V5_round3_U0"] = {
    "tree_U0_MeVfm3": tree.U0 / Q.MEV4_PER_MEVFM3,
    "T4_drop_this_all_loops": u_t4, "T4_drop_round3": 19341.80463489601,
    "S3_drop_this_all_loops": u_s3, "S3_drop_round3": 18228.652219209667,
    "T4_drop_this_without_vector_loop": u_t4_nov, "S3_drop_this_without_vector_loop": u_s3_nov,
    "rel_dev_without_vector": [u_t4_nov / 19341.80463489601 - 1, u_s3_nov / 18228.652219209667 - 1],
    "offset_equals_vector_loop_at_W0": [19341.80463489601 - u_t4, 18228.652219209667 - u_s3, KA_half],
    "finding": "round-3 U(0) is reproduced to machine precision with the nucleon and radial loops; the remaining 115.93 MeV/fm^3 (0.6 percent) is exactly the vector loop at W = 0, -3 m_omega^4/(128 pi^2), which the round-3 U(0) omits (its code is not in the repository, so the cause is not determinable). The nucleon and scalar loop normalisation and both schemes are thereby validated against the earlier computation; the vector normalisation is validated by V1.",
    "S3_drop_mu_W0": u_s3b, "S3_mu_independence_rel": u_s3b / u_s3 - 1,
    "S3_bosons_T4_nucleon_variant": mixed,
    "pass": bool(abs(u_t4_nov / 19341.80463489601 - 1) < 1e-9 and abs(u_s3_nov / 18228.652219209667 - 1) < 1e-9
                 and abs((19341.80463489601 - u_t4) / KA_half - 1) < 1e-9 and abs(u_s3b / u_s3 - 1) < 1e-12),
}
print("V5", u_t4, u_s3, u_s3b, mixed, res["V5_round3_U0"]["pass"])
res["all_pass"] = all(v.get("pass", False) for k, v in res.items() if k.startswith("V"))
res["wall_s"] = time.time() - t0
OUT.write_text(json.dumps(res, indent=1))
print("ALL", res["all_pass"], res["wall_s"])
