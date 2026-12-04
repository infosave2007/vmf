#!/usr/bin/env python3
"""Adversarial re-computation of the quantum/ claims. Writes refute_numbers.json in this folder only.

Run: cd /home/user/vmf && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=verification \
     .venv-research/bin/python -B research_notes/session_2026_12_baby_universes/quantum/refute/refute_checks.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "verification"))
import nvg_frontier4_hayward_qnm_shadow_lisa as f4  # noqa: E402
import nvg_frontier22_hayward_hawking_page_remnants as f22  # noqa: E402

OUT = HERE / "refute_numbers.json"
R: dict = {}


def dump():
    OUT.write_text(json.dumps(R, indent=2, sort_keys=True, default=float) + "\n")


LN2 = math.log(2.0)
# ---------------- constants (independent: CODATA G for Planck mass)
HBAR, C, G = 1.054571817e-34, 299792458.0, 6.67430e-11
GEV_J = 1.602176634e-10
M_PL_GEV = math.sqrt(HBAR * C / G) * C**2 / GEV_J          # non-reduced
M_P_GEV = M_PL_GEV / math.sqrt(8 * math.pi)
M_PL_REPO = 1.0 / math.sqrt(f4.G_N_MEV_M2) / 1e3
W0 = f4.W0_MEV / 1e3
LAM = f4.LAM_W
ELL_KM = f22._ell_nvg_km()
LP_KM = f22.L_PLANCK_KM
S_DS = math.pi * ELL_KM**2 / LP_KM**2

# ======================= 1. GS action, independent minisuperspace (H-form, GHY), units M_p = f = n = 1
def gs_half_numeric():
    # Delta S_half / (M_p^2 a0^2) = 6 pi^2 [x0 + int_{x0}^inf (1 - sqrt(1-x0^2/x^2)) dx], x = a^2, x0 = 1
    val, _ = quad(lambda y: 1.0 - math.sqrt(1.0 - 1.0 / (y * y)), 1.0, np.inf, epsabs=0, epsrel=1e-12, limit=500)
    coef = 6 * math.pi**2 * (1.0 + val)                 # = 3 pi^3 analytically
    a0sq = 1.0 / math.sqrt(24 * math.pi**4)            # a0^2 for n = f = M_p = 1
    return coef, coef * a0sq


coef, s_half_unit = gs_half_numeric()
S_full_W0 = 2 * s_half_unit * M_P_GEV / W0
R["check1_GS"] = {
    "coef_over_3pi3": coef / (3 * math.pi**3),
    "S_half_unit_numeric": s_half_unit,
    "S_half_unit_formula_sqrt6pi_over4": math.sqrt(6) * math.pi / 4,
    "sqrt(3pi/16)*sqrt(8pi)/(sqrt6 pi/2)": math.sqrt(3 * math.pi / 16) * math.sqrt(8 * math.pi) / (math.sqrt(6) * math.pi / 2),
    "M_Pl_nonreduced_GeV_CODATA": M_PL_GEV, "M_Pl_repo_GeV": M_PL_REPO,
    "f_convention": "Phi = W e^{i theta}/sqrt2 (SOURCE_COMPLETE_MODEL_RU sec.2) -> L = W^2 (d theta)^2/2 -> f = W0",
    "S_full_f_W0_nonreduced_correct": S_full_W0,
    "S_half_f_W0": S_full_W0 / 2,
    "S_full_if_reduced_Mp_wrongly_inserted_in_sqrt(3pi/16)_formula": math.sqrt(3 * math.pi / 16) * M_P_GEV / W0,
    "S_full_if_f_were_sqrt2_W0": S_full_W0 / math.sqrt(2),
}
# freezing scale identity and action at a0 = ell/2
m_W = math.sqrt(2 * LAM) * W0
hbarc_km_gev = 0.1973269804e-15 / 1e3
a_freeze_km = math.sqrt(6) * M_P_GEV / (m_W * W0) * hbarc_km_gev
R["check1_GS"].update({
    "a_freeze_km": a_freeze_km, "a_freeze_over_ell": a_freeze_km / ELL_KM,
    "S_full_at_a0_ell_over_2": (3 * math.pi / 16) * S_DS, "S_dS": S_DS,
})
dump()

# ======================= 3. Page-time threshold
def F(v):
    return v + 2 * math.log(v - 1) - 1 / (v - 1)


def m_of_v(v):
    u = math.sqrt(v)
    return ELL_KM / f4.M_SUN_KM * u**3 / (2 * (u * u - 1))


def v_of_m(m):
    c = m * f4.M_SUN_KM / ELL_KM
    u = brentq(lambda u: u**3 - 2 * c * u**2 + 2 * c, math.sqrt(3), 2 * c + 1, xtol=1e-15, rtol=1e-15)
    return u * u


thr = {}
for beta in (4.0 / 3.0, 1.4847, 1.0):
    v0 = brentq(lambda v: beta * (F(v) - F(3.0)) - 3.0, 3 + 1e-9, 50)
    thr[f"beta_{beta:.4f}"] = {"v0": v0, "M0_min_Msun": m_of_v(v0)}
# independent numeric: S_emit(M0 -> M_crit) = beta * int dM c^2 / (k T) using F22's own _hayward_thermo
M_CRIT = (ELL_KM / f4.EXTREMAL_L_TILDE) / f4.M_SUN_KM


def s_emit_numeric(m0, beta=4.0 / 3.0):
    # integrate in v to avoid the T -> 0 endpoint: dM/T = S_dS v^2/(v-1)^2 dv only if first law holds;
    # instead integrate in M with F22's T_H directly, substituting M = M_crit + e^s
    def integ(s):
        m = M_CRIT + math.exp(s)
        th = f22._hayward_thermo(m, ELL_KM)
        return beta * (f22.M_SUN_KG * f22.C_M_S**2) / (f22.K_B_J_K * th["T_H_K"]) * math.exp(s)
    val, _ = quad(integ, math.log(1e-13 * M_CRIT), math.log(m0 - M_CRIT), epsabs=0, epsrel=1e-10, limit=400)
    return val


rows = []
for m0 in (1.99, 2.0, 2.0013, 2.002, 2.01, 2.05):
    se = s_emit_numeric(m0)
    rows.append({"M0": m0, "S_emit_total_over_S_rem": se / (3 * S_DS),
                 "closed_form": (4 / 3) * (F(v_of_m(m0)) - F(3.0)) / 3.0})
thr["numeric_F22_thermo_scan_beta_4/3"] = rows
R["check3_page_threshold"] = thr
dump()

# ======================= 4. 4/3 ratio analytic + pinch-area dependence
def x_pinch(mt, gamma=1.44e-19):
    return (2 * mt / (1 + 4 * gamma**2)) ** (1 / 3)


ratio_rows = {}
for label, m in (("threshold_F15_0.7455", 0.7455084472659438), ("M_crit_1.9369", M_CRIT), ("5_Msun", 5.0),
                 ("10_Msun", 10.0), ("1e6_Msun", 1e6)):
    mt = m * f4.M_SUN_KM / ELL_KM
    xp = x_pinch(mt)
    ratio_rows[label] = {
        "M_tilde": mt, "x_pinch": xp, "A_pinch_over_4G_over_S_dS": xp**2,
        "S2_end_over_S1_end_if_S_U=A_pinch/4G": 1 + xp**2 / 3,
        "S2_end_over_S1_end_if_S_U=S_dS": 4 / 3,
        "S2_end_nats_if_S_U=A_pinch/4G": (3 + xp**2) * S_DS,
    }
R["check4_ratio"] = {"rows": ratio_rows, "S_rem": 3 * S_DS, "S_rem_plus_S_dS": 4 * S_DS,
                     "analytic": "S2/S1 = (S_rem + S_U)/S_rem = 1 + S_U/(3 S_dS); S_U = S_dS iff x_pinch = 1 iff M_tilde = 1/2 (gamma -> 0)"}
dump()

# ======================= 5. Sibling mutual information
rng = np.random.default_rng(11)


def ent(rho):
    w = np.linalg.eigvalsh(rho)
    w = w[w > 1e-14]
    return float(-np.sum(w * np.log(w)))


def red(psi, keep, nq):
    t = psi.reshape([2] * nq)
    rest = [i for i in range(nq) if i not in keep]
    t = np.transpose(t, keep + rest).reshape(2 ** len(keep), -1)
    return t @ t.conj().T


def mi(psi, a, b, nq):
    return ent(red(psi, a, nq)) + ent(red(psi, b, nq)) - ent(red(psi, a + b, nq))


# (a) channel on complement: random projective measurement on complement (unconditional) leaves I(A:B)
nq = 6
psi = rng.normal(size=64) + 1j * rng.normal(size=64)
psi /= np.linalg.norm(psi)
i0 = mi(psi, [0], [3], nq)
# measurement channel on complement C (qubits 1,2,4,5) in a random basis, unconditional
T = np.transpose(psi.reshape([2] * 6), [0, 3, 1, 2, 4, 5]).reshape(4, 16)  # (AB) x C
U = np.linalg.qr(rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16)))[0]
rho_ab = np.zeros((4, 4), complex)
for k in range(16):
    phi = T @ U[:, k].conj()          # project C onto U|k>
    rho_ab += np.outer(phi, phi.conj())
r4 = rho_ab.reshape(2, 2, 2, 2)
i_after = ent(np.trace(r4, axis1=1, axis2=3)) + ent(np.trace(r4, axis1=0, axis2=2)) - ent(rho_ab)
# (b) counterexample: Hawking partner of U1 absorbed into the region that later becomes U2
bell = np.array([1, 0, 0, 1]) / math.sqrt(2)
psi2 = np.kron(bell, np.kron(bell, bell))  # (U1,r1) (B2core, x) (y, z): r1 = qubit 1 later enclosed in U2
i_transfer = mi(psi2, [0], [1, 2], 6)  # U2 := {r1, B2core}
R["check5_siblings"] = {
    "I_before_complement_channel": i0, "I_after_random_measurement_channel_on_complement": i_after,
    "I_U1U2_if_U1_partner_falls_into_U2_before_pinch_nats": i_transfer,
}
# vacuum-tail scaling (R^2/d^2)^{2 Delta}, Delta = 3/2 fermion
tail = []
for lab, r, d in (("1e7 m cores at 1 AU (author's example)", 1e7, 1.495978707e11),
                  ("1e7 m cores in a tight binary, d = 1e10 m", 1e7, 1e10),
                  ("1e7 m cores, d = 1e9 m", 1e7, 1e9),
                  ("ell-size cores of two PBHs at d = 10 ell", ELL_KM * 1e3, 10 * ELL_KM * 1e3)):
    x = (r / d) ** 2
    tail.append({"case": lab, "log10_I_nats_Delta1.5": 3 * math.log10(x), "log10_I_nats_photon_Delta2": 4 * math.log10(x)})
R["check5_siblings"]["vacuum_tail"] = tail
dump()

# ======================= 6. Frontier 22 longer
th0 = f22._hayward_thermo(5.0, 0.0)
s0 = th0["S_BH"]
dmdt0, _, _ = f22._dM_dt_kg_s(5.0, 0.0)
t_schw_s = 5.0 * f22.M_SUN_KG / (3 * abs(dmdt0))
asym = 3 * S_DS / s0
runs = {}
for tau_end in (20.0, 200.0):
    t1 = time.time()
    ev = f22._integrate_evaporation(5.0, ELL_KM, t_schw_s, tau_end=tau_end)
    runs[f"F22_literal_tau_end_{tau_end:g}"] = {
        "final_M": ev["final_M_Msun"], "final_S_Page_over_S0": ev["final_S_Page_over_S_BH0"],
        "final_S_emit_over_S0": ev["final_S_emit_over_S_BH0"], "wall_s": time.time() - t1}
    R["check6_F22_long"] = {"runs": runs}
    dump()
# semi-analytic t(u) with F22 luminosity, much longer
mass_scale_kg = ELL_KM * 1e3 * C**2 / G


def tau_of_u(u_lo):
    u0 = math.sqrt(v_of_m(5.0))

    def integ(s):
        u = math.sqrt(3) + math.exp(s)
        dm_du = mass_scale_kg * u * u * (u * u - 3) / (2 * (u * u - 1) ** 2)
        d, _, _ = f22._dM_dt_kg_s(m_of_v(u * u), ELL_KM)
        return dm_du / abs(d) * math.exp(s)
    val, _ = quad(integ, math.log(u_lo - math.sqrt(3)), math.log(u0 - math.sqrt(3)), epsabs=0, epsrel=1e-9, limit=500)
    return val / t_schw_s


traj = []
for du in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6):
    u = math.sqrt(3) + du
    traj.append({"u_minus_sqrt3": du, "tau": tau_of_u(u), "S_BH_over_S0": S_DS * u * u / s0,
                 "M_Msun": m_of_v(u * u)})
# fit S - S_inf ~ A tau^-p on the last points
ta = np.array([r["tau"] for r in traj[-4:]])
ds = np.array([r["S_BH_over_S0"] - asym for r in traj[-4:]])
p = -np.polyfit(np.log(ta), np.log(ds), 1)[0]
tau_at_688 = None
for r in traj:
    pass
u688 = math.sqrt(0.0688 * s0 / S_DS)
R["check6_F22_long"].update({
    "asymptote_S_rem_over_S0": asym, "trajectory": traj, "late_time_exponent_p": float(p),
    "tau_where_S_over_S0_eq_0.0688": tau_of_u(u688),
    "tau_to_reach_within_1pct_of_asymptote": tau_of_u(math.sqrt(1.01 * asym * s0 / S_DS)),
    "t_Schw0_yr": t_schw_s / f22.YR_S,
})
dump()

# ======================= 6b. F19 half action
R["check_F19"] = {"S_half_f_Mp_over_1.15": math.sqrt(6) * math.pi / 4 * 1.15,
                  "a0_over_lP_reduced": (1.15**2 / (24 * math.pi**4)) ** 0.25}
dump()
print(json.dumps(R, indent=1, default=float)[:6000])
