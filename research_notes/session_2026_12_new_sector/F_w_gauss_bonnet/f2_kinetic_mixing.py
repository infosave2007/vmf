#!/usr/bin/env python3
"""F_w_gauss_bonnet step 2 (C4-c, C4-d, C9 exterior): kinetic mixing of W with the tidal graviton.

(1) Numbers: Z = 8 kappa f'(W0)^2 GB = 8 s^2 u^2 / eps_kin (vacuum, Weyl-dominated), eps_kin = 4/(lambda W0^2 ell^2),
    at Earth, Sun, neutron star, black-hole horizons; growth rate m_W/sqrt(Z-1) of the homogeneous W mode.
(2) Dynamical confirmation in the EXACT Bianchi-I minisuperspace of Einstein + canonical W + f(W) GB (toy units):
    a small displacement of W from its tracking value oscillates when Z < 1 and runs away when Z > 1.
(3) Microscopic estimate: size of the GB term in the Einstein equations inside a nucleus.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

OUT = Path(__file__).with_suffix(".json")
res: dict = {}

# ----------------------------------------------------------------------------- constants
HBARC = 197.3269804e-15  # MeV m
G = 6.67430e-11
C = 2.99792458e8
MSUN = 1.98847e30
W0, LAM = 859.0, 1.05
RHO_C_MEV4 = LAM * W0 ** 4 / 4
MEV4_TO_J_M3 = 1.602176634e-13 / HBARC ** 3
rho_c_J = RHO_C_MEV4 * MEV4_TO_J_M3
kappa = 8 * math.pi * G / C ** 4
ell = math.sqrt(3 / (kappa * rho_c_J))
eps_kin = 4 / (LAM * (W0 / HBARC) ** 2 * ell ** 2)
m_W = math.sqrt(2 * LAM) * W0
res["constants"] = {"rho_c_MeV4": RHO_C_MEV4, "ell_km": ell / 1e3, "eps_kin": eps_kin, "W0_ell": W0 / HBARC * ell, "m_W_MeV": m_W,
                    "u_threshold_Z=1_for_s=1": math.sqrt(eps_kin / 8)}


def u_of(M_kg, r_m):
    return ell ** 2 * (2 * G * M_kg / C ** 2) / r_m ** 3


places = {
    "Earth surface": (5.9722e24, 6.371e6),
    "GP-B orbit (642 km)": (5.9722e24, 6.371e6 + 642e3),
    "LAGEOS-II orbit": (5.9722e24, 12.163e6),
    "Moon orbit (Earth field)": (5.9722e24, 3.844e8),
    "Sun surface": (MSUN, 6.957e8),
    "Mercury orbit (Sun field)": (MSUN, 5.79e10),
    "1 AU (Sun field)": (MSUN, 1.496e11),
    "neutron star surface 1.4 Msun, 12 km": (1.4 * MSUN, 12e3),
    "horizon 3 Msun": (3 * MSUN, 2 * G * 3 * MSUN / C ** 2),
    "horizon 10 Msun": (10 * MSUN, 2 * G * 10 * MSUN / C ** 2),
    "horizon 62 Msun": (62 * MSUN, 2 * G * 62 * MSUN / C ** 2),
    "horizon 1e6 Msun": (1e6 * MSUN, 2 * G * 1e6 * MSUN / C ** 2),
    "horizon Sgr A* 4.3e6 Msun": (4.3e6 * MSUN, 2 * G * 4.3e6 * MSUN / C ** 2),
    "horizon M87* 6.5e9 Msun": (6.5e9 * MSUN, 2 * G * 6.5e9 * MSUN / C ** 2),
}
rows = {}
for name, (Mk, rm) in places.items():
    u = u_of(Mk, rm)
    row = {"u": u, "w2_minus_1_tracking_s=1": -u ** 2 / 2}
    for s in (0.5, 1.0, 2.0, 4.0):
        Z = 8 * s ** 2 * u ** 2 / eps_kin
        gam = m_W / math.sqrt(Z - 1) if Z > 1 else None  # MeV
        row[f"s={s}"] = {"Z": Z, "healthy": Z < 1, "growth_rate_MeV": gam,
                         "growth_time_s": (6.582119569e-22 / gam) if gam else None}
    rows[name] = row
res["Z_table"] = rows
res["Z_formula"] = "Z = 8 kappa f'(W)^2 GB = 8 s^2 u^2 w^2/eps_kin in vacuum (GB = 12 u^2/ell^4); healthy kinetic matrix iff Z < 1"
res["distance_from_Earth_where_Z=1_s=1_km"] = (ell ** 2 * 2 * G * 5.9722e24 / C ** 2 / math.sqrt(eps_kin / 8)) ** (1 / 3) / 1e3
res["distance_from_Sun_where_Z=1_s=1_AU"] = (ell ** 2 * 2 * G * MSUN / C ** 2 / math.sqrt(eps_kin / 8)) ** (1 / 3) / 1.496e11

# ----------------------------------------------------------------------------- (2) exact Bianchi-I dynamics, toy units
a1, a2, a3, Wq = sp.symbols("a1 a2 a3 W", real=True)
v1, v2, v3, vW = sp.symbols("v1 v2 v3 vW", real=True)
kap_s, lam_s, xi_s, W0_s = sp.symbols("kappa lambda xi W0", positive=True)
U = lam_s * (Wq ** 2 - W0_s ** 2) ** 2 / 4
fW = -xi_s * Wq ** 2 / 2
L = -(v1 * v2 * a3 + v2 * v3 * a1 + v3 * v1 * a2) / kap_s + a1 * a2 * a3 * (vW ** 2 / 2 - U) - sp.diff(fW, Wq) * vW * 8 * v1 * v2 * v3
# Hamiltonian constraint from N-dependence: terms scale as N^-1 (kinetic), N^+1 (potential), N^-3 (GB)
Ham = -(-(v1 * v2 * a3 + v2 * v3 * a1 + v3 * v1 * a2) / kap_s + a1 * a2 * a3 * vW ** 2 / 2) - a1 * a2 * a3 * U + 3 * sp.diff(fW, Wq) * vW * 8 * v1 * v2 * v3
qs = [a1, a2, a3, Wq]
vs = [v1, v2, v3, vW]
Mmat = sp.Matrix(4, 4, lambda i, j: sp.diff(L, vs[i], vs[j]))
force = sp.Matrix([sp.diff(L, qs[i]) - sum(sp.diff(L, vs[i], qs[j]) * vs[j] for j in range(4)) for i in range(4)])
par = {kap_s: 1.0, lam_s: 1.0e4, xi_s: 1.0, W0_s: 1.0}
M_f = sp.lambdify(qs + vs, Mmat.subs(par), "numpy")
F_f = sp.lambdify(qs + vs, force.subs(par), "numpy")
H_f = sp.lambdify(qs + vs, Ham.subs(par), "numpy")
pk = (2 / 3, 2 / 3, -1 / 3)
GBK = -16 * pk[0] * pk[1] * pk[2]  # GB = GBK / t^4 on Kasner


def Z_of_t(tt):
    return 8 * par[kap_s] * par[xi_s] ** 2 * par[W0_s] ** 2 * GBK / tt ** 4


def run(t0, dt, delta):
    a = [t0 ** p for p in pk]
    v = [p * t0 ** (p - 1) for p in pk]
    g_ = par[xi_s] * GBK / t0 ** 4 / (par[lam_s] * par[W0_s] ** 2)
    Wtr = math.sqrt(1 - g_)
    dWtr = (4 * g_ / t0) / (2 * Wtr)  # d/dt sqrt(1 - g), g ~ t^-4
    y0 = a + [Wtr + delta] + v + [dWtr]
    # satisfy the constraint by adjusting v3
    def hc(v3x):
        yy = list(y0)
        yy[6] = v3x
        return float(H_f(*yy))
    try:
        y0[6] = brentq(hc, v[2] * 1.2, v[2] * 0.8)
    except ValueError:
        pass

    def rhs(tt, y):
        Mm = np.array(M_f(*y), dtype=float)
        Ff = np.array(F_f(*y), dtype=float).ravel()
        acc = np.linalg.solve(Mm, Ff)
        return np.concatenate([y[4:], acc])

    def blow(tt, y):
        return abs(y[3] - 1.0) - 0.05
    blow.terminal = True
    sol = solve_ivp(rhs, (t0, t0 + dt), y0, method="Radau", rtol=1e-9, atol=1e-13, events=blow, dense_output=True)
    ts = np.linspace(t0, sol.t[-1], 4000)
    Wt = sol.sol(ts)[3]
    gt = par[xi_s] * GBK / ts ** 4 / (par[lam_s] * par[W0_s] ** 2)
    dev = Wt - np.sqrt(1 - gt)
    out = {"t0": t0, "Z_initial": Z_of_t(t0), "t_end": float(sol.t[-1]), "Z_final": Z_of_t(float(sol.t[-1])),
           "delta_initial": delta, "max_abs_deviation_from_tracking": float(np.max(np.abs(dev))),
           "terminated_by_runaway(|W-W0|>0.05)": bool(sol.status == 1),
           "constraint_initial": float(H_f(*y0)), "constraint_final": float(H_f(*sol.y[:, -1])),
           "sign_changes_of_deviation": int(np.sum(np.diff(np.sign(dev)) != 0))}
    # growth-rate fit in the linear regime if the deviation grew
    a3_end = float(sol.y[2, -1])
    out["a3_end_over_Kasner"] = a3_end / float(sol.t[-1]) ** pk[2]
    if out["max_abs_deviation_from_tracking"] > 1e-4 and out["sign_changes_of_deviation"] == 0:
        out["runaway"] = True
        mask = (np.abs(dev) > 3e-6) & (np.abs(dev) < 3e-4)
        if mask.sum() > 10:
            sl = np.polyfit(ts[mask], np.log(np.abs(dev[mask])), 1)[0]
            out["fitted_growth_rate"] = float(sl)
            Zm = Z_of_t(float(np.mean(ts[mask])))
            mW2 = 2 * par[lam_s] * par[W0_s] ** 2
            out["predicted_growth_rate_m/sqrt(Z-1)"] = float(math.sqrt(mW2 / (Zm - 1)))
    else:
        out["runaway"] = False
        zc = np.where(np.diff(np.sign(dev)) != 0)[0]
        if len(zc) > 4:
            period = 2 * (ts[zc[-1]] - ts[zc[0]]) / (len(zc) - 1)
            out["measured_omega"] = float(2 * math.pi / period)
            Zm = Z_of_t(float(0.5 * (ts[zc[0]] + ts[zc[-1]])))
            out["predicted_omega_m/sqrt(1-Z)"] = float(math.sqrt(2 * par[lam_s] * par[W0_s] ** 2 / (1 - Zm)))
    return out


t_crit = (8 * GBK) ** 0.25
res["BianchiI_toy"] = {
    "units": "kappa = 1, W0 = 1, xi = 1, lambda = 1e4 (m_W^2 = 2e4); vacuum Kasner (2/3, 2/3, -1/3); Z(t) = 8 GB(t) = %.4f/t^4, Z = 1 at t = %.4f" % (8 * GBK, t_crit),
    "healthy_Z<1": run(2.6, 0.3, 1e-6),
    "healthy_Z=0.9": run(t_crit * (1 / 0.9) ** 0.25, 0.1, 1e-6),
    "unhealthy_Z=1.5": run(t_crit * (1 / 1.5) ** 0.25, 0.12, 1e-6),
    "unhealthy_Z=3": run(t_crit * (1 / 3.0) ** 0.25, 0.3, 1e-6),
    "unhealthy_Z=30": run(t_crit * (1 / 30.0) ** 0.25, 0.3, 1e-6),
    "unhealthy_Z=3_negative_delta": run(t_crit * (1 / 3.0) ** 0.25, 0.3, -1e-6),
}

# ----------------------------------------------------------------------------- (3) microscopic estimate
# Einstein equations: G_mn + (GB term) = kappa T, GB term ~ 4 s ell^2 P_{m a n b} d^a d^b (w^2)  (kappa xi W0^2 = s ell^2/2,
# T^GB_mn = 8 P_{manb} d^a d^b f with f = -(xi/2) W^2; exact tensor structure: f3_static).  Relative size: 4 s ell^2 |dd w^2|.
dq_nuc = 6.97e-4  # NVG identity: w^2 - 1 = C n^2/(lambda W0^4) at n0 (anchor A6; W grows with density)
L_nuc = 1.0e-15
res["microscopic"] = {
    "delta_w2_at_n0_from_NVG_identity": dq_nuc,
    "4 ell^2 delta(w^2)/L^2 for L = 1 fm": 4 * ell ** 2 * dq_nuc / L_nuc ** 2,
    "delta_w2_from_GB_gate_itself_at_n0 (x = 0.008)": 0.5 * 0.008 ** 2,
    "4 ell^2 delta(w^2)_gate/L^2": 4 * ell ** 2 * 0.5 * 0.008 ** 2 / L_nuc ** 2,
    "largest scale-free bound": "the Einstein tensor is the subleading term wherever 4 s ell^2 |dd w^2| > 1, i.e. wherever w^2 changes by more than L^2/(4 s ell^2) over a length L: 5e-38 over 1 fm",
    "neutron_star_macroscopic": {"delta_w2 ~ 3e-3 over 10 km": 4 * ell ** 2 * 3e-3 / (1.0e4) ** 2},
}

OUT.write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
