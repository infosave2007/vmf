#!/usr/bin/env python3
"""D5: why PPF cannot be run at r=1, and a check of the CLASS growth without PPF.

PPF divides by rho_de, which passes through zero at r=1; CLASS then returns NaN (d5_ppf.json).
Replacement check: linear P(k) today of the cuscuton run over LCDM with the same omega_b, omega_c, n_s, A_s
against the Newtonian growth ODE with constant G and the actual H(z). They must agree below the horizon.
"""
import json, math, os
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

import h1lib as H
from classy import Class

HERE = Path(__file__).resolve().parent


def growth(N, x, om):
    """ln D(0)/D(-4.5); starts at N=-7 on the growing mode of matter plus radiation."""
    lx = CubicSpline(N, np.log(x))
    f = lambda n, y: [y[1], -(2 + 0.5 * lx(n, 1)) * y[1] + 1.5 * om * math.exp(-3 * n) / math.exp(lx(n)) * y[0]]  # noqa: E731
    s = solve_ivp(f, (-7, 0), [1, 0.9], t_eval=[-4.5, 0], rtol=1e-9, atol=1e-12)
    return s.y[0, 1] / s.y[0, 0]


def linear_power(q, h, extra):
    c = Class()
    c.set({"h": h, "omega_b": q[1], "omega_cdm": q[2], "n_s": q[3], "A_s": q[4] * math.exp(2 * q[5]) * 1e-9, "tau_reio": q[5], "N_ur": 2.0308, "N_ncdm": 1,
           "m_ncdm": 0.06, "T_ncdm": 0.71611, "output": "mPk", "P_k_max_1/Mpc": 2.0, **extra})
    c.compute()
    p = [c.pk_lin(k, 0.0) for k in (0.003, 0.02, 0.1)]
    c.struct_cleanup(); c.empty()
    return np.array(p)


fits = json.loads((HERE / "fits.json").read_text())["fits"]
rows = []
for d, data in ((0.3, "planck_desi"), (0.3, "planck_desi_dovekie"), (0.5, "planck_desi"), (1.0, "planck_desi"), (1.0, "planck_desi_dovekie")):
    f = next(f for f in fits if f["model"] == "r1" and f["delta0"] == d and f["data"] == data)
    q = [f[n] for n in H.mc.NAMES[:7]]
    h, om = f["h"], f["Omega_m"]
    L = H.late(om, h, f["c_de"], 1.0, d, 1401)
    path = H.WORK / f"growth_{os.getpid()}.dat"
    keep, H.v8.late_universe = H.v8.late_universe, lambda *_: {"omega_r": L["omega_r"], "V_DE_over_x0": L["A"]}
    H.mc.write_table(path, H.mc.late_table(om, h, f["c_de"], L["s"], d)[2])
    H.v8.late_universe = keep
    P = linear_power(q, h, {"Omega_Lambda": 0, "fluid_equation_of_state": "cuscuton", "cuscuton_file": str(path), "use_ppf": "no"})
    h0 = 0.68
    P0 = linear_power(q, h0, {})
    om0, or0 = om * h**2 / h0**2, L["omega_r"] * h**2 / h0**2
    N = L["N"]
    x0 = om0 * np.exp(-3 * N) + or0 * np.exp(-4 * N) + 1 - om0 - or0
    ode = growth(N, L["x"], om) / growth(N, x0, om0)
    rows.append({"delta0": d, "data": data, "k_per_Mpc": [0.003, 0.02, 0.1], "CLASS_amplitude_ratio_to_LCDM": np.sqrt(P / P0).tolist(), "Newtonian_growth_ratio": float(ode)})
    print(rows[-1])
(HERE / "d5_growth.json").write_text(json.dumps(rows, indent=1))
