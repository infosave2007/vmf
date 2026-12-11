#!/usr/bin/env python3
"""R5-R6 (declared_v2_addendum.json): one-variable bridge m_eff = m F(u), u = ell^2 * 2Gm/(c^2 r^3) = rho_mean/rho_c.

OWN_UNVERIFIED: computed in this task only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import sympy as sp
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
RG_SUN_KM = 1.32712440018e20 / 299792458.0 ** 2 / 1e3
ELL = json.loads((HERE / "anchor_recompute.json").read_text())["R1_numbers"]["ell_km"]


def symbolic():
    M, r, L, u, x = sp.symbols("M r ell u x", positive=True)
    U = 2 * M * L ** 2 / r ** 3
    f_qos = 1 - 2 * M / r + 4 * L ** 2 * M ** 2 / r ** 4
    f_hay = 1 - 2 * M * r ** 2 / (r ** 3 + 2 * M * L ** 2)
    res = {}
    res["qOS_minus_[1-(2M/r)(1-u)]"] = str(sp.simplify(f_qos - (1 - 2 * M / r * (1 - U))))
    res["Hayward_minus_[1-(2M/r)/(1+u)]"] = str(sp.simplify(f_hay - (1 - 2 * M / r / (1 + U))))
    res["F_Hayward_series"] = str(sp.series(1 / (1 + u), u, 0, 4))
    res["F_Hayward_minus_F_qOS_leading"] = str(sp.series(1 / (1 + u) - (1 - u), u, 0, 3))
    # Schwarzschild: u = sqrt(ell^4 K/12)
    K = 48 * M ** 2 / r ** 6
    res["u^2_minus_ell^4K/12"] = str(sp.simplify(U ** 2 - L ** 4 * K / 12))
    # effective density rho_eff = m_eff'/(4 pi r^2), in units of rho_c = 3/(8 pi ell^2)
    rho_c = 3 / (8 * sp.pi * L ** 2)
    out = {}
    for name, F in (("qOS", 1 - u), ("Hayward", 1 / (1 + u))):
        meff = M * F.subs(u, U)
        rho = sp.simplify(sp.diff(meff, r) / (4 * sp.pi * r ** 2) / rho_c)
        rho_u = sp.simplify(rho.subs(M, u * r ** 3 / (2 * L ** 2)))
        pr = -rho_u                                   # g_tt g_rr = -1  ->  rho + p_r = 0
        # p_t = -rho - r rho'/2 (conservation), as a function of r at fixed M
        pt = sp.simplify((-rho - r * sp.diff(rho, r) / 2).subs(M, u * r ** 3 / (2 * L ** 2)))
        out[name] = {"rho_eff/rho_c": str(rho_u), "leading": str(sp.series(rho_u, u, 0, 4)),
                     "rho+p_r": str(sp.simplify(rho_u + pr)), "(rho+p_t)/rho_c": str(sp.simplify(rho_u + pt)),
                     "(rho+p_t) leading": str(sp.series(sp.simplify(rho_u + pt), u, 0, 4))}
        # FLRW with the same F: H^2 ell^2 = x F(x)
        h2 = sp.simplify(x * F.subs(u, x))
        zeros = sp.solve(sp.Eq(h2, 0), x)
        out[name]["FLRW_H2_ell2"] = str(h2)
        out[name]["FLRW_zeros_x>0"] = [str(z) for z in zeros if z != 0]
        out[name]["FLRW_H2_ell2_max"] = str(sp.simplify(sp.limit(h2, x, sp.oo))) if name == "Hayward" else str(h2.subs(x, sp.Rational(1, 2)))
        # dH/dt for matter with rho + p = (1+w) rho:  d(H^2)/dt = (dH2/dx) * xdot, xdot = -3H(1+w)x  ->  Hdot ell^2 = -(3/2)(1+w) x d(xF)/dx
        hdot = sp.simplify(-sp.Rational(3, 2) * x * sp.diff(h2, x))
        out[name]["Hdot_ell2/(1+w)"] = str(hdot)
        out[name]["Hdot_ell2/(1+w)_at_x=1"] = str(hdot.subs(x, 1))
        # extremal mass: f = 0 and f' = 0
        f = 1 - 2 * M / r * F.subs(u, U)
        sol = sp.solve([sp.Eq(f, 0), sp.Eq(sp.diff(f, r), 0)], [M, r], dict=True)
        sol = [s for s in sol if s[M].is_positive]
        out[name]["extremal"] = [{"M/ell": str(sp.nsimplify(s[M] / L)), "r/ell": str(sp.nsimplify(s[r] / L)),
                                  "M_Msun": float(s[M].subs(L, ELL)) / RG_SUN_KM} for s in sol]
    res["by_F"] = out
    res["ratio_Mmin_qOS/Mcrit_Hayward"] = str(sp.nsimplify(sp.Rational(8, 3) / sp.sqrt(3) / (3 * sp.sqrt(3) / 4)))
    return res


def a_max(M_msun, kind):
    L = ELL / (M_msun * RG_SUN_KM)
    if kind == "Hayward":
        g = lambda r: r * r - 2 * r ** 4 / (r ** 3 + 2 * L * L)
    else:
        g = lambda r: r * r - 2 * r + 4 * L * L / r ** 2
    res = minimize_scalar(g, bounds=(1e-3, 3.0), method="bounded", options={"xatol": 1e-13})
    return math.sqrt(-res.fun) if res.fun < 0 else None


def exterior_difference():
    rows = []
    for M in (3.0, 10.0, 62.0):
        m = M * RG_SUN_KM
        for lab, r in (("r = 2M", 2 * m), ("r = 3M (photon sphere)", 3 * m), ("r = 6M (ISCO)", 6 * m)):
            u = 2 * m * ELL ** 2 / r ** 3
            rows.append({"M_Msun": M, "where": lab, "u": u, "common_first_order_shift_of_m": -u,
                         "Hayward_minus_qOS_in_m": 1 / (1 + u) - (1 - u)})
    return rows


def main():
    out = {"status": "OWN_UNVERIFIED", "ell_km": ELL, "R5_symbolic": symbolic(), "R5_exterior_difference": exterior_difference()}
    f = out["R5_symbolic"]["by_F"]
    bounce_q = f["qOS"]["FLRW_zeros_x>0"] == ["1"]
    bounce_h = len(f["Hayward"]["FLRW_zeros_x>0"]) > 0
    out["R5_verdict"] = {"bounce_at_rho_c_with_F=1-u": bool(bounce_q), "bounce_with_Hayward_F": bool(bounce_h),
                         "verdict": "ONE_F_COMPATIBLE" if (bounce_q and bounce_h) else "ANCHORS_SPLIT",
                         "reason": "a bounce needs F(1) = 0 with a simple zero; a Hayward de Sitter core needs F > 0 for all u"}
    out["R6_a_max"] = {str(M): {"Hayward": a_max(M, "Hayward"), "bounce_branch_F=1-u": a_max(M, "qOS")}
                       for M in (2.2, 2.4, 2.6, 3, 5.4, 8, 12.4, 21.2)}
    (HERE / "bridge_function.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
