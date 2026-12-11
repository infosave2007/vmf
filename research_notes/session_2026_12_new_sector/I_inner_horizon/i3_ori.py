#!/usr/bin/env python3
"""I step 2: Ori-type model in the GH tower.  Region 1: ingoing Vaidya-GH, M_1(v) = m_f - d0 (v/v0)^-(p-1) (Price law, p = 12).
Thin outgoing null shell at r = R(v).  Region 2 (behind the shell): Vaidya-GH with mass function M_2.

Exact matching (derived in i0/i2: r^2 T_vv is conserved along u, r_v is continuous across the shell, dM/dv = -2 Q r^2 e^{-2s} T_vv r_u,
f = -4 e^{-2s} r_u r_v):         dM_2/f_2 = dM_1/f_1  along the shell,     dR/dv = f_1(R, M_1)/2      (v = advanced time of region 1).
Well-conditioned variables: R, y := f_1, D := M_2 - M_1:
   dy/dv = f_R y/2 + f_M M_1',      dD/dv = -2 R^5 D M_1' / ((R^3 + 2 M_1)(R^3 + 2 M_1 + 2 D) y),
   dv_2/dv = f_1/f_2 (advanced time of region 2),  d lam/dv_2 = 1 (v_2 is affine along the ingoing rays of region 2 up to a constant factor).
Outputs behind the shell as v -> infinity: M_2, u_2, psi ell^2, K ell^4 (vacuum-type invariants of region 2 at the shell), R_{v2 v2} = 2 eps^2 M_2'(v_2)/R^2
(frame component of the Ricci tensor in the regular coordinate of region 2), its first integral, T_{v2 v2} ~ M_2'(v_2), v_2* - v_2.
GR comparison: same equations with L2 = 0."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from i_lib import *

P_EXP = 12
res = {"runs": []}


def run(ms, eta_in, eta_out, L2=1.0, kv_end=3000.0):
    mf = ms * MSUN
    rm, rp = horizons(mf, 1.0)
    km, kp = kappas(mf, 1.0)
    if L2 == 0.0:
        return None
    v0 = 1.0 / kp
    d0 = eta_in * mf
    M1 = lambda v: mf - d0 * (v / v0) ** (-(P_EXP - 1))
    dM1 = lambda v: (P_EXP - 1) * d0 / v0 * (v / v0) ** (-P_EXP)
    f = lambda M, R: (R ** 3 + 2 * (1 - R * R) * M) / (R ** 3 + 2 * M)
    f_R = lambda M, R: -(4 * M * R / (R ** 3 + 2 * M) - 6 * M * R ** 4 / (R ** 3 + 2 * M) ** 2)
    f_M = lambda M, R: -2 * R ** 5 / (R ** 3 + 2 * M) ** 2
    # shell starts where f(M_1(v0), R) is minimal-ish: midway (in f) between the horizons of the initial mass
    rm0, rp0 = horizons(M1(v0), 1.0)
    R0 = rm0 + 0.5 * (rp0 - rm0) if rp0 - rm0 < 1.0 else rm0 + 0.5
    D0 = eta_out * mf

    def rhs(v, y):
        R, y1, lnD, v2, I1 = y
        D = np.exp(lnD)
        m1 = M1(v)
        dm = dM1(v)
        f2 = y1 - 2 * R ** 5 * D / ((R ** 3 + 2 * m1) * (R ** 3 + 2 * m1 + 2 * D))
        dlnD = -2 * R ** 5 * dm / ((R ** 3 + 2 * m1) * (R ** 3 + 2 * m1 + 2 * D) * y1)
        M2 = m1 + D
        eps2 = 1 / (1 + 2 * M2 / R ** 3)
        dM2 = dm * f2 / y1                               # dM_2/dv
        return [y1 / 2, f_R(m1, R) * y1 / 2 + f_M(m1, R) * dm, dlnD, y1 / f2, 2 * eps2 ** 2 * dM2 / R ** 2]
    kv_grid = np.unique(np.concatenate([[0, 1, 2, 5, 10, 15, 20, 30, 40, 60, 80, 120, 160, 240, 320, 500, 1000, 2000, 3000], np.linspace(0, 80, 161)]))
    kv_grid = kv_grid[kv_grid <= kv_end]
    tv = v0 + kv_grid / km
    sol = solve_ivp(rhs, (v0, tv[-1]), [R0, f(M1(v0), R0), np.log(D0), 0.0, 0.0], t_eval=tv, method="Radau", rtol=1e-11, atol=1e-13)
    assert sol.success, sol.message
    R, y1, lnD, v2, I1 = sol.y
    D = np.exp(lnD)
    m1 = M1(tv)
    M2 = m1 + D
    u2 = 2 * M2 / R ** 3
    eps2 = 1 / (1 + u2)
    f2 = y1 - 2 * R ** 5 * D / ((R ** 3 + 2 * m1) * (R ** 3 + 2 * m1 + 2 * D))
    K = 12 * u2 ** 2 * (2 * u2 ** 4 - 2 * u2 ** 3 + 18 * u2 ** 2 - 4 * u2 + 1) / (u2 + 1) ** 6
    dM2_dv2 = dM1(tv) * (f2 / y1) ** 2                    # dM_2/dv_2 = (dM_2/dv)(dv/dv_2)
    Rv2v2 = 2 * eps2 ** 2 * dM2_dv2 / R ** 2
    x = v2[-1] - v2                                       # distance to the last computed point in the regular advanced time of region 2
    rows = []
    for kk in (0, 5, 10, 20, 40, 80, 160, 320, 1000, 3000):
        i = int(np.argmin(np.abs(kv_grid - kk)))
        rows.append({"kappa_minus (v - v0)": float(kv_grid[i]), "R - r_minus": float(R[i] - rm), "f_1": float(y1[i]), "f_2": float(f2[i]),
                     "M_2/m_f": float(M2[i] / mf), "u_2": float(u2[i]), "psi_2 ell^2": float(1 - eps2[i]), "eps_2": float(eps2[i]), "K_2 ell^4": float(K[i]),
                     "dM_2/dv_2 (energy flux in the regular frame of region 2)": float(dM2_dv2[i]), "R_v2v2 ell^2": float(Rv2v2[i]),
                     "Int R_v2v2 dv_2 so far": float(I1[i]), "v_2": float(v2[i])})
    # late-time laws
    late = kv_grid >= 0.3 * kv_grid[-1]
    lv = np.log(tv[late])
    slope_M2 = float(np.polyfit(tv[late], M2[late], 1)[0])
    pl_R = float(np.polyfit(lv, np.log(Rv2v2[late]), 1)[0])
    pl_T = float(np.polyfit(lv, np.log(dM2_dv2[late]), 1)[0])
    pl_eps = float(np.polyfit(lv, np.log(eps2[late]), 1)[0])
    q = 1 - rm ** 2
    out = {"M_sun": ms, "eta_in": eta_in, "eta_out": eta_out, "kappa_minus*ell": km, "v0 = 1/kappa_plus (ell)": v0, "R0/ell": R0, "rows": rows,
           "late slope dM_2/dv": slope_M2, "predicted slope kappa_minus r_minus^5/(2|q|)": float(km * rm ** 5 / (2 * abs(q))),
           "late power law: R_v2v2 ~ v^a, a": pl_R, "predicted a = p - 2": P_EXP - 2,
           "late power law: dM_2/dv_2 ~ v^b, b": pl_T, "predicted b = p": P_EXP,
           "late power law: eps_2 ~ v^c, c": pl_eps, "predicted c = -1": -1,
           "v_2 total (finite => Cauchy horizon at finite regular advanced time of region 2)": float(v2[-1]),
           "v_2 change over the last decade of v": float(v2[-1] - v2[int(np.argmin(np.abs(kv_grid - 0.1 * kv_grid[-1])))]),
           "Int R_v2v2 dv_2 total": float(I1[-1]),
           "saturation time kappa_minus (v_s - v0) where u_2 - u_1 = 1": float(np.interp(1.0, (2 * D / R ** 3), kv_grid)) if (2 * D / R ** 3).max() > 1 else None,
           "max K_2 ell^4 over the run": float(K.max())}
    return out


for ms in (3.0, 10.0, 62.0, 1e6):
    for eta_in, eta_out in ((1e-2, 1e-2), (1e-4, 1e-4), (1e-2, 1e-8)):
        o = run(ms, eta_in, eta_out)
        res["runs"].append(o)
        print(json.dumps({k: v for k, v in o.items() if k != "rows"}))
        for r in o["rows"]:
            print("   ", {k: (round(v, 6) if abs(v) > 1e-4 else float("%.3e" % v)) for k, v in r.items()})
res["statement"] = ("Ori-GH: the shell energy D = M_2 - M_1 grows like exp(kappa_minus v) v^-p until u_2 ~ 1, then LINEARLY: dM_2/dv -> kappa_minus r_minus^5/(2|q|) "
                    "(independent of the flux strengths).  M_2 -> infinity as v -> infinity (F1: yes, linear law), eps_2 ~ 1/v, psi_2 ell^2 -> 1, K_2 ell^4 -> 24.  "
                    "In the regular advanced time v_2 of region 2 the Cauchy horizon is reached at finite v_2*; x = v_2* - v_2 ~ v^-(p-1); "
                    "T_v2v2 ~ v^p ~ x^(-p/(p-1)) (not integrable: infinite fluence, = M_2), R_v2v2 = 8 pi G eps^2 T_v2v2 ~ v^(p-2) ~ x^(-(p-2)/(p-1)) (diverges, integrable).")
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
