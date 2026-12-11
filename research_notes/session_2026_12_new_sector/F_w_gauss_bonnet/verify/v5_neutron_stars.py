#!/usr/bin/env python3
"""Verifier step 5 (C8): neutron-star numbers with own code. Host EOS tables come from the repo (TW99, Bridge8), everything else is mine.

Units for TOV: ell = 1, rho_c = 1, kappa = 3 (so 2 G m/c^2 r = 2 m/r with m in units of ell, and m' = (3/2) r^2 rho).
Tracking: q = w^2 = 1 - g, g = s GB ell^4/24;  GB ell^4 = 48 (m - r^3 rho/2)^2/r^6 - 12 rho (rho + 3 p)   [v1: -(4/3) kappa^2 rho (rho+3p), kappa = 3]
Modified TOV (derived independently by the verifier from the static reduced action, eps -> 0, q prescribed):
   B' = [1 - B - 3 r^2 (q-1)^2 - 3 r^2 rho - 2 s q'' B (B-1)] / D,   nu' = [1 - B - 3 r^2 (q-1)^2 + 3 r^2 p] / (2 B D),   D = r - s q' (1 - 3B)
"""
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.optimize import minimize_scalar, brentq

sys.path.insert(0, "/home/user/vmf/verification")
import nvg_heldout_joint_likelihood_audit as JL  # noqa: E402
import nvg_forward_band_propagation_audit as FB  # noqa: E402

HBARC = 197.3269804
RHO_C = 1.05 * 859.0 ** 4 / 4 / HBARC ** 3      # MeV/fm^3
ELL_KM = 2.2016727557685685
MSUN_KM = 1.476625
CORR = {2.0: (0.378, 1.133), 2.8: (0.581, 1.742), 4.0: (0.364, 1.092)}
res = {"rho_c_MeV_fm3": RHO_C}


def dip_table(n, e, P, n0):
    le, lP = PchipInterpolator(np.log(n), np.log(e)), PchipInterpolator(np.log(n), np.log(np.maximum(P, 1e-12)))
    out = {}
    for s in (0.5, 1.0, 2.0, 4.0):
        def y(nn):
            x = math.exp(le(math.log(nn))) / RHO_C
            p = math.exp(lP(math.log(nn))) / RHO_C
            return math.sqrt(1 + 0.5 * s * x * (x + 3 * p)), x, p
        y0 = y(n0)[0]
        row = {}
        for k, (lo, hi) in CORR.items():
            yy, x, p = y(k * n0)
            D = 100 * (1 - y0 / yy)
            row[str(k)] = {"eps/rho_c": x, "p/rho_c": p, "dW/W0": yy - 1, "D_percent": D, "needed": [lo, hi], "inside": bool(lo <= D <= hi), "shortfall": lo / D}
        out[f"s={s}"] = row
    # can ANY s (beyond the declared scan) put all three densities into the corridor?  D is ~linear in s for small D
    D1 = [out["s=1.0"][str(k)]["D_percent"] for k in CORR]
    lo_s = [CORR[k][0] / d for k, d in zip(CORR, D1)]
    hi_s = [CORR[k][1] / d for k, d in zip(CORR, D1)]
    out["s-window per density (linear estimate) [lo, hi]"] = [[a, b] for a, b in zip(lo_s, hi_s)]
    out["common s-window exists"] = bool(max(lo_s) <= min(hi_s))
    return out


# ------------------------------------------------------------------ hosts
t0 = time.time()
mTW = JL.build_rmf("TW99")
mTW.saturation()
tabTW = mTW.build_table(0.1, 12.0, 250)
res["TW99_n0"] = float(mTW.n0)
res["TW99_dip"] = dip_table(tabTW["n_fm3"], tabTW["eps"], tabTW["P_cons"], float(mTW.n0))
print("TW99 table", time.time() - t0, flush=True)

tabB8 = None
try:
    import nvg_unified_calibration_envelope_probe as env
    import nvg_two_condensate_unified_audit as b2
    orig = env.FIXED_J_MEV
    try:
        env.FIXED_J_MEV = 31.0
        pB = env.calibrate_envelope_point(0.16, 0.62, 60.0, zeta_rmf=0.0165)
    finally:
        env.FIXED_J_MEV = orig
    xs = np.logspace(math.log10(0.1), math.log10(12.0), 220)
    rows = [b2.solve_beta_point(pB, float(x * 0.16)) for x in xs]
    nB = np.array([r["n_fm3"] for r in rows]); eB = np.array([r["eps_MeV_fm3"] for r in rows]); PB = np.array([r["P_MeV_fm3"] for r in rows])
    tabB8 = {"n_fm3": nB, "eps": eB, "P_cons": PB, "P_author": PB, "x": nB / 0.16}
    res["Bridge8_dip"] = dip_table(nB, eB, PB, 0.16)
    print("Bridge8 table", time.time() - t0, flush=True)
except Exception as e:  # noqa
    res["Bridge8_error"] = str(e)[:300]


# ------------------------------------------------------------------ TOV (own implementation; log-pressure enthalpy-free, simple r-integration)
def star_family(tab, s_list=(1.0, 4.0)):
    eos, info = FB.build_eos(tab, crust="sly", match="eps", pressure="consistent")
    Psurf = 1e-9

    def rho_of_p(p):          # dimensionless
        return eos.eps_dedp(p * RHO_C)[0] / RHO_C if p > Psurf / RHO_C else 0.0

    def gr(pc):
        def rhs(r, y):
            m, p = y
            rho = rho_of_p(p)
            B = 1 - 2 * m / r
            return [1.5 * r * r * rho, -(rho + p) * (2 * m / r + 3 * r * r * p) / (2 * r * B)]
        ev = lambda r, y: y[1] - Psurf / RHO_C
        ev.terminal = True; ev.direction = -1
        r0 = 2e-4
        sol = solve_ivp(rhs, (r0, 40), [0.5 * rho_of_p(pc) * r0 ** 3, pc], method="LSODA", rtol=1e-10, atol=1e-18, events=ev, dense_output=True, max_step=0.01)
        return sol

    def modified(pc, s, sol):
        R, M = sol.t[-1], sol.y[0, -1]
        rin = np.linspace(2e-4, R, 4000)
        m_in, p_in = sol.sol(rin)
        p_in = np.maximum(p_in, 0)
        rho_in = np.array([rho_of_p(p) for p in p_in])
        g_in = s * (2 * (m_in - rin ** 3 * rho_in / 2) ** 2 / rin ** 6 - 0.5 * rho_in * (rho_in + 3 * p_in))
        rout = np.geomspace(R, 40 * R, 1500)[1:]
        q = CubicSpline(np.concatenate([rin, rout]), np.concatenate([1 - g_in, 1 - 2 * s * M ** 2 / rout ** 6]))

        def rhs(r, y):
            B, p = y
            inside = p > Psurf / RHO_C
            rho = rho_of_p(p) if inside else 0.0
            pp = p if inside else 0.0
            qv, q1, q2 = q(r), q(r, 1), q(r, 2)
            D = r - s * q1 * (1 - 3 * B)
            N1 = 1 - B - 3 * r * r * (qv - 1) ** 2
            dB = (N1 - 3 * r * r * rho - 2 * s * q2 * B * (B - 1)) / D
            dnu = (N1 + 3 * r * r * pp) / (2 * B * D)
            return [dB, -(rho + pp) * dnu if inside else 0.0]
        ev = lambda r, y: y[1] - Psurf / RHO_C
        ev.terminal = True; ev.direction = -1
        r0 = 2e-4
        B0 = 1 - rho_of_p(pc) * r0 ** 2
        s1 = solve_ivp(rhs, (r0, 40), [B0, pc], method="LSODA", rtol=1e-10, atol=1e-18, events=ev, max_step=0.01)
        Rm = s1.t[-1]
        s2 = solve_ivp(rhs, (Rm, 40 * R), [s1.y[0, -1], 0.0], method="LSODA", rtol=1e-10, atol=1e-18)
        rf = s2.t[-1]
        return Rm, rf * (1 - s2.y[0, -1]) / 2

    pcs = np.geomspace(30.0, min(eos.p_max * 0.97, 1400.0), 40) / RHO_C
    fam = []
    for pc in pcs:
        sol = gr(pc)
        fam.append((pc, sol.t[-1], sol.y[0, -1], sol))
    Mg = np.array([f[2] for f in fam]); Rg = np.array([f[1] for f in fam])
    out = {}

    def refine(fun, i):
        a, b = math.log(pcs[max(i - 1, 0)]), math.log(pcs[min(i + 1, len(pcs) - 1)])
        o = minimize_scalar(lambda lp: -fun(math.exp(lp)), bounds=(a, b), method="bounded", options={"xatol": 1e-5})
        return -o.fun, math.exp(o.x)
    i = int(np.argmax(Mg))
    Mmax_gr, pc_max = refine(lambda pc: gr(pc).y[0, -1], i)
    out["GR"] = {"M_max_Msun": Mmax_gr * ELL_KM / MSUN_KM, "pc_at_Mmax_MeV_fm3": pc_max * RHO_C,
                 "eps_c/rho_c at M_max": rho_of_p(pc_max)}
    xc, pcx = rho_of_p(pc_max), pc_max
    out["GR"]["dW/W0 at centre of M_max star (s=1)"] = math.sqrt(1 + 0.5 * xc * (xc + 3 * pcx)) - 1
    # R(1.4)
    M14 = 1.4 * MSUN_KM / ELL_KM
    j = np.where((Mg[:-1] - M14) * (Mg[1:] - M14) < 0)[0][0]
    pc14 = math.exp(brentq(lambda lp: gr(math.exp(lp)).y[0, -1] - M14, math.log(pcs[j]), math.log(pcs[j + 1]), xtol=1e-7))
    R14 = gr(pc14).t[-1]
    out["GR"]["R_1.4_km"] = R14 * ELL_KM
    for s in s_list:
        def Mmod(pc):
            return modified(pc, s, gr(pc))[1]
        Mm, pcm = refine(Mmod, i)
        # R at fixed gravitational mass 1.4
        pcm14 = math.exp(brentq(lambda lp: Mmod(math.exp(lp)) - M14, math.log(pc14) - 0.05, math.log(pc14) + 0.05, xtol=1e-7))
        Rm14 = modified(pcm14, s, gr(pcm14))[0]
        out[f"gate s={s}"] = {"M_max_Msun": Mm * ELL_KM / MSUN_KM, "delta_M_max_Msun": (Mm - Mmax_gr) * ELL_KM / MSUN_KM,
                              "delta_R_1.4_m": (Rm14 - R14) * ELL_KM * 1e3}
    return out


res["TW99_stars"] = star_family(tabTW)
print("TW99 stars", time.time() - t0, res["TW99_stars"], flush=True)
if tabB8 is not None:
    try:
        res["Bridge8_stars"] = star_family(tabB8, s_list=(1.0,))
        print("Bridge8 stars", time.time() - t0, res["Bridge8_stars"], flush=True)
    except Exception as e:  # noqa
        res["Bridge8_stars_error"] = str(e)[:300]
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps({k: v for k, v in res.items() if "dip" in k}, indent=1, default=float))
