#!/usr/bin/env python3
"""F_w_gauss_bonnet step 4 (C8): the W-GB sector inside neutron stars (TW99 and Bridge8 hosts).

Units: ell = 1, rho_c = 1 (18601 MeV/fm^3), kappa = 3; B = 1 - 2m/r.
(i)  GB inside a static fluid sphere (f1_symbolic): GB = 48 (m - r^3 rho/2)^2/r^6 - 12 rho (rho + 3p);
     tracking condensate w^2 = q = 1 - g, g = s GB/24  ->  at the centre q = 1 + (s/2) x (x + 3 p), W GROWS with density.
(ii) dip D(n) = 1 - y(n0)/y(n), y = W/W0 (m_omega = q_phi W, effective coupling g_omega/y), needed corridor from T4_omega.
(iii) modified TOV with q(r) prescribed from the GR background (first Picard step), from f3_static with matter:
     nu' = (1 - B - 3 r^2 (q-1)^2 + 3 r^2 p)/(2 B D),  D = r - s q'(1 - 3B),
     B' = (1 - B - 3 r^2 (q-1)^2 - 3 r^2 rho - 2 s q'' B (B-1))/D,   p' = -(rho + p) nu'.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

VER = Path("/home/user/vmf/verification")
sys.path.insert(0, str(VER))
import nvg_heldout_joint_likelihood_audit as JL  # noqa: E402
import nvg_forward_band_propagation_audit as FB  # noqa: E402

OUT = Path(__file__).with_suffix(".json")
HBARC = 197.3269804
HC3 = HBARC ** 3
RHO_C = 1.05 * 859.0 ** 4 / 4 / HC3          # MeV/fm^3
ELL_KM = 2.2016727557685685
MSUN_KM = 1.476625
P_SURF = 1e-9 / RHO_C
CORRIDOR = {"2.0": (0.378, 1.133), "2.8": (0.581, 1.742), "4.0": (0.364, 1.092)}
T4_R2 = {"2.0": 0.0713, "2.8": 0.1475, "4.0": 0.2950}   # percent, NVG W-omega mixing alone (T4_omega, verified)


def tw99_inputs():
    m = JL.build_rmf("TW99")
    m.saturation()
    tab = m.build_table(0.1, 12.0, 250)
    return tab, m


def bridge8_inputs(J=31.0, L=60.0):
    import nvg_unified_calibration_envelope_probe as env
    import nvg_two_condensate_unified_audit as b2
    orig = env.FIXED_J_MEV
    try:
        env.FIXED_J_MEV = J
        p = env.calibrate_envelope_point(0.16, 0.62, L, zeta_rmf=0.0165)
    finally:
        env.FIXED_J_MEV = orig
    xs = np.logspace(math.log10(0.1), math.log10(12.0), 220)
    rows = [b2.solve_beta_point(p, float(x * 0.16)) for x in xs]
    n = np.array([r["n_fm3"] for r in rows]); e = np.array([r["eps_MeV_fm3"] for r in rows]); P = np.array([r["P_MeV_fm3"] for r in rows])
    return {"n_fm3": n, "eps": e, "P_cons": P, "P_author": P, "x": n / 0.16}, None


class Host:
    def __init__(self, eos):
        self.eos = eos

    def rho(self, p):  # dimensionless energy density at dimensionless pressure
        if p <= 0:
            return 0.0
        return self.eos.eps_dedp(p * RHO_C)[0] / RHO_C

    def n(self, p):
        return self.eos.n_of_P(p * RHO_C)


def tov_gr(host, pc, rtol=1e-11):
    def rhs(r, y):
        m, p = y
        if p <= 0:
            return [0.0, 0.0]
        rho = host.rho(p)
        B = 1 - 2 * m / r
        nu1 = (1 - B + 3 * r * r * p) / (2 * r * B)
        return [1.5 * r * r * rho, -(rho + p) * nu1]

    def surf(r, y):
        return y[1] - P_SURF
    surf.terminal = True
    surf.direction = -1
    r0 = 1e-6
    rho0 = host.rho(pc)
    sol = solve_ivp(rhs, (r0, 50.0), [0.5 * rho0 * r0 ** 3, pc], method="DOP853", rtol=rtol, atol=1e-16, max_step=0.02, events=surf, dense_output=True)
    R = float(sol.t[-1])
    M = float(sol.y[0, -1])
    return R, M, sol


def profile(host, pc, s, n_in=3000, n_out=1500, far=30.0, dq_extra=None):
    """GR background and the tracking q(r) on it; returns splines for q, q', q''."""
    R, M, sol = tov_gr(host, pc)
    r_in = np.linspace(1e-4, R, n_in)
    m_in, p_in = sol.sol(r_in)
    p_in = np.maximum(p_in, 0.0)
    rho_in = np.array([host.rho(p) for p in p_in])
    g_in = 2 * s * (m_in - r_in ** 3 * rho_in / 2) ** 2 / r_in ** 6 - 0.5 * s * rho_in * (rho_in + 3 * p_in)
    q_in = 1 - g_in
    if dq_extra is not None:
        q_in = q_in + np.array([dq_extra(p) for p in p_in])
    r_out = np.geomspace(R, far * R, n_out)[1:]
    q_out = 1 - 2 * s * M ** 2 / r_out ** 6
    r_all = np.concatenate([r_in, r_out])
    q_all = np.concatenate([q_in, q_out])
    spl = CubicSpline(r_all, q_all)
    return {"R": R, "M": M, "r": r_in, "m": m_in, "p": p_in, "rho": rho_in, "g": g_in, "q": q_in, "spl": spl, "far": far * R}


def tov_mod(host, pc, s, prof, rtol=1e-11):
    spl = prof["spl"]

    def rhs(r, y):
        m, p = y
        rho = host.rho(p) if p > P_SURF else 0.0
        pp = p if p > P_SURF else 0.0
        q, q1, q2 = float(spl(r)), float(spl(r, 1)), float(spl(r, 2))
        B = 1 - 2 * m / r
        D = r - s * q1 * (1 - 3 * B)
        N1 = 1 - B - 3 * r * r * (q - 1) ** 2
        B1 = (N1 - 3 * r * r * rho - 2 * s * q2 * B * (B - 1)) / D
        nu1 = (N1 + 3 * r * r * pp) / (2 * B * D)
        return [m / r - 0.5 * r * B1, -(rho + pp) * nu1 if p > P_SURF else 0.0]

    def surf(r, y):
        return y[1] - P_SURF
    surf.terminal = True
    surf.direction = -1
    r0 = 1e-4
    rho0 = host.rho(pc)
    sol = solve_ivp(rhs, (r0, 50.0), [0.5 * rho0 * r0 ** 3, pc], method="DOP853", rtol=rtol, atol=1e-16, max_step=0.02, events=surf)
    R = float(sol.t[-1])
    mR = float(sol.y[0, -1])
    sol2 = solve_ivp(rhs, (R, prof["far"]), [mR, 0.0], method="DOP853", rtol=rtol, atol=1e-16, max_step=0.5)
    return R, float(sol2.y[0, -1]), mR


def tov_gr_same(host, pc):
    """GR with the same start radius as tov_mod (differences then cancel systematic start errors)."""
    prof0 = {"spl": CubicSpline([0.0, 1.0, 2.0, 1e4], [1.0, 1.0, 1.0, 1.0]), "far": 0.0}
    def rhs(r, y):
        m, p = y
        if p <= P_SURF:
            return [0.0, 0.0]
        rho = host.rho(p)
        B = 1 - 2 * m / r
        return [1.5 * r * r * rho, -(rho + p) * (1 - B + 3 * r * r * p) / (2 * r * B)]

    def surf(r, y):
        return y[1] - P_SURF
    surf.terminal = True
    surf.direction = -1
    r0 = 1e-4
    sol = solve_ivp(rhs, (r0, 50.0), [0.5 * host.rho(pc) * r0 ** 3, pc], method="DOP853", rtol=1e-11, atol=1e-16, max_step=0.02, events=surf)
    return float(sol.t[-1]), float(sol.y[0, -1])


def to_phys(R, M):
    return R * ELL_KM, M * ELL_KM / MSUN_KM


def run_host(name, tab, model, n0):
    t0 = time.time()
    eos, info = FB.build_eos(tab, crust="sly", match="eps", pressure="consistent")
    host = Host(eos)
    out = {"n0_fm3": n0}

    # ---- (ii) local dip at the centre formula
    def p_of_n(nt):
        return brentq(lambda lp: host.n(math.exp(lp)) - nt, math.log(1e-3 / RHO_C), math.log(eos.p_max / RHO_C * 0.999))

    def dy_local(nt, s):
        p = math.exp(p_of_n(nt))
        x = host.rho(p)
        return math.sqrt(1 + 0.5 * s * x * (x + 3 * p)) - 1, x, p

    dip = {}
    for s in (0.5, 1.0, 2.0, 4.0):
        dy0 = dy_local(n0, s)[0]
        row = {}
        for xs in ("2.0", "2.8", "4.0"):
            dy, x, p = dy_local(float(xs) * n0, s)
            D = 100 * (1 - (1 + dy0) / (1 + dy))
            lo, hi = CORRIDOR[xs]
            row[xs] = {"x=eps/rho_c": x, "p/rho_c": p, "delta_W/W0 = delta m_omega/m_omega": dy, "D_percent": D, "needed_percent": [lo, hi],
                       "inside_corridor": bool(lo <= D <= hi), "shortfall_factor_vs_lower_edge": lo / D if D > 0 else None,
                       "D_percent_added_to_T4_R2": D + T4_R2[xs], "R2_plus_gate_inside_corridor": bool(lo <= D + T4_R2[xs] <= hi)}
        dip[f"s={s}"] = row
    out["dip_local_centre_formula"] = dip
    out["delta_W_over_W0_at_n0_s=1 (uniform matter, centre formula)"] = dy_local(n0, 1.0)[0]

    # ---- GR sequence
    pcs = np.geomspace(20.0, min(eos.p_max * 0.98, 1500.0), 46) / RHO_C
    gr = [tov_gr_same(host, pc) for pc in pcs]
    Rg = np.array([g[0] for g in gr]); Mg = np.array([g[1] for g in gr])
    imax = int(np.argmax(Mg))
    out["GR"] = {"M_max": to_phys(Rg[imax], Mg[imax])[1], "R_at_Mmax_km": to_phys(Rg[imax], Mg[imax])[0], "pc_Mmax_MeVfm3": float(pcs[imax] * RHO_C)}

    def refine_max(fM, i0):
        lo, hi = pcs[max(i0 - 1, 0)], pcs[min(i0 + 1, len(pcs) - 1)]
        gr_ = (math.sqrt(5) - 1) / 2
        a, b = math.log(lo), math.log(hi)
        c, d = b - gr_ * (b - a), a + gr_ * (b - a)
        fc, fd = fM(math.exp(c)), fM(math.exp(d))
        for _ in range(22):
            if fc > fd:
                b, d, fd = d, c, fc
                c = b - gr_ * (b - a); fc = fM(math.exp(c))
            else:
                a, c, fc = c, d, fd
                d = a + gr_ * (b - a); fd = fM(math.exp(d))
        return math.exp(0.5 * (a + b))

    pc_max = refine_max(lambda pc: tov_gr_same(host, pc)[1], imax)
    Rm, Mm = tov_gr_same(host, pc_max)
    out["GR"].update({"M_max_refined": to_phys(Rm, Mm)[1], "R_at_Mmax_refined_km": to_phys(Rm, Mm)[0], "pc_Mmax_refined_MeVfm3": pc_max * RHO_C,
                      "n_c_Mmax_over_n0": host.n(pc_max) / n0, "x_c_Mmax": host.rho(pc_max)})

    def pc_for_mass(target, fM):
        m_t = target * MSUN_KM / ELL_KM
        return math.exp(brentq(lambda lp: fM(math.exp(lp)) - m_t, math.log(pcs[0]), math.log(pc_max), xtol=1e-12))

    pc14 = pc_for_mass(1.4, lambda pc: tov_gr_same(host, pc)[1])
    R14, M14 = tov_gr_same(host, pc14)
    out["GR"].update({"R_1p4_km": to_phys(R14, M14)[0], "pc_1p4_MeVfm3": pc14 * RHO_C, "n_c_1p4_over_n0": host.n(pc14) / n0})
    dRdM_14 = None

    # ---- (iii) modified stars
    variants = {"gate_only": None}
    if model is not None:
        # NVG identity (anchor A6 / T4 reading R2): lambda W0^4 y^4 (y^2 - 1) = g_omega(n)^2 n^2/m_omega^2 ; delta q = y^2 - 1
        Lam4 = 1.05 * 859.0 ** 4

        def dq_A6(p):
            if p <= P_SURF:
                return 0.0
            nb = host.n(p) * HC3
            if nb <= 0:
                return 0.0
            gw, _ = model.coupling("w", nb)
            rhs_ = gw ** 2 * nb ** 2 / model.p["m_w"] ** 2 / Lam4
            y = brentq(lambda yy: yy ** 4 * (yy ** 2 - 1) - rhs_, 1.0, 1.5)
            return y * y - 1
        variants["A6_plus_gate"] = dq_A6
        out["A6_delta_q_at_n0,2n0,4n0"] = [dq_A6(math.exp(p_of_n(k * n0))) for k in (1.0, 2.0, 4.0)]
    mod = {}
    for vname, dq in variants.items():
        for s in (1.0, 4.0):
            key = f"{vname}, s={s}"
            def M_mod(pc, s=s, dq=dq):
                pr = profile(host, pc, s, dq_extra=dq)
                return tov_mod(host, pc, s, pr)
            # at fixed central pressure
            R1, M1, mR1 = M_mod(pc_max)
            R2, M2, mR2 = M_mod(pc14)
            # M_max shift: dM at fixed pc (dM/dpc = 0 at the maximum) ; R(1.4): dR|_M = dR|_pc - (dR/dM)_GR dM|_pc
            eps_ = 1.02
            Ra, Ma = tov_gr_same(host, pc14 * eps_)
            dRdM = (Ra - R14) / (Ma - M14)
            dM_max = (M1 - Mm) * ELL_KM / MSUN_KM
            dM_14 = (M2 - M14) * ELL_KM / MSUN_KM
            dR_14_pc = (R2 - R14) * ELL_KM
            dR_14_M = dR_14_pc - dRdM * (M2 - M14) * ELL_KM
            pr = profile(host, pc_max, s, dq_extra=dq)
            rr = pr["r"]
            mod[key] = {"delta_M_max_Msun": dM_max, "M_max_mod": out["GR"]["M_max_refined"] + dM_max,
                        "delta_R_at_Mmax_fixed_pc_km": (R1 - Rm) * ELL_KM,
                        "delta_M_at_pc(1.4)_Msun": dM_14, "delta_R_1p4_fixed_pc_km": dR_14_pc, "delta_R_1p4_fixed_M_km": dR_14_M,
                        "centre_Mmax": {"g": float(pr["g"][0]), "q": float(pr["q"][0]), "delta_W/W0": float(math.sqrt(pr["q"][0]) - 1)},
                        "surface_Mmax": {"g": float(pr["g"][-1]), "u": float(2 * pr["M"] / pr["R"] ** 3)},
                        "max_|s q'(1-3B)/r|_Mmax": float(np.max(np.abs(s * pr["spl"](rr, 1) * (1 - 3 * (1 - 2 * pr["m"] / rr)) / rr))),
                        "radius_where_GB_changes_sign_over_R": float(rr[np.argmax(pr["g"] > 0)] / pr["R"]) if np.any(pr["g"] > 0) else None,
                        "TW99_still_above_2.07": bool(out["GR"]["M_max_refined"] + dM_max >= 2.07) if name == "TW99" else None}
            print(name, key, {k: v for k, v in mod[key].items() if not isinstance(v, dict)}, flush=True)
    out["modified_TOV"] = mod

    # ---- in-star profile of delta W at given densities (M_max star and 1.4 star), s = 1
    inst = {}
    for label, pc in (("M_max star", pc_max), ("1.4 Msun star", pc14)):
        pr = profile(host, pc, 1.0)
        ns = np.array([host.n(p) if p > P_SURF else 0.0 for p in pr["p"]]) / n0
        row = {"n_c_over_n0": float(ns[0]), "delta_W/W0_centre": float(math.sqrt(pr["q"][0]) - 1)}
        for xs in (1.0, 2.0, 2.8, 4.0):
            if ns[0] > xs:
                i = int(np.argmin(np.abs(ns - xs)))
                row[f"n={xs} n0"] = {"r_over_R": float(pr["r"][i] / pr["R"]), "delta_W/W0_in_star": float(math.sqrt(pr["q"][i]) - 1),
                                     "local_centre_formula": dy_local(xs * n0, 1.0)[0]}
        inst[label] = row
    out["in_star_delta_W_s=1"] = inst

    # ---- EOS feedback bound (omega mass up by delta y): |dP/P| <= 2 delta y P_v/P
    if model is not None:
        fb = {}
        for xs in (2.0, 2.8, 4.0):
            nb = xs * n0 * HC3
            gw, _ = model.coupling("w", nb)
            Pv = 0.5 * gw ** 2 * nb ** 2 / model.p["m_w"] ** 2 / HC3
            p = math.exp(p_of_n(xs * n0))
            dy = dy_local(xs * n0, 1.0)[0]
            fb[str(xs)] = {"P_MeVfm3": p * RHO_C, "P_vector_MeVfm3": Pv, "delta_y": dy, "dP/P_estimate": -2 * dy * Pv / (p * RHO_C)}
        out["EOS_feedback_estimate_s=1"] = fb
        out["EOS_feedback_note"] = ("pressure change from the heavier omega is <= ~1e-3 at 4 n0 (needed by the passing family: -19..-21 percent at 1.5-2 n0, +4.9 percent at 4 n0);"
                                    " not propagated through TOV, bounded: |delta M_max| <~ 1e-3 Msun")
    out["wall_s"] = time.time() - t0
    return out


def main():
    res = {"rho_c_MeV_fm3": RHO_C, "corridor_percent": CORRIDOR}
    tab, model = tw99_inputs()
    res["TW99"] = run_host("TW99", tab, model, 0.153)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    tab, model = bridge8_inputs()
    res["Bridge8"] = run_host("Bridge8", tab, model, 0.16)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("GR", "dip_local_centre_formula", "in_star_delta_W_s=1", "EOS_feedback_estimate_s=1")} for k, v in res.items() if isinstance(v, dict) and "GR" in v}, indent=1, default=float))


if __name__ == "__main__":
    main()
