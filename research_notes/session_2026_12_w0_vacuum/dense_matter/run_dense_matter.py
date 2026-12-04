#!/usr/bin/env python3
"""Direction 2 (dense matter): can baryonic matter stabilise W = 0?  Driver; writes partial_*.json as it goes.

Run: cd /home/user/vmf && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=verification:research_notes/session_2026_12_w0_vacuum/dense_matter \
     .venv-research/bin/python -B research_notes/session_2026_12_w0_vacuum/dense_matter/run_dense_matter.py [stage ...]
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq

import dm_core as D

HERE = Path(__file__).resolve().parent
T0 = time.time()


def dump(name, obj):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    (HERE / name).write_text(json.dumps(obj, indent=1, default=conv, allow_nan=True))
    print(f"[{time.time() - T0:7.1f}s] wrote {name}", flush=True)


def mev4_to_fm(x):
    return x / D.HC3


# =============================================================================== validation
def walecka_sw(Cs2=357.4, Cv2=273.8):
    """Walecka sigma-omega MFT in SNM (dimensionless C_s^2 = g_s^2 M^2/m_s^2, C_v^2 = g_v^2 M^2/m_v^2)."""
    M, g = 939.0, 4
    cs, cv = Cs2 / M ** 2, Cv2 / M ** 2

    def state(kF):
        n = g * kF ** 3 / (6 * D.PI2)
        f = lambda Ms: Ms - M + cs * float(D.fermi(n, Ms, g)[4])
        Ms = brentq(f, 1e-9 * M, M, xtol=1e-14)
        _, E, ek, pk, _ = D.fermi(n, Ms, g)
        eps = float(ek) + (M - Ms) ** 2 / (2 * cs) + 0.5 * cv * n * n
        p = float(pk) - (M - Ms) ** 2 / (2 * cs) + 0.5 * cv * n * n
        return {"n": n, "Ms": Ms, "eps": eps, "p": p, "EA": eps / n - M}

    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda k: state(k)["EA"], bounds=(200.0, 350.0), method="bounded", options={"xatol": 1e-10})
    kF = float(r.x)
    s0 = state(kF)
    h = 1e-3 * kF
    n0 = s0["n"]
    # K = 9 n^2 d^2(E/A)/dn^2 via k: use finite differences in n
    def EA_n(n):
        return state((6 * D.PI2 * n / g) ** (1 / 3))["EA"]
    dn = 1e-3 * n0
    K = 9 * n0 ** 2 * (EA_n(n0 + dn) - 2 * EA_n(n0) + EA_n(n0 - dn)) / dn ** 2
    hi = []
    for kfm in (5.0, 10.0, 20.0, 40.0):
        st = state(kfm * D.HC)
        asym = 4 * D.PI2 * M ** 2 / (Cs2 * g * (kfm * D.HC) ** 2)
        hi.append({"kF_fm": kfm, "Mstar_over_M": st["Ms"] / M, "asymptotic_4pi2M2_over_Cs2_g_kF2": asym,
                   "ratio": (st["Ms"] / M) / asym, "p_over_eps": st["p"] / st["eps"]})
    return {"Cs2": Cs2, "Cv2": Cv2, "kF_sat_fm": kF / D.HC, "EA_sat_MeV": s0["EA"], "Mstar_over_M_sat": s0["Ms"] / M, "K_MeV": K,
            "pass_saturation_declared_tolerances_kF1.42_Ms0.556": bool(abs(kF / D.HC - 1.42) < 0.01 and abs(s0["EA"] + 15.75) < 0.15 and abs(s0["Ms"] / M - 0.556) < 0.005),
            "pass_saturation_SW1986_kF1.30_Ms0.541_K545": bool(abs(kF / D.HC - 1.30) < 0.01 and abs(s0["EA"] + 15.75) < 0.15 and abs(s0["Ms"] / M - 0.541) < 0.005 and abs(K - 545) < 10),
            "high_density_chiral_restoration_limit": hi,
            "pass_restoration_limit": bool(abs(hi[-1]["ratio"] - 1) < 0.05 and hi[-1]["p_over_eps"] > 0.95)}


def stage_validation():
    out = {}
    # V1 constant density
    rows = []
    for Pc in (50.0, 300.0, 1000.0, 5000.0):
        r = D.tov(lambda P: 1000.0, Pc, p_surf=1e-12, max_step=0.02)
        C = 2 * r["M"] * D.M_SUN_KM / r["R"]
        pc_an = 1000.0 * (1 - math.sqrt(1 - C)) / (3 * math.sqrt(1 - C) - 1)
        rows.append({"P_c": Pc, "M": r["M"], "R": r["R"], "rel_err_pc_vs_Schwarzschild_interior": pc_an / Pc - 1})
    out["V1_constant_density"] = {"rows": rows, "pass": bool(max(abs(x["rel_err_pc_vs_Schwarzschild_interior"]) for x in rows) < 1e-6)}
    # V2 MIT bag
    def bag_branch(B, n=70, lo=0.3, hi=30.0):
        pcs = np.geomspace(lo * B, hi * B, n)
        ms = []
        for pc in pcs:
            r = D.tov(lambda P: 3 * P + 4 * B, pc, p_surf=1e-12 * B, max_step=0.05 * math.sqrt(57.53 / B))
            ms.append((pc, r["M"], r["R"]))
        return ms

    def refine_max(fun_M, lnpc_grid, Mvals):
        i = int(np.argmax(Mvals))
        from scipy.optimize import minimize_scalar
        a, b = lnpc_grid[max(i - 1, 0)], lnpc_grid[min(i + 1, len(lnpc_grid) - 1)]
        r = minimize_scalar(lambda x: -fun_M(x)[0], bounds=(a, b), method="bounded", options={"xatol": 1e-7})
        M, R = fun_M(float(r.x))
        return float(math.exp(r.x)), M, R

    mit = {}
    for b14 in (145.0, 155.0, 614.86):
        B = b14 ** 4 / D.HC3
        br = bag_branch(B)
        lnpc = np.log([x[0] for x in br])
        Mv = np.array([x[1] for x in br])

        def fM(x, B=B):
            r = D.tov(lambda P: 3 * P + 4 * B, math.exp(x), p_surf=1e-12 * B, max_step=0.02 * math.sqrt(57.53 / B))
            return r["M"], r["R"]
        pc, M, R = refine_max(fM, lnpc, Mv)
        mit[str(b14)] = {"B_MeV_fm3": B, "M_max": M, "R_Mmax_km": R, "Pc_over_B": pc / B, "eps_c_over_B": (3 * pc + 4 * B) / B,
                         "M_max_sqrtB": M * math.sqrt(B), "R_sqrtB": R * math.sqrt(B), "pc_over_epsc": pc / (3 * pc + 4 * B)}
    inv = [v["M_max_sqrtB"] for v in mit.values()]
    out["V2_MIT_bag"] = {"rows": mit, "witten_scaling_rel_spread": (max(inv) - min(inv)) / np.mean(inv),
                         "pass": bool(abs(mit["145.0"]["M_max"] - 2.0) < 0.06 and 10.5 < mit["145.0"]["R_Mmax_km"] < 11.5
                                      and (max(inv) - min(inv)) / np.mean(inv) < 1e-4),
                         "reference": "Witten 1984 PRD 30 272; Alcock, Farhi, Olinto 1986 ApJ 310 261; Haensel, Zdunik, Schaeffer 1986 A&A 160 121: M_max ~ 2.0 Msun, R ~ 11 km at B^(1/4) = 145 MeV (massless quarks)"}
    # V3 Walecka
    w_sw = walecka_sw(357.4, 273.8)
    w_74 = walecka_sw(267.1, 195.9)
    out["V3_Walecka"] = {
        "declared": "C_s^2 = 357.4, C_v^2 = 273.8 with kF = 1.42, M*/M = 0.556 (declared before compute)",
        "deviation_from_declaration": "the declared pairing was wrong: 357.4/273.8 is the Serot-Walecka (Adv. Nucl. Phys. 16, 1986) MFT set at kF = 1.30 fm^-1 (M*/M = 0.541, K = 545 MeV); kF = 1.42 fm^-1, M*/M = 0.556 belong to Walecka's 1974 set C_s^2 = 267.1, C_v^2 = 195.9. Both sets are computed; each is checked against its own published saturation point.",
        "SW1986_set": w_sw, "Walecka1974_set": w_74,
        "pass": bool(w_sw["pass_saturation_SW1986_kF1.30_Ms0.541_K545"] and w_74["pass_saturation_declared_tolerances_kF1.42_Ms0.556"]
                     and w_sw["pass_restoration_limit"] and w_74["pass_restoration_limit"])}
    # V4 Maxwell analytic: free nucleon gas (M_N, SNM) vs massless gas + bag B_test
    Bt = 3.0e10  # MeV^4 (B^(1/4) = 416 MeV; massless p = 0 at mu = 1154 MeV > M_N)

    def pN(mu):
        if mu <= D.MN:
            return 0.0
        k = math.sqrt(mu * mu - D.MN ** 2)
        n = 2 * k ** 3 / (3 * D.PI2)
        return float(D.fermi(n, D.MN, 4)[3])

    def pA(mu):
        return mu ** 4 / (6 * D.PI2) - Bt
    mu_exact = brentq(lambda m: pA(m) - pN(m), 950.0, 3000.0, xtol=1e-13, rtol=1e-15)
    # general routine: tabulate both branches canonically and intersect
    ns = np.geomspace(0.05 * D.N0, 400 * D.N0, 4000)
    _, EN, eN, pNt, _ = D.fermi(ns, D.MN, 4)
    kA = np.cbrt(1.5 * D.PI2 * ns)
    muA = kA
    pAt = kA ** 4 / (6 * D.PI2) - Bt
    mu_gen = intersect_p_of_mu(EN, pNt, muA, pAt)
    out["V4_Maxwell_analytic"] = {"B_test_MeV4": Bt, "mu_t_exact": mu_exact, "mu_t_general_routine": mu_gen,
                                  "rel_err": mu_gen / mu_exact - 1, "pass": bool(abs(mu_gen / mu_exact - 1) < 1e-8)}
    # V5 Frontier-15 scales
    import nvg_frontier15_baby_universe_israel_larged as f15
    sc = f15._nvg_vacuum_scales()
    out["V5_frontier15_scales"] = {"author": sc, "own": hayward_scales(D.B_QUARTIC),
                                   "pass": bool(abs(hayward_scales(D.B_QUARTIC)["ell_km"] / sc["ell_NVG_km"] - 1) < 1e-9)}
    dump("partial_validation.json", out)
    return out


def hayward_scales(rho_mev4):
    import nvg_frontier4_hayward_qnm_shadow_lisa as f4
    ell_inv = math.sqrt((8.0 * math.pi / 3.0) * f4.G_N_MEV_M2 * rho_mev4)
    ell_km = (f4.HBARC_MEV_FM / ell_inv) * 1e-18
    M_crit = (ell_km / f4.EXTREMAL_L_TILDE) / f4.M_SUN_KM
    M_baby = 0.5 * ell_km / f4.M_SUN_KM  # r_s = ell (thin-wall BGG limit, refute check 1b)
    return {"rho_MeV4": rho_mev4, "ell_km": ell_km, "M_crit_Hayward_Msun": M_crit, "M_baby_BGG_Msun": M_baby}


def intersect_p_of_mu(mu1, p1, mu2, p2):
    """mu at which two tabulated p(mu) curves cross (both monotone in mu); linear-then-spline refinement."""
    mu1, p1, mu2, p2 = map(lambda a: np.asarray(a, float), (mu1, p1, mu2, p2))
    o1, o2 = np.argsort(mu1), np.argsort(mu2)
    mu1, p1, mu2, p2 = mu1[o1], p1[o1], mu2[o2], p2[o2]
    k1 = np.concatenate([[True], np.diff(mu1) > 0]); k2 = np.concatenate([[True], np.diff(mu2) > 0])
    mu1, p1, mu2, p2 = mu1[k1], p1[k1], mu2[k2], p2[k2]
    lo, hi = max(mu1[0], mu2[0]), min(mu1[-1], mu2[-1])
    if not lo < hi:
        return None
    s1, s2 = PchipInterpolator(mu1, p1), PchipInterpolator(mu2, p2)
    g = np.linspace(lo, hi, 4000)
    d = s2(g) - s1(g)
    idx = np.where(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
    if idx.size == 0:
        return None
    i = idx[0]
    return float(brentq(lambda m: float(s2(m) - s1(m)), g[i], g[i + 1], xtol=1e-12, rtol=1e-15))


# =============================================================================== (a) scans
ONECOMP_CONFIGS = []
for gname, gom in (("orig_g10.12", D.G_OMEGA_ORIG), ("bridge8_g12.2076", None)):
    for pot in ("quartic", "MS517", "MS250"):
        for vec in ("stk", "nc"):
            ONECOMP_CONFIGS.append((gname, gom, pot, vec))


def make_model(gom, pot, vec, p8=None):
    g = gom if gom is not None else p8.g_omega
    q = D.Q_PHI if gom is not None else p8.q_phi
    return D.OneComp(g_omega=g, q_phi=q, pot=pot, vec=vec)


def stage_scans(p8):
    xs = np.geomspace(0.05, 1e4, 150)
    out = {"n_over_n0_grid": xs.tolist(), "configs": {}}
    for gname, gom, pot, vec in ONECOMP_CONFIGS:
        m = make_model(gom, pot, vec, p8)
        for matter in ("snm", "beta"):
            key = f"{gname}|{pot}|{vec}|{matter}"
            rows = []
            for x in xs:
                r = D.scan_fixed_n(m, matter, x * D.N0)
                rows.append({"x": float(x), "y_glob": r["y_glob"], "local_minima_y": r["local_minima_y"],
                             "eps_y0_minus_glob_MeVfm3": mev4_to_fm(r["eps_at_y0"] - r["eps_glob"]) if np.isfinite(r["eps_at_y0"]) else None})
            yg = np.array([r["y_glob"] for r in rows])
            near0 = [r["x"] for r in rows if r["y_glob"] <= 0.1]
            cross1 = [r["x"] for r in rows if r["y_glob"] > 1.0]
            with_abn = [r["x"] for r in rows if any(y <= 0.1 for y in r["local_minima_y"])]
            out["configs"][key] = {"C_v_MeV-2": m.Cv, "U0_MeV4": D.U0_of(pot), "rows": rows,
                                   "min_y_glob": float(yg.min()), "x_at_min_y_glob": float(xs[int(np.argmin(yg))]),
                                   "first_x_glob_y_le_0.1": (near0[0] if near0 else None),
                                   "first_x_y_glob_gt_1": (cross1[0] if cross1 else None),
                                   "first_x_local_min_y_le_0.1": (with_abn[0] if with_abn else None),
                                   "y_glob_at_1e4n0": float(yg[-1])}
            print(f"[{time.time() - T0:7.1f}s] scan {key}: min y_glob {yg.min():.4f}, near0 from {near0[0] if near0 else None}", flush=True)
    dump("partial_scans.json", out)
    return out


def branch_tables(m, matter, x_lo, x_hi, npts=500):
    """canonical branches: N = local min with the largest y, A = local min with y <= 0.1 (if any)."""
    xs = np.geomspace(x_lo, x_hi, npts)
    N, A, glob = [], [], []
    for x in xs:
        n = x * D.N0
        fun = (lambda yy, n=n: m.eval(matter, n, yy)["eps"])
        e = fun(D.Y_GRID)
        mins = [D.refine_min(fun, D.Y_GRID, i) for i in D.local_minima(e)]
        if not mins:
            continue
        g = min(mins, key=lambda t: t[1])
        glob.append((x, g[0]))
        yN = max(mins, key=lambda t: t[0])
        if yN[0] > 0.1:
            st = m.eval(matter, n, np.array([yN[0]]))
            N.append((n, yN[0], float(st["eps"][0]), float(st["mu"][0]), float(st["p"][0])))
        ab = [t for t in mins if t[0] <= 0.1]
        if ab:
            yA = min(ab, key=lambda t: t[0])
            st = m.eval(matter, n, np.array([yA[0]]))
            A.append((n, yA[0], float(st["eps"][0]), float(st["mu"][0]), float(st["p"][0])))
    return np.array(N), np.array(A), glob


def maxwell(m, matter, x_lo, x_hi, npts=500):
    N, A, glob = branch_tables(m, matter, x_lo, x_hi, npts)
    res = {"matter": matter, "x_range": [x_lo, x_hi], "n_N_branch_points": int(len(N)), "n_A_branch_points": int(len(A))}
    # global-minimum jump at fixed n
    gx = np.array([g[0] for g in glob]); gy = np.array([g[1] for g in glob])
    j = np.where((gy[:-1] > 0.1) & (gy[1:] <= 0.1))[0]
    if j.size:
        res["fixed_n_switch_x_bracket"] = [float(gx[j[0]]), float(gx[j[0] + 1])]
        res["y_glob_just_below_switch"] = float(gy[j[0]])
        res["y_glob_just_above_switch"] = float(gy[j[0] + 1])
    if len(N) < 5 or len(A) < 5:
        res["first_order"] = False
        res["note"] = "no coexisting abnormal (y <= 0.1) local minimum branch over the range: continuous or absent"
        return res
    mu_t = intersect_p_of_mu(N[:, 3], N[:, 4], A[:, 3], A[:, 4])
    if mu_t is None:
        res["first_order"] = None
        res["note"] = "branches do not cross in p(mu) within the overlap"
        return res
    def at(B, mu):
        o = np.argsort(B[:, 3])
        Bs = B[o]
        return {k: float(PchipInterpolator(Bs[:, 3], Bs[:, i])(mu)) for k, i in (("n", 0), ("y", 1), ("eps", 2), ("p", 4))}
    sN, sA = at(N, mu_t), at(A, mu_t)
    p_t = 0.5 * (sN["p"] + sA["p"])
    res.update({"first_order": True, "mu_t_MeV": mu_t, "p_t_MeV_fm3": mev4_to_fm(p_t),
                "n_normal_fm3": sN["n"] / D.HC3, "n_abnormal_fm3": sA["n"] / D.HC3,
                "n_normal_over_n0": sN["n"] / D.N0, "n_abnormal_over_n0": sA["n"] / D.N0,
                "y_normal": sN["y"], "y_abnormal": sA["y"],
                "eps_normal_MeV_fm3": mev4_to_fm(sN["eps"]), "eps_abnormal_MeV_fm3": mev4_to_fm(sA["eps"]),
                "Delta_eps_latent_MeV_fm3": mev4_to_fm(sA["eps"] - sN["eps"]),
                "Delta_eps_over_eps_normal": (sA["eps"] - sN["eps"]) / sN["eps"],
                "per_baryon_heat_check_MeV": (sA["eps"] / sA["n"] - sN["eps"] / sN["n"]) + p_t * (1 / sA["n"] - 1 / sN["n"]),
                "p_mismatch_rel": abs(sN["p"] - sA["p"]) / max(abs(p_t), 1.0)})
    if "fixed_n_switch_x_bracket" in res:
        xb = res["fixed_n_switch_x_bracket"]
        res["fixed_n_switch_inside_coexistence"] = bool(res["n_normal_over_n0"] <= xb[1] and xb[0] <= res["n_abnormal_over_n0"])
    return res


def gc_maxwell_snm(m, mu_lo, mu_hi):
    """grand-canonical SNM: y_opt(mu) = argmax_y p(mu, y); locate the jump to y <= 0.1."""
    def best(mu):
        p, n, eps = D.snm_gc(m, mu, D.Y_GRID)
        i = int(np.nanargmax(p))
        return D.Y_GRID[i], p[i], n[i]
    def side(mu):
        return 1.0 if best(mu)[0] <= 0.1 else -1.0
    if side(mu_lo) == side(mu_hi):
        return None
    a, b = mu_lo, mu_hi
    for _ in range(60):
        c = 0.5 * (a + b)
        if side(c) == side(a):
            a = c
        else:
            b = c
    ya, pa, na = best(a)
    yb, pb, nb = best(b)
    return {"mu_t_MeV": 0.5 * (a + b), "p_t_MeV_fm3": mev4_to_fm(0.5 * (pa + pb)), "y_below": float(ya), "y_above": float(yb),
            "n_below_fm3": na / D.HC3, "n_above_fm3": nb / D.HC3}


def stage_transitions(p8, scans):
    out = {}
    for key, c in scans["configs"].items():
        gname, pot, vec, matter = key.split("|")
        if c["first_x_glob_y_le_0.1"] is None:
            out[key] = {"transition": "none", "reason": "global minimum never at y <= 0.1 on n/n0 in [0.05, 1e4]",
                        "min_y_glob": c["min_y_glob"], "y_glob_at_1e4n0": c["y_glob_at_1e4n0"]}
            continue
        gom = D.G_OMEGA_ORIG if gname.startswith("orig") else None
        m = make_model(gom, pot, vec, p8)
        xs = np.array(c["n_over_n0_grid"]) if "n_over_n0_grid" in c else np.array(scans["n_over_n0_grid"])
        x_star = c["first_x_glob_y_le_0.1"]
        i = int(np.searchsorted(xs, x_star))
        x_lo, x_hi = float(xs[max(i - 6, 0)]), float(xs[min(i + 6, len(xs) - 1)])
        res = maxwell(m, matter, x_lo, x_hi, npts=260 if matter == "snm" else 160)
        # fine fixed-n switch
        def glob_y(x):
            return D.scan_fixed_n(m, matter, x * D.N0)["y_glob"]
        a, b = x_lo, x_hi
        if glob_y(a) > 0.1 and glob_y(b) <= 0.1:
            for _ in range(40):
                cc = math.sqrt(a * b)
                if glob_y(cc) > 0.1:
                    a = cc
                else:
                    b = cc
            res["n_star_fixed_n_over_n0"] = math.sqrt(a * b)
            res["n_star_fixed_n_fm3"] = math.sqrt(a * b) * D.N0_FM3
            res["y_glob_left"], res["y_glob_right"] = glob_y(a), glob_y(b)
            res["order_from_fixed_n"] = "first (y jumps)" if glob_y(a) - glob_y(b) > 0.05 else "continuous or weakly first order"
        if matter == "snm" and res.get("first_order"):
            g = gc_maxwell_snm(m, 0.9 * res["mu_t_MeV"], 1.1 * res["mu_t_MeV"])
            res["grand_canonical_check"] = g
            if g:
                res["gc_vs_canonical_mu_rel"] = g["mu_t_MeV"] / res["mu_t_MeV"] - 1
        out[key] = res
        print(f"[{time.time() - T0:7.1f}s] transition {key}: {json.dumps({k: res.get(k) for k in ('first_order', 'mu_t_MeV', 'p_t_MeV_fm3', 'n_normal_over_n0', 'n_abnormal_over_n0', 'n_star_fixed_n_over_n0')}, default=float)}", flush=True)
    dump("partial_transitions.json", out)
    return out


# =============================================================================== Bridge8 full functional
def stage_bridge8(p8):
    import nvg_two_condensate_unified_audit as law2
    out = {"params": p8.to_frozen_dict(), "U_W0_MeV4": law2.U_W(0.0, p8)}
    Wg = np.unique(np.concatenate([[0.0], np.geomspace(1e-3, 0.05, 30) * p8.W0, np.linspace(0.05, 3.0, 600) * p8.W0]))
    Mg = np.linspace(0, 1.3 * p8.M_N, 701)
    xs = [0.5, 1, 2, 4, 6, 10, 30, 100, 300, 1000, 3000]
    land = {}
    for stk in (True, False):
        for pot in ("quartic", "MS517", "MS250"):
            key = f"{'stk' if stk else 'nc'}|{pot}|snm"
            rows = []
            for x in xs:
                n = x * p8.n0_nat
                E = D.b8_energy_WM(p8, n / 2, n / 2, Wg, Mg, pot=pot, stk=stk)
                Emin = E.min(axis=1)
                i = int(np.argmin(Emin))
                loc = D.local_minima(Emin)
                # in-medium curvature at W = 0 (M relaxed): fit E(W) = E0 + m2 W^2/2 on W <= 0.02 W0
                sel = Wg <= 0.02 * p8.W0
                cf = np.polyfit(Wg[sel] ** 2, Emin[sel], 1)
                m2 = 2 * cf[0]
                rows.append({"x": x, "W_glob_over_W0": float(Wg[i] / p8.W0), "M_glob_MeV": float(Mg[int(E[i].argmin())]),
                             "local_minima_W_over_W0": [float(Wg[k] / p8.W0) for k in loc],
                             "E_W0_minus_Emin_MeV_fm3": mev4_to_fm(Emin[0] - Emin[i]),
                             "m2_W_at_W0eq0_MeV2": float(m2),
                             "W0eq0_is_local_min": bool(m2 > 0),
                             "W0eq0_grid_left_edge_min_flag": bool(0 in loc)})
            land[key] = rows
            print(f"[{time.time() - T0:7.1f}s] bridge8 landscape {key}: W_glob/W0 {[round(r['W_glob_over_W0'], 3) for r in rows]}", flush=True)
    out["landscape_snm"] = land
    chk = []
    for x in (1.0, 6.0):
        n = x * p8.n0_nat
        st = law2.solve_zero_t_state(p8, n / 2, n / 2)
        E = D.b8_energy_WM(p8, n / 2, n / 2, np.array([st["W"]]), np.array([st["M"]]))[0, 0]
        chk.append({"x": x, "own_functional": float(E), "law2_eps": st["eps"], "rel": float(E / st["eps"] - 1)})
    out["own_functional_vs_law2"] = chk
    # beta equilibrium: normal branch (author's solver) vs W = 0 branch (M = 0, Phi = 0, A0/rho0 solved)
    import nvg_unified_trace_anomaly_dilaton_bridge as td
    beta_cmp = {}
    for stk in (True, False):
        for pot in ("quartic", "MS517", "MS250"):
            key = f"{'stk' if stk else 'nc'}|{pot}|beta"
            rows = []
            g = None
            for x in (1, 2, 4, 6, 8, 12, 20, 30):
                nf = x * p8.n0_fm3
                try:
                    st = td._solve_beta_custom(p8, nf, evac_mev=(None if pot == "quartic" else (517.0282 if pot == "MS517" else 250.0)),
                                               stueckelberg_on=stk, guess=g)
                    g = (st["W_MeV"], st["Phi_s_MeV"], st["A0_MeV"])
                    epsN = st["eps_MeV_fm3"]
                    muN = st.get("mu_n_MeV")
                except Exception as e:  # noqa: BLE001
                    rows.append({"x": x, "error": str(e)[:120]})
                    continue
                w0 = b8_W0_branch_beta(p8, nf, pot, stk)
                rows.append({"x": x, "W_over_W0_normal": st["W_over_W0"], "eps_normal": epsN, "eps_W0branch": w0["eps_MeV_fm3"],
                             "eps_W0_minus_normal_MeV_fm3": w0["eps_MeV_fm3"] - epsN, "x_p_W0branch": w0["x_p"]})
            beta_cmp[key] = rows
    out["beta_normal_vs_W0_branch"] = beta_cmp
    dump("partial_bridge8.json", out)
    return out


def b8_W0_branch_beta(p8, nf, pot, stk):
    """Bridge8 at W = 0 in beta equilibrium: Phi = 0, M = 0 (exact stationary point), A0 and rho0 from their equations."""
    import nvg_two_condensate_unified_audit as law2
    n = nf * p8.hbar_c ** 3
    Wv = 0.0 if stk else p8.W0

    def parts(xp):
        npp, nn = xp * n, (1 - xp) * n
        F, A0, rho0, Pv = D.b8_vector(p8, np.array([Wv]), n, npp - nn)
        kp, kn = (3 * D.PI2 * npp) ** (1 / 3), (3 * D.PI2 * nn) ** (1 / 3)
        mup = kp + p8.g_omega * A0[0] + 0.5 * p8.g_rho * rho0[0]
        mun = kn + p8.g_omega * A0[0] - 0.5 * p8.g_rho * rho0[0]
        return F[0], mup, mun, kp, kn

    def res(xp):
        F, mup, mun, kp, kn = parts(xp)
        return mun - mup - law2.lepton_mu_from_np(xp * n)
    xp = brentq(res, 1e-6, 0.499, xtol=1e-12)
    F, mup, mun, kp, kn = parts(xp)
    le, lp = law2.lepton_eps_prs(law2.lepton_mu_from_np(xp * n))
    eps = float(D.fermi(xp * n, 0.0, 2)[2] + D.fermi((1 - xp) * n, 0.0, 2)[2]) + le + float(D.U_of_y(0.0, pot)) + F
    return {"eps_MeV_fm3": eps / p8.hbar_c ** 3, "x_p": xp, "mu_n": mun}


# =============================================================================== (b) bag EOS
def bag_tables(B, kind="beta_massless", model=None, npts=4000):
    """EOS of the W ~ 0 phase. kind: 'snm_massless', 'beta_massless' (brief's eps = B + eps_matter),
    'nc_vector_beta' (one-component negative-control W = 0 phase: massless nucleons + C_v n^2/2)."""
    if kind == "snm_massless":
        mu0 = (6 * D.PI2 * B) ** 0.25
        mus = mu0 * np.concatenate([[1.0], 1 + np.geomspace(1e-9, 30.0, npts)])
        p, n, eps = D.bag_snm_of_mu(mus, B)
        return {"mu": mus, "p": p, "n": n, "eps": eps}
    if kind == "beta_massless":
        mu0 = brentq(lambda mu: D.bag_beta_of_mu(mu, B)["p"], 10.0, 1e5, xtol=1e-12)
        mus = mu0 * np.concatenate([[1.0], 1 + np.geomspace(1e-9, 30.0, npts)])
        rows = [D.bag_beta_of_mu(mu, B) for mu in mus]
        return {k: np.array([r[k] for r in rows]) for k in ("mu", "p", "n", "eps", "x_p")}
    if kind == "nc_vector_beta":
        ns = np.geomspace(1e-3 * D.N0, 1e5 * D.N0, npts)
        rows = [model.beta(n, np.array([0.0])) for n in ns]
        tab = {"n": ns, "eps": np.array([float(r["eps"][0]) for r in rows]), "p": np.array([float(r["p"][0]) for r in rows]),
               "mu": np.array([float(r["mu"][0]) for r in rows]), "x_p": np.array([float(r["x_p"][0]) for r in rows])}
        return tab
    raise ValueError(kind)


def zero_pressure_point(tab):
    p, eps, n, mu = tab["p"], tab["eps"], tab["n"], tab["mu"]
    if abs(p[0]) <= 1e-9 * abs(eps[0]):
        p = p.copy(); p[0] = 0.0
        return {"self_bound": True, "eps_p0_MeV_fm3": mev4_to_fm(eps[0]), "n_p0_fm3": n[0] / D.HC3, "n_p0_over_n0": n[0] / D.N0,
                "E_per_A_p0_MeV": eps[0] / n[0], "mu_p0_MeV": mu[0], "absolutely_stable_vs_930MeV": bool(eps[0] / n[0] < 930.0)}
    if p[0] > 0:
        return {"self_bound": False, "note": "p > 0 at the lowest density of the table"}
    i = int(np.where(p >= 0)[0][0])
    f = (0 - p[i - 1]) / (p[i] - p[i - 1]) if i > 0 else 0.0
    lin = lambda a: float(a[i - 1] + f * (a[i] - a[i - 1])) if i > 0 else float(a[0])
    e0, n0, m0 = lin(eps), lin(n), lin(mu)
    return {"self_bound": True, "eps_p0_MeV_fm3": mev4_to_fm(e0), "n_p0_fm3": n0 / D.HC3, "n_p0_over_n0": n0 / D.N0,
            "E_per_A_p0_MeV": e0 / n0, "mu_p0_MeV": m0, "absolutely_stable_vs_930MeV": bool(e0 / n0 < 930.0)}


def cs2_of(tab, P_values):
    o = np.argsort(tab["p"])
    P, E = tab["p"][o], tab["eps"][o]
    sp = PchipInterpolator(E, P)
    out = []
    for pv in P_values:
        e = float(np.interp(pv, P, E))
        out.append({"P_over_B": None, "eps": mev4_to_fm(e), "cs2": float(sp(e, 1))})
    return out


def stage_bag(p8):
    out = {}
    Bs = {"quartic": D.B_QUARTIC, "MS517": D.EVAC["MS517"], "MS250": D.EVAC["MS250"]}
    for name, B in Bs.items():
        row = {"B_MeV4": B, "B_quarter_MeV": B ** 0.25, "B_MeV_fm3": mev4_to_fm(B), "4B_MeV_fm3": 4 * mev4_to_fm(B),
               "4B_g_cm3": 4 * mev4_to_fm(B) * 1.78266192e12}
        for kind in ("snm_massless", "beta_massless"):
            tab = bag_tables(B, kind)
            zp = zero_pressure_point(tab)
            cs = cs2_of(tab, [B * f for f in (0.01, 1.0, 10.0)])
            for c, f in zip(cs, (0.01, 1.0, 10.0)):
                c["P_over_B"] = f
            row[kind] = {"zero_pressure": zp, "cs2": cs}
        for gname, gom in (("orig_g10.12", D.G_OMEGA_ORIG), ("bridge8_g12.2076", None)):
            m = make_model(gom, name, "nc", p8)
            tab = bag_tables(B, "nc_vector_beta", model=m)
            zp = zero_pressure_point(tab)
            cs = cs2_of(tab, [B * f for f in (0.01, 1.0, 10.0)])
            for c, f in zip(cs, (0.01, 1.0, 10.0)):
                c["P_over_B"] = f
            row[f"nc_vector_beta_{gname}"] = {"zero_pressure": zp, "cs2": cs}
        # Bridge8 W = 0 functional (Stueckelberg on: quartic vector only, conformal) at a few densities
        b8rows = []
        for x in (1, 10, 100, 1000):
            r = b8_W0_branch_beta_full(p8, x * p8.n0_fm3, name)
            b8rows.append({"x": x, **r})
        row["bridge8_W0_functional_beta"] = b8rows
        out[name] = row
        print(f"[{time.time() - T0:7.1f}s] bag EOS {name}: {json.dumps(row['beta_massless']['zero_pressure'], default=float)}", flush=True)
    dump("partial_bag.json", out)
    return out


def b8_W0_branch_beta_full(p8, nf, pot):
    r = b8_W0_branch_beta(p8, nf, pot, True)
    # pressure from HVH: p = n mu_n - eps
    n = nf * p8.hbar_c ** 3
    eps = r["eps_MeV_fm3"] * p8.hbar_c ** 3
    p = n * r["mu_n"] - eps
    B = float(D.U_of_y(0.0, pot))
    return {"eps_MeV_fm3": r["eps_MeV_fm3"], "p_MeV_fm3": p / p8.hbar_c ** 3, "trace_anomaly_eps_minus_3p_minus_4B_over_eps": (eps - 3 * p - 4 * B) / eps}


# =============================================================================== (c) TOV
def hadronic_bridge8(p8):
    import nvg_two_condensate_unified_audit as law2
    import nvg_forward_band_propagation_audit as FB
    xs = np.logspace(math.log10(0.1), math.log10(30.0), int(250 * math.log10(300)) + 1)
    i0 = int(np.argmin(np.abs(xs - 1.0)))
    order = list(range(i0, len(xs))) + list(range(i0 - 1, -1, -1))
    res, g = {}, None
    for i in order:
        if i == i0 - 1:
            g = (res[i0]["W_MeV"], res[i0]["Phi_s_MeV"], res[i0]["A0_MeV"])
        b = law2.solve_beta_point(p8, float(xs[i] * p8.n0_fm3), g)
        g = (b["W_MeV"], b["Phi_s_MeV"], b["A0_MeV"])
        res[i] = b
    rows = [res[i] for i in range(len(xs))]
    tab = {"n_fm3": np.array([r["n_fm3"] for r in rows]), "eps": np.array([r["eps_MeV_fm3"] for r in rows]),
           "P_cons": np.array([r["P_MeV_fm3"] for r in rows]), "mu": np.array([r["mu_n_MeV"] for r in rows]),
           "W_over_W0": np.array([r["W_over_W0"] for r in rows])}
    tab["P_author"] = tab["P_cons"]
    tab["x"] = tab["n_fm3"] / p8.n0_fm3
    eos, info = FB.build_eos(tab, crust="sly", match="eps", pressure="consistent")
    return tab, eos, info


def branch_scan(eos_fn, pcs, jumps=(), max_step=0.05, p_surf=1e-9):
    rows = []
    for pc in pcs:
        try:
            r = D.tov(eos_fn, float(pc), jumps=jumps, p_surf=p_surf, max_step=max_step)
            rows.append((float(pc), r["M"], r["R"], r["eps_c"]))
        except Exception as e:  # noqa: BLE001
            rows.append((float(pc), float("nan"), float("nan"), float("nan")))
    return np.array(rows)


def extrema(rows):
    M = rows[:, 1]
    ok = np.isfinite(M)
    out = []
    for i in range(1, len(M) - 1):
        if ok[i - 1] and ok[i] and ok[i + 1]:
            if M[i] > M[i - 1] and M[i] >= M[i + 1]:
                out.append(("max", i))
            if M[i] < M[i - 1] and M[i] <= M[i + 1]:
                out.append(("min", i))
    return out


def refine_extremum(eos_fn, pc_lo, pc_hi, kind, jumps=(), max_step=0.05, p_surf=1e-9):
    from scipy.optimize import minimize_scalar
    sgn = -1.0 if kind == "max" else 1.0
    f = lambda x: sgn * D.tov(eos_fn, math.exp(x), jumps=jumps, p_surf=p_surf, max_step=max_step)["M"]
    r = minimize_scalar(f, bounds=(math.log(pc_lo), math.log(pc_hi)), method="bounded", options={"xatol": 1e-7})
    t = D.tov(eos_fn, math.exp(r.x), jumps=jumps, p_surf=p_surf, max_step=max_step, record=True)
    return t


def stage_tov(p8, bag):
    import nvg_forward_band_propagation_audit as FB
    out = {}
    tab, eos_h, info = hadronic_bridge8(p8)
    epsH = lambda P: eos_h.eps_dedp(P)[0]
    # V5 reproduce Bridge8 M_max
    pcs = np.geomspace(5.0, 0.97 * eos_h.p_max, 70)
    rowsH = branch_scan(epsH, pcs)
    ex = [e for e in extrema(rowsH) if e[0] == "max"]
    i = ex[0][1]
    tH = refine_extremum(epsH, rowsH[i - 1, 0], rowsH[i + 1, 0], "max")
    out["V5_bridge8_reproduction"] = {"M_max": tH["M"], "R_Mmax": tH["R"], "P_c_Mmax_MeV_fm3": tH["P_c"], "eps_c": tH["eps_c"],
                                      "session_value_M_max": 2.0967079338688355,
                                      "rel_dev": tH["M"] / 2.0967079338688355 - 1,
                                      "pass": bool(abs(tH["M"] / 2.0967079338688355 - 1) < 3e-3),
                                      "crust_match": {k: info[k] for k in ("P_m", "x_m", "eps_jump_rel")}}
    PcH = tH["P_c"]
    muH = CubicSpline(tab["P_cons"][tab["P_cons"] > 0], tab["mu"][tab["P_cons"] > 0])
    out["V5_bridge8_reproduction"]["mu_n_center_Mmax"] = float(muH(PcH))
    dump("partial_tov.json", out)
    # ---- pure bag stars
    pure = {}
    Bs = {"quartic": D.B_QUARTIC, "MS517": D.EVAC["MS517"], "MS250": D.EVAC["MS250"]}
    core_tabs = {}
    for name, B in Bs.items():
        Bf = mev4_to_fm(B)
        variants = {"beta_massless": bag_tables(B, "beta_massless"),
                    "nc_vector_beta_bridge8_g12.2076": bag_tables(B, "nc_vector_beta", model=make_model(None, name, "nc", p8))}
        for vname, tb in variants.items():
            P = tb["p"] / D.HC3
            E = tb["eps"] / D.HC3
            if P[0] > 1e-9 * abs(E[0]) or P[-1] <= 0:  # not self-bound: no pure star with a sharp surface
                pure[f"{name}|{vname}"] = {"self_bound": False}
                continue
            k = int(np.where(P > 0)[0][0])
            e0 = float(E[k - 1] + (0.0 - P[k - 1]) * (E[k] - E[k - 1]) / (P[k] - P[k - 1])) if k > 0 else float(E[0])
            P_ = np.concatenate([[0.0], P[k:]]); E_ = np.concatenate([[e0], E[k:]])
            core_tabs[(name, vname)] = (P, E, tb["mu"], tb["n"] / D.HC3)
            fnE = (lambda Pv, P_=P_, E_=E_: float(np.interp(Pv, P_, E_)))
            scale = 1.0 / math.sqrt(D.K_CONV * Bf)
            pcs = np.geomspace(0.05 * Bf, 200 * Bf, 60)
            rows = branch_scan(fnE, pcs, max_step=scale / 400, p_surf=1e-10 * Bf)
            exm = [e for e in extrema(rows) if e[0] == "max"]
            rec = {"self_bound": True, "M_R_curve": [{"Pc_over_B": r[0] / Bf, "M": r[1], "R_km": r[2]} for r in rows[::3]]}
            if exm:
                j = exm[0][1]
                t = refine_extremum(fnE, rows[j - 1, 0], rows[j + 1, 0], "max", max_step=scale / 400, p_surf=1e-10 * Bf)
                pr = t["profile"]
                Pc, ec = t["P_c"], t["eps_c"]
                w_vals = np.array(pr["P"]) / np.array([fnE(max(x, 0.0)) for x in pr["P"]])
                rec.update({"M_max": t["M"], "R_Mmax_km": t["R"], "Pc_over_B": Pc / Bf, "eps_c_over_B": ec / Bf,
                            "w_center": Pc / ec, "w_min_in_star": float(np.min(w_vals)), "w_max_in_star": float(np.max(w_vals)),
                            "vacuum_fraction_B_over_rho_max": float(Bf / fnE(0.0)),
                            "compactness_2GM_Rc2": 2 * t["M"] * D.M_SUN_KM / t["R"],
                            "min_abs_w_plus_1": float(np.min(np.abs(w_vals + 1)))})
            pure[f"{name}|{vname}"] = rec
            print(f"[{time.time() - T0:7.1f}s] pure bag star {name}|{vname}: M_max {rec.get('M_max')} R {rec.get('R_Mmax_km')}", flush=True)
    out["pure_bag_stars"] = pure
    dump("partial_tov.json", out)
    # ---- hybrid stars: Bridge8 envelope (SLy crust) + W ~ 0 core, Maxwell at equal mu_n and p
    hyb = {}
    PH = tab["P_cons"] / 1.0
    mu_tab_H = tab["mu"]
    for (name, vname), (Pq, Eq, muq, nq) in core_tabs.items():
        B = Bs[name]; Bf = mev4_to_fm(B)
        key = f"{name}|{vname}"
        sel = PH > 0
        mu_t = intersect_p_of_mu(mu_tab_H[sel], PH[sel], muq, Pq)
        if mu_t is None:
            # check whether the bag phase already wins at the lowest hadronic chemical potential
            hyb[key] = {"maxwell": None, "note": "no crossing of p(mu) inside the hadronic table (mu_n up to %.0f MeV)" % mu_tab_H[-1],
                        "bag_p_at_mu_939_MeV_fm3": float(np.interp(939.0, muq, Pq)) if muq[0] < 939.0 else None,
                        "bag_mu_at_p0": float(muq[0])}
            continue
        p_t = float(np.interp(mu_t, mu_tab_H[sel], PH[sel]))
        nH_t = float(np.interp(mu_t, mu_tab_H[sel], tab["n_fm3"][sel]))
        eH_t = epsH(p_t)
        oq = np.argsort(Pq)
        eQ_t = float(np.interp(p_t, Pq[oq], Eq[oq]))
        nQ_t = float(np.interp(mu_t, muq, nq))
        lam = eQ_t / eH_t
        lam_crit = 1.5 + 1.5 * p_t / eH_t
        rec = {"mu_t_MeV": mu_t, "p_t_MeV_fm3": p_t, "n_H_fm3": nH_t, "n_H_over_n0": nH_t / p8.n0_fm3, "n_Q_fm3": nQ_t,
               "eps_H_MeV_fm3": eH_t, "eps_Q_MeV_fm3": eQ_t, "Delta_eps_MeV_fm3": eQ_t - eH_t,
               "seidov_lambda": lam, "seidov_lambda_crit": lam_crit, "seidov_stable_at_onset": bool(lam < lam_crit),
               "p_t_vs_Pc_of_hadronic_Mmax": p_t / PcH, "transition_on_stable_hadronic_branch": bool(p_t < PcH)}
        PqS, EqS = Pq[oq], Eq[oq]
        fn = (lambda Pv, p_t=p_t, PqS=PqS, EqS=EqS: epsH(Pv) if Pv < p_t else float(np.interp(Pv, PqS, EqS)))
        pcs = np.concatenate([np.geomspace(5.0, p_t * (1 - 1e-6), 30), p_t * (1 + np.geomspace(1e-6, 1e-2, 12)),
                              np.geomspace(p_t * 1.02, 300 * Bf, 70)])
        rows = branch_scan(fn, pcs, jumps=(p_t,), max_step=0.02)
        exts = extrema(rows)
        rec["extrema"] = [{"kind": k, "Pc": rows[i, 0], "M": rows[i, 1], "R": rows[i, 2], "core": bool(rows[i, 0] > p_t)} for k, i in exts]
        core_rows = rows[rows[:, 0] > p_t]
        rec["M_at_onset"] = float(rows[rows[:, 0] < p_t][-1, 1]) if np.any(rows[:, 0] < p_t) else None
        # stability along the core branch (rapid conversion): dM/dPc > 0 and Bardeen-Thorne-Meltzer turning-point count
        dM = np.diff(core_rows[:, 1])
        rec["core_branch_dMdPc_positive_fraction"] = float(np.mean(dM > 0)) if dM.size else None
        # Bardeen-Thorne-Meltzer: at each extremum of M(Pc) a counterclockwise turn of the M-R curve (R on x) adds one
        # unstable radial mode, a clockwise turn removes one; a segment is stable iff the running count is 0
        btm, count = [], 0
        for k_, i_ in exts:
            Rm, Mm = rows[i_ - 1: i_ + 2, 2], rows[i_ - 1: i_ + 2, 1]
            cross = (Rm[1] - Rm[0]) * (Mm[2] - Mm[1]) - (Mm[1] - Mm[0]) * (Rm[2] - Rm[1])
            count += 1 if cross > 0 else -1
            btm.append({"kind": k_, "Pc": rows[i_, 0], "M": rows[i_, 1], "R": rows[i_, 2], "turn": "ccw" if cross > 0 else "cw",
                        "unstable_modes_after": count})
        rec["BTM_turning_points"] = btm
        third = [e for e in exts if e[0] == "min" and rows[e[1], 0] > p_t]
        rec["third_family_candidate"] = bool(third)
        if third:
            i_min = third[0][1]
            later_max = [e for e in exts if e[0] == "max" and e[1] > i_min]
            cnt_after_min = [b["unstable_modes_after"] for b in btm if abs(b["Pc"] - rows[i_min, 0]) < 1e-12 * rows[i_min, 0] + 1e-30]
            rec["third_family"] = {"M_min": rows[i_min, 1], "R_at_Mmin": rows[i_min, 2], "Pc_at_Mmin": rows[i_min, 0],
                                   "unstable_modes_after_Mmin": (cnt_after_min[0] if cnt_after_min else None),
                                   "stable_third_family": bool(cnt_after_min and cnt_after_min[0] == 0)}
            if later_max:
                j = later_max[0][1]
                t = refine_extremum(fn, rows[j - 1, 0], rows[j + 1, 0], "max", jumps=(p_t,), max_step=0.02)
                pr = t["profile"]
                Pr = np.array(pr["P"]); rr = np.array(pr["r"]); mr = np.array(pr["m"])
                incore = Pr > p_t
                epsr = np.array([fn(max(x, 1e-12)) for x in Pr])
                rec["third_family"].update({"M_max": t["M"], "R_Mmax_km": t["R"], "Pc_MeV_fm3": t["P_c"],
                                            "r_core_km": float(rr[incore][-1]) if incore.any() else 0.0,
                                            "m_core_Msun": float(mr[incore][-1]) if incore.any() else 0.0,
                                            "w_core_min": float(np.min(Pr[incore] / epsr[incore])) if incore.any() else None,
                                            "w_core_max": float(np.max(Pr[incore] / epsr[incore])) if incore.any() else None})
        rec["M_R_curve"] = [{"Pc": r[0], "M": r[1], "R_km": r[2], "core": bool(r[0] > p_t)} for r in rows[::2]]
        hyb[key] = rec
        print(f"[{time.time() - T0:7.1f}s] hybrid {key}: mu_t {mu_t:.1f} p_t {p_t:.1f} nH/n0 {nH_t / p8.n0_fm3:.2f} lam {lam:.1f} vs {lam_crit:.2f} third {bool(third)}", flush=True)
        out["hybrid_stars"] = hyb
        dump("partial_tov.json", out)
    out["hybrid_stars"] = hyb
    dump("partial_tov.json", out)
    return out


def main(stages):
    p8 = D.bridge8_params()
    res = {}
    if "validation" in stages:
        res["validation"] = stage_validation()
    if "scans" in stages:
        res["scans"] = stage_scans(p8)
    if "transitions" in stages:
        scans = res.get("scans") or json.loads((HERE / "partial_scans.json").read_text())
        res["transitions"] = stage_transitions(p8, scans)
    if "bridge8" in stages:
        res["bridge8"] = stage_bridge8(p8)
    if "bag" in stages:
        res["bag"] = stage_bag(p8)
    if "tov" in stages:
        res["tov"] = stage_tov(p8, res.get("bag"))
    print(f"done in {time.time() - T0:.1f}s", flush=True)


if __name__ == "__main__":
    st = sys.argv[1:] or ["validation", "scans", "transitions", "bridge8", "bag", "tov"]
    main(st)
