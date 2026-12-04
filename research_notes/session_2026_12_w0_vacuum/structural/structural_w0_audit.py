#!/usr/bin/env python3
"""structural/ : can a term already in the NVG family make W = 0 (meta)stable?

Parts (each writes partial_<name>.json as soon as it finishes):
  scales      author scales reproduced (ell, M_crit, M_baby)
  a_potentials  U(0), U'(0), U''(0), U'''(0), U''''(0) for every W-potential form in the repo
  b_gauge     Nielsen-Olesen vortices (BPS validation + beta = 2.53), LLL / H_c2, monopole, bag
  c_cuscuton  sympy re-derivation, linear decoupling of delta W at W = 0, Hubble friction
  d_altsource cuscuton-only energy, F_max = rho_c/4, ell', dense-matter P/eps from Paper-2 JSON
  e_validate  flat O(4) bounce vs Coleman thin wall; O(3) vs Frontier-8; Hawking-Moss/Herranen form
  e_xi        xi R W^2: quartic (exact no-go), Migdal-Shifman + xi (HM / CDL in fixed dS / flat)
  e_mass      MS + any core mass term m: flat bounce B(m), minimal m for metastability
  e_sextic    one-parameter sextic deformations of U_W: bounce B(a), B(b)

Units: hbar = c = 1, MeV. Signature for the scalar sector as in
verification/contracts/source_complete_action.md.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_bvp, solve_ivp
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
T_START = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T_START:8.1f}s] {msg}", flush=True)


def dump(name: str, obj) -> None:
    path = HERE / f"partial_{name}.json"
    path.write_text(json.dumps(obj, indent=1, default=float, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"wrote {path.name}")


# ----------------------------------------------------------------------------- constants
W0 = 859.0
LAM = 1.05
M_OMEGA = 782.6
Q = M_OMEGA / W0
G_OMEGA = 10.12
M_N = 939.0
G_N = 6.70883e-45            # MeV^-2
HBARC = 197.3269804          # MeV fm
HBAR_S = 6.582119569e-22     # MeV s
MSUN_KM = 1.476625038
C_M_S = 299792458.0
T_U_S = 4.35e17
MRED2 = 1.0 / (8.0 * math.pi * G_N)
MRED = math.sqrt(MRED2)
RHO_C = LAM / 4.0 * W0**4
BETA = 2.0 * LAM / Q**2
M_TACH = math.sqrt(LAM) * W0
M_W = math.sqrt(2.0 * LAM) * W0
E_VAC_MATCHED = LAM * W0**4 / 8.0          # Migdal-Shifman matched to U''(W0) = 2 lambda W0^2
E_VAC_SVZ = 250.0**4
HAYWARD_EXT = 3.0 * math.sqrt(3.0) / 4.0     # M~ = GM/(c^2 ell) at Hayward extremality
SHARP_EXT = 0.5                              # r_s = ell (sharp core / BGG gamma -> 0)


def scales(rho: float) -> dict:
    if rho <= 0.0:
        return {"rho_MeV4": rho, "rho_over_rho_c": rho / RHO_C, "de_Sitter": False,
                "note": "non-positive effective density: no de Sitter core, ell -> infinity"}
    H = math.sqrt(rho / (3.0 * MRED2))
    ell_km = HBARC / H * 1.0e-18
    return {
        "rho_MeV4": rho,
        "rho_over_rho_c": rho / RHO_C,
        "H_MeV": H,
        "ell_km": ell_km,
        "ell_over_c_s": ell_km * 1.0e3 / C_M_S,
        "M_crit_Hayward_Msun": HAYWARD_EXT * ell_km / MSUN_KM,
        "M_sharp_core_threshold_Msun": SHARP_EXT * ell_km / MSUN_KM,
    }


def ell_nat(rho: float) -> float:
    """de Sitter radius in MeV^-1."""
    return 1.0 / math.sqrt(rho / (3.0 * MRED2))


# ----------------------------------------------------------------------------- bounce solvers
def bounce_flat(v, dv, phi_fv, phi_top, phi_tv, d=4, mode="log_delta", r_scale=1.0,
                max_iter=200, rtol=1e-11, r_max_factor=4000.0):
    """O(d) bounce by overshoot/undershoot. Field rolls in -v from phi0 (tv side) to phi_fv.

    mode 'log_delta': phi0 = phi_tv - sgn*delta, bisection in ln(delta)   (thin walls)
    mode 'log_phi0' : phi0 = phi_top*exp(s), bisection in s                (fv at 0, thick walls)
    Returns dict with B (Derrick, 2T/d), B_direct, phi0, wall radius.
    """
    sgn = 1.0 if phi_tv > phi_top else -1.0
    omega = {3: 4.0 * math.pi, 4: 2.0 * math.pi**2}[d]
    r_max = r_max_factor * r_scale
    atol_abs = 1e-14 * (abs(phi_tv) if mode == "log_delta" else 100.0 * abs(phi_top))

    def shoot(phi0, want_path=False):
        a0 = dv(phi0) / d
        r0 = 1e-6 * r_scale
        y0 = [phi0 + 0.5 * a0 * r0 * r0, a0 * r0, 0.0, 0.0]

        def rhs(r, y):
            acc = dv(y[0]) - (d - 1) / r * y[1]
            return [y[1], acc, omega * 0.5 * y[1] ** 2 * r ** (d - 1),
                    omega * (0.5 * y[1] ** 2 + v(y[0]) - v(phi_fv)) * r ** (d - 1)]

        def ev_over(r, y):
            return sgn * (y[0] - phi_fv)
        ev_over.terminal = True
        ev_over.direction = -1

        def ev_under(r, y):
            return sgn * y[1]
        ev_under.terminal = True
        ev_under.direction = 1

        sol = solve_ivp(rhs, (r0, r_max), y0, method="DOP853", rtol=rtol, atol=atol_abs,
                        events=(ev_over, ev_under), dense_output=False)
        if sol.t_events[0].size:
            flag = +1
            yend = sol.y_events[0][0]
            rend = sol.t_events[0][0]
        elif sol.t_events[1].size:
            flag = -1
            yend = sol.y_events[1][0]
            rend = sol.t_events[1][0]
        else:
            flag = 0
            yend = sol.y[:, -1]
            rend = sol.t[-1]
        out = {"flag": flag, "T": yend[2], "S": yend[3], "r_end": rend}
        if want_path:
            phi = sol.y[0]
            mid = 0.5 * (phi_top + phi_fv) if False else None
            # wall radius: where phi crosses the midpoint between phi0 and phi_fv
            target = 0.5 * (phi0 + phi_fv)
            idx = np.where(sgn * (phi - target) < 0)[0]
            out["R_wall"] = float(sol.t[idx[0]]) if idx.size else float("nan")
        return out

    if mode == "log_delta":
        span = abs(phi_tv - phi_top)
        hi = math.log(span * (1 - 1e-7))   # -> undershoot
        to_phi = lambda s: phi_tv - sgn * math.exp(s)
        f_hi = shoot(to_phi(hi))["flag"]
        if f_hi != -1:
            raise RuntimeError(f"near-top start did not undershoot (flag {f_hi})")
        dlt = 0.5 * span
        lo = None
        while dlt > 4e-15 * max(1.0, abs(phi_tv)):
            if shoot(to_phi(math.log(dlt)))["flag"] == +1:
                lo = math.log(dlt)
                break
            hi = math.log(dlt)
            dlt *= 0.1
        if lo is None:
            return {"ok": False, "reason": "no overshoot down to delta = 4e-15 |phi_tv| (wall thinner than double precision allows)"}
        over_s, under_s = lo, hi
    else:
        s_max = math.log(abs(phi_tv / phi_top)) - 1e-9
        to_phi = lambda s: phi_top * math.exp(s)
        under_s = 1e-7
        if shoot(to_phi(under_s))["flag"] != -1:
            raise RuntimeError("near-top start did not undershoot")
        over_s = None
        s_try = 0.25
        while s_try < s_max:
            if shoot(to_phi(s_try))["flag"] == +1:
                over_s = s_try
                break
            under_s = s_try
            s_try += 0.25
        if over_s is None:
            return {"ok": False, "reason": "no overshoot found below phi_tv"}
    it = 0
    while it < max_iter and abs(over_s - under_s) > 1e-14 * max(1.0, abs(over_s)):
        mid = 0.5 * (over_s + under_s)
        f = shoot(to_phi(mid))["flag"]
        if f == +1:
            over_s = mid
        else:
            under_s = mid
        it += 1
    r_u = shoot(to_phi(under_s), want_path=True)
    r_o = shoot(to_phi(over_s), want_path=True)
    B_u, B_o = 2.0 * r_u["T"] / d, 2.0 * r_o["T"] / d
    return {
        "ok": True,
        "B": 0.5 * (B_u + B_o),
        "B_bracket_rel": abs(B_u - B_o) / max(abs(B_u), 1e-300),
        "B_direct_undershoot": r_u["S"],
        "B_direct_overshoot": r_o["S"],
        "phi0": to_phi(0.5 * (over_s + under_s)),
        "R_wall": r_u.get("R_wall"),
        "r_end": [r_u["r_end"], r_o["r_end"]],
        "iterations": it,
    }


def bounce_ds(v, dv, phi_fv, phi_top, phi_tv, h, max_iter=200, rtol=1e-11):
    """Coleman-De Luccia bounce of a TEST field on a fixed Euclidean de Sitter S^4 of radius 1/h.

    phi'' + 3 h cot(h t) phi' = v'(phi), regular at t = 0 and t = pi/h.
    B = 2 pi^2 int (sin(h t)/h)^3 [phi'^2/2 + v - v_fv] dt.  Bisection in ln(phi0/phi_top).
    """
    sgn = 1.0 if phi_tv > phi_top else -1.0
    t_end = (math.pi / h) * (1.0 - 1e-6)

    def shoot(phi0):
        a0 = dv(phi0) / 4.0
        t0 = 1e-6 / h
        y0 = [phi0 + 0.5 * a0 * t0 * t0, a0 * t0, 0.0]

        def rhs(t, y):
            st = math.sin(h * t)
            return [y[1], dv(y[0]) - 3.0 * h * math.cos(h * t) / st * y[1],
                    2.0 * math.pi**2 * (st / h) ** 3 * (0.5 * y[1] ** 2 + v(y[0]) - v(phi_fv))]

        def ev_over(t, y):
            return sgn * (y[0] - phi_fv)
        ev_over.terminal = True
        ev_over.direction = -1

        def ev_under(t, y):
            return sgn * y[1]
        ev_under.terminal = True
        ev_under.direction = 1

        sol = solve_ivp(rhs, (t0, t_end), y0, method="DOP853", rtol=rtol, atol=1e-16,
                        events=(ev_over, ev_under))
        if sol.t_events[0].size:
            return +1, sol.y_events[0][0][2], sol.t_events[0][0], sol.y_events[0][0][0]
        if sol.t_events[1].size:
            return -1, sol.y_events[1][0][2], sol.t_events[1][0], sol.y_events[1][0][0]
        # reached the antipode without crossing: still moving toward fv -> overshoot side
        return (+1 if sgn * sol.y[1, -1] < 0 else -1), sol.y[2, -1], sol.t[-1], sol.y[0, -1]

    s_max = math.log(abs(phi_tv / phi_top)) - 1e-9
    under_s = 1e-9
    if shoot(phi_top * math.exp(under_s))[0] != -1:
        return {"ok": False, "reason": "near-top start does not undershoot"}
    over_s = None
    s_try = 0.25
    while s_try < s_max:
        if shoot(phi_top * math.exp(s_try))[0] == +1:
            over_s = s_try
            break
        under_s = s_try
        s_try += 0.25
    if over_s is None:
        return {"ok": False, "reason": "no CDL bracket (Hawking-Moss only)"}
    it = 0
    while it < max_iter and abs(over_s - under_s) > 1e-13:
        mid = 0.5 * (over_s + under_s)
        if shoot(phi_top * math.exp(mid))[0] == +1:
            over_s = mid
        else:
            under_s = mid
        it += 1
    fu = shoot(phi_top * math.exp(under_s))
    fo = shoot(phi_top * math.exp(over_s))
    return {
        "ok": True,
        "B": 0.5 * (fu[1] + fo[1]),
        "B_bracket_rel": abs(fu[1] - fo[1]) / max(abs(fu[1]), 1e-300),
        "phi0_over_top": math.exp(0.5 * (over_s + under_s)),
        "t_end_over_pi_h": [fu[2] * h / math.pi, fo[2] * h / math.pi],
        "phi_end": [fu[3], fo[3]],
        "iterations": it,
    }


# ============================================================================= parts
def part_scales():
    s = scales(RHO_C)
    gamma_unused = None
    out = {
        "rho_c_MeV4": RHO_C,
        "author_check": {"ell_km": s["ell_km"], "author_ell_km": 2.2017,
                         "M_crit_Hayward_Msun": s["M_crit_Hayward_Msun"], "author_M_crit": 1.9369,
                         "M_sharp_core_threshold_Msun": s["M_sharp_core_threshold_Msun"], "author_M_baby": 0.7455},
        "scales_rho_c": s,
        "q_phi": Q, "beta": BETA, "m_tach_MeV": M_TACH, "m_W_MeV": M_W, "m_A_MeV": Q * W0,
        "M_red_MeV": MRED, "M_red_over_W0": MRED / W0, "M_red2_over_W02": MRED2 / W0**2,
    }
    dump("scales", out)
    return out


def part_a():
    W, w0, lam, E, B0, x, D, T, b = sp.symbols("W W0 lambda E_vac B0 x D T b", positive=True)
    forms = {
        "quartic_NVG": lam / 4 * (W**2 - w0**2) ** 2,
        "Migdal_Shifman_Paper2": E * ((W / w0) ** 4 * (4 * sp.log(W / w0) - 1) + 1),
        "trace_anomaly_dilaton_B0": B0 * w0**4 * ((W / w0) ** 4 * (sp.log(W / w0) - sp.Rational(1, 4)) + sp.Rational(1, 4)),
        "CW_Frontier8_T0_no_tilt": lam / 4 * W**4 * (sp.log(W / w0) - sp.Rational(1, 4)),
        "CW_Frontier8_T0_with_tilt_W_gt_0": lam / 4 * W**4 * (sp.log(W / w0) - sp.Rational(1, 4)) - b * W,
        "CW_thermal_branchB_T_gt_0": D * T**2 * W**2 + lam / 4 * W**4 * (sp.log(W / w0) - sp.Rational(1, 4)),
    }
    sym = {}
    for name, U in forms.items():
        row = {}
        for k in range(0, 5):
            dk = sp.diff(U, W, k)
            lim = sp.limit(dk, W, 0, dir="+")
            row[f"U^({k})(0+)"] = str(sp.simplify(lim))
        row["U(W0)"] = str(sp.simplify(U.subs(W, w0)))
        row["U''(W0)"] = str(sp.simplify(sp.diff(U, W, 2).subs(W, w0)))
        sym[name] = row
    equiv = sp.simplify(forms["trace_anomaly_dilaton_B0"].subs(B0, 4 * E / w0**4) - forms["Migdal_Shifman_Paper2"])
    # sign of U_MS(W) - U_MS(0) on (0, W0 e^{1/4})
    diff_ms = sp.simplify(forms["Migdal_Shifman_Paper2"] - E)
    sym["MS_U_minus_U0"] = str(sp.factor(diff_ms))

    # numeric table
    def ms_row(e14):
        ev = e14**4
        return {
            "E_vac_quarter_MeV": e14, "U0_MeV4": ev, "U0_over_rho_c": ev / RHO_C,
            "U''(0)": 0.0, "U'''(0)": 0.0, "U''''(0)": "-infinity (16 E_vac/W0^4 (6 ln x + 11), x -> 0)",
            "U''(W0)_MeV2": 16 * ev / W0**2, "m_W_MeV": 4 * math.sqrt(ev) / W0,
            "classification": "strict degenerate maximum: U - U(0) = E_vac x^4 (4 ln x - 1) < 0 for 0 < x < e^(1/4)",
            "scales": scales(ev),
        }
    d_cw = (9 * (695.3 / W0) ** 2 + 3 * (702.6 / W0) ** 2 + 0.5 * 8 * 1.0) / 24.0
    b_tilt = 2.0 * (1.0 / 3.0) * 272.0**3
    T0_quartic = W0 * math.sqrt(LAM / (2 * d_cw))
    g_star = 47.5
    rho_rad_T0 = math.pi**2 / 30 * g_star * T0_quartic**4
    out = {
        "symbolic": sym,
        "trace_anomaly_form_equals_MS_with_B0_eq_4Evac_over_W0^4": bool(equiv == 0),
        "numeric": {
            "quartic_NVG": {
                "U0_MeV4": RHO_C, "U'(0)": 0.0, "U''(0)_MeV2": -LAM * W0**2, "U'''(0)": 0.0, "U''''(0)": 6 * LAM,
                "tachyonic_mass_MeV": M_TACH, "classification": "non-degenerate maximum (hilltop), |U''(0)| = 4 U(0)/W0^2 exactly",
                "scales": scales(RHO_C),
            },
            "MS_variants": [ms_row(e) for e in (250.0, 300.0, 350.0, 400.0, E_VAC_MATCHED ** 0.25)],
            "MS_matched_Evac_equals_rho_c_over_2": E_VAC_MATCHED / RHO_C,
            "CW_Frontier8": {
                "U0": 0.0, "U(W0)": -LAM * W0**4 / 16, "bag_constant_U0_minus_UW0_MeV4": LAM * W0**4 / 16,
                "bag_over_rho_c": 0.25, "U''(W0)_MeV2": LAM * W0**2, "m_W_MeV": math.sqrt(LAM) * W0,
                "classification_T0_no_tilt": "degenerate maximum (same shape as MS with E_vac = lambda W0^4/16)",
                "chiral_tilt_T0_MeV3": b_tilt,
                "classification_T0_with_tilt": "V uses -b|W|: cusp maximum, U'(0+) = -b = %.4e MeV^3, W = 0 not stationary" % (-b_tilt),
                "thermal_d_cw": d_cw,
                "classification_T_gt_0_tilt_off": "local minimum for every T > 0: U''(0) = 2 d_cw T^2 > 0 (U_CW'' -> 0)",
                "scales_bag": scales(LAM * W0**4 / 16),
            },
            "recondensation_branchA_T0": {
                "U''(0)": "-lambda W0^2 (lambda = 1.02 there; vacuum at W0 by construction)",
                "quartic_thermal_restoration_T0_MeV": T0_quartic,
                "rho_rad_at_T0_over_rho_c": rho_rad_T0 / RHO_C,
                "w_of_hot_core_at_T0": (rho_rad_T0 / 3 - RHO_C) / (rho_rad_T0 + RHO_C),
                "note": "a thermal core hot enough to restore W = 0 in the quartic is radiation dominated (not de Sitter)",
            },
            "medium_terms": {
                "fixed_baryon_density": "U_eff = U + g_omega^2 n_B^2 / (2 q_phi^2 W^2) -> +infinity at W -> 0 (contract no-go): W = 0 needs n_B = 0",
                "fixed_A0_background": "m^2_eff(0) = U''(0) - (q_phi A0)^2 : electric (timelike) vector field destabilises further",
                "magnetic_background": "m^2_eff(0) = U''(0) + q_phi B (lowest Landau level): see part b",
            },
        },
    }
    dump("a_potentials", out)
    return out


def vortex(beta, n, xmax=30.0, x0=1e-4, tol=1e-9):
    def rhs(x, y):
        f, fp, a, ap = y
        fpp = -fp / x + n**2 * (1 - a) ** 2 * f / x**2 + 0.5 * beta * f * (f**2 - 1)
        app = ap / x - f**2 * (1 - a)
        return np.vstack([fp, fpp, ap, app])

    def bc(ya, yb):
        return np.array([ya[1] * x0 - n * ya[0], ya[3] * x0 - 2 * ya[2], yb[0] - 1, yb[2] - 1])

    xs = np.unique(np.concatenate([np.geomspace(x0, 1.0, 300), np.linspace(1.0, xmax, 1500)]))
    sf = 0.8 / math.sqrt(n)
    f0 = np.tanh(sf * xs) ** n
    a0 = np.tanh(0.6 * xs / math.sqrt(n)) ** 2
    y0 = np.vstack([f0, np.gradient(f0, xs), a0, np.gradient(a0, xs)])
    sol = solve_bvp(rhs, bc, xs, y0, tol=tol, max_nodes=400000)
    if not sol.success:
        raise RuntimeError(f"vortex BVP failed beta={beta} n={n}: {sol.message}")
    xf = np.unique(np.concatenate([np.geomspace(x0, 1.0, 4000), np.linspace(1.0, xmax, 40000)]))
    f, fp, a, ap = sol.sol(xf)
    e_grad = 0.5 * fp**2
    e_cov = n**2 * f**2 * (1 - a) ** 2 / (2 * xf**2)
    e_B = n**2 * ap**2 / (2 * xf**2)
    e_U = beta / 8 * (f**2 - 1) ** 2
    I = lambda e: float(np.trapz(e * xf, xf))
    Ig, Ic, IB, IU = I(e_grad), I(e_cov), I(e_B), I(e_U)
    # piece [0, x0]: e_U ~ beta/8, e_B ~ n^2 (2c)^2/2 -> negligible but add
    c2 = a[0] / x0**2
    IU += beta / 8 * x0**2 / 2
    IB += n**2 * (2 * c2) ** 2 / 2 * x0**2 / 2
    eps = 2 * (Ig + Ic + IB + IU)            # T_n / (pi W0^2)
    x_half = float(xf[np.where(f >= 0.5)[0][0]])
    qB0_over_lamW02 = 4 * n * c2 / beta       # q B(0) / (lambda W0^2)
    return {
        "beta": beta, "n": n, "eps_T_over_piW0^2": eps, "eps_per_n": eps / n,
        "virial_E_B_over_E_U": IB / IU, "E_grad": Ig, "E_cov": Ic, "E_B": IB, "E_U": IU,
        "core_radius_f_half_x": x_half, "core_radius_fm": x_half / (Q * W0) * HBARC,
        "a''(0)/2": c2, "qB0_over_lambdaW0^2": qB0_over_lamW02, "bvp_nodes": int(sol.x.size),
        "max_residual": float(np.max(sol.rms_residuals)),
    }


def part_b():
    rows = []
    for beta in (1.0, BETA):
        for n in (1, 2, 3):
            r = vortex(beta, n)
            rows.append(r)
            log(f"vortex beta={beta:.4f} n={n}: eps={r['eps_T_over_piW0^2']:.8f} virial={r['virial_E_B_over_E_U']:.8f}")
    bps = [r for r in rows if r["beta"] == 1.0]
    nvg = [r for r in rows if r["beta"] != 1.0]
    T1 = nvg[0]["eps_T_over_piW0^2"] * math.pi * W0**2      # MeV^2
    T1_MeV_fm = T1 / HBARC
    # LLL / H_c2 / H_c
    B_c2 = LAM * W0**2 / Q
    H_c = math.sqrt(2 * RHO_C)
    # macroscopic tube of radius ell at B = B_c2
    ell_n = ell_nat(RHO_C)
    N_flux = Q * B_c2 * ell_n**2 / 2.0
    # radial (monopole) field: Dirac q g = 2 pi n, B = n/(2 q r^2); W = 0 stable where q B >= lambda W0^2
    n_dirac = 2 * LAM * W0**2 * ell_n**2
    rn_term_over_ds_term = 3 * BETA       # G g^2/(4 pi ell^2) / (ell^2/ell^2) at r = ell (derived analytically)
    # check numerically
    g_m = 2 * math.pi * n_dirac / Q
    rn_num = G_N * g_m**2 / (4 * math.pi * ell_n**2)
    out = {
        "validation_BPS_beta1": [{"n": r["n"], "eps": r["eps_T_over_piW0^2"], "exact": r["n"],
                                  "rel_err": abs(r["eps_T_over_piW0^2"] - r["n"]) / r["n"],
                                  "virial_E_B_over_E_U": r["virial_E_B_over_E_U"]} for r in bps],
        "NVG_beta": BETA,
        "NVG_vortices": nvg,
        "type_II_giant_vortex_unstable": bool(nvg[1]["eps_per_n"] > nvg[0]["eps_per_n"] and nvg[2]["eps_per_n"] > nvg[1]["eps_per_n"]),
        "T1_MeV2": T1, "T1_MeV_per_fm": T1_MeV_fm, "T1_J_per_m": T1_MeV_fm * 1.602176634e-13 / 1e-15,
        "G_mu": G_N * T1, "flux_quantum_2pi_over_q": 2 * math.pi / Q,
        "LLL": {
            "criterion": "delta W around W = 0 in uniform B: omega^2 = k_z^2 + (2l+1) q B + U''(0) -> stable iff q B >= lambda W0^2",
            "B_c2_MeV2": B_c2, "H_c_thermo_MeV2": H_c, "B_c2_over_H_c": B_c2 / H_c, "sqrt_beta": math.sqrt(BETA),
            "validation_textbook_Hc2_over_Hc_eq_sqrt2_kappa": abs(B_c2 / H_c - math.sqrt(BETA)) < 1e-12,
            "magnetic_energy_needed_over_rho_c": (B_c2**2 / 2) / RHO_C,
            "core_stress_uniform_B_c2": {
                "rho_over_rho_c": 1 + BETA, "p_parallel_over_rho_c": -(1 + BETA),
                "p_perp_over_rho_c": BETA - 1, "w_mean": (-(1 + BETA) + 2 * (BETA - 1)) / 3 / (1 + BETA),
            },
            "core_stress_tangled_B_c2": {"rho_over_rho_c": 1 + BETA, "p_over_rho_c": -1 + BETA / 3,
                                         "w": (-1 + BETA / 3) / (1 + BETA)},
        },
        "macroscopic_tube_radius_ell": {"ell_MeV^-1": ell_n, "flux_quanta_needed": N_flux,
                                        "energy_per_length_MeV2": math.pi * ell_n**2 * (1 + BETA) * RHO_C,
                                        "verdict": "type II: eps_n/n grows with n, so a giant W = 0 tube splits into n unit vortices (Abrikosov lattice); W = 0 in bulk only for B >= B_c2 where B^2/2 >= beta rho_c"},
        "monopole": {
            "topology": "vacuum manifold S^1: pi_1 = Z (strings), pi_2 = 0 -> no regular monopole in the U(1) Higgs model",
            "dirac_charge_needed_for_W0_region_radius_ell": n_dirac,
            "RN_charge_term_over_dS_term_at_ell_analytic_3beta": rn_term_over_ds_term,
            "RN_charge_term_numeric": rn_num,
            "stress_radial_B": "eps + P_r = 0 (Hayward-like), eps + P_t = B^2 > 0, but eps = rho_c + B^2/2 with B^2/2 >= beta rho_c and ~ r^-4: magnetic RN-type, not de Sitter",
        },
        "coulomb_phase_bag": {
            "statement": "massless vector inside W = 0: radiation-like (traceless) stress; pressure balance with the W0 exterior gives rho_in = 4 U(0), p_in = 0 (MIT bag)",
            "rho_in_over_rho_c": 4.0, "w_in": 0.0,
        },
    }
    dump("b_gauge", out)
    return out


def part_c():
    q, al, rc, M, P, rho = sp.symbols("q alpha rho_c M P rho", real=True)
    rho_q = rc * sp.cos(q) ** 2
    Vq = -rc * sp.cos(q) ** 4
    Psi_q = (q + sp.sin(2 * q) / 2) / al
    H_q = al * rc * sp.sin(2 * q) / 3
    alpha2 = sp.Rational(3, 4) / (M**2 * rc)
    chk = {}
    chk["H2_minus_rho(1-rho/rho_c)/(3M^2)"] = sp.simplify((H_q**2 - rho_q * (1 - rho_q / rc) / (3 * M**2)).subs(al, sp.sqrt(alpha2)))
    qdot = al * (rho_q + P)
    Psidot = sp.diff(Psi_q, q) * qdot
    chk["Psidot_minus_2x(rho+P)"] = sp.simplify(Psidot - 2 * (rho_q / rc) * (rho_q + P))
    chk["V_Psi_minus_3H"] = sp.simplify(sp.diff(Vq, q) / sp.diff(Psi_q, q) - 3 * H_q)
    chk["Friedmann_3M2H2_minus_(rho+V)"] = sp.simplify((3 * M**2 * H_q**2 - (rho_q + Vq)).subs(al, sp.sqrt(alpha2)))
    chk["V_plus_rho^2/rho_c"] = sp.simplify(Vq + rho_q**2 / rc)
    F = rho - rho**2 / rc
    P_tot = P + (-Psidot - Vq)
    chk["P_tot_minus_((rho+P)F'-F)"] = sp.simplify((P_tot - ((rho + P) * sp.diff(F, rho) - F)).subs(rho, rho_q))
    # stress of the Lagrangian L = -sqrt(2X) - V
    X, Vs = sp.symbols("X V", positive=True)
    L = -sp.sqrt(2 * X) - Vs
    rho_psi = sp.simplify(2 * X * sp.diff(L, X) - L)
    chk["rho_Psi_from_L"] = str(rho_psi)
    chk["P_Psi_from_L"] = str(L)
    chk["L_X+2X L_XX"] = sp.simplify(sp.diff(L, X) + 2 * X * sp.diff(L, X, 2))
    chk = {k: (str(v) if not isinstance(v, str) else v) for k, v in chk.items()}

    # linear decoupling of delta W at W = 0: delta T_mu nu linear in delta W
    eps_, t, xx = sp.symbols("epsilon t x")
    Wb = sp.Function("Wb")(t)
    dW = sp.Function("dW")(t, xx)
    u0, c2, c3, c4 = sp.symbols("u0 c2 c3 c4", real=True)
    Us = lambda w: u0 + c2 * w**2 + c3 * w**3 + c4 * w**4      # any even-or-not potential with U'(0) = 0
    Wfull = Wb + eps_ * dW
    gdiag = [1, -1]                # (t, x) block is enough for the structure
    coords = [t, xx]
    Lag = sp.Rational(1, 2) * sum(gdiag[i] * sp.diff(Wfull, coords[i]) ** 2 for i in range(2)) - Us(Wfull)
    T = [[sp.diff(Wfull, coords[i]) * sp.diff(Wfull, coords[j]) - (gdiag[i] if i == j else 0) * Lag for j in range(2)] for i in range(2)]
    lin = [[sp.expand(sp.diff(T[i][j], eps_).subs(eps_, 0)) for j in range(2)] for i in range(2)]
    # background W = 0 (static)
    lin0 = [[sp.simplify(lin[i][j].subs(Wb, 0).doit()) for j in range(2)] for i in range(2)]
    lin0_str = [[str(e) for e in row] for row in lin0]
    # second order: delta W mass term = U''(0)
    quad_mass = sp.simplify(sp.diff(-Us(Wfull), eps_, 2).subs(eps_, 0).subs(Wb, 0) / dW**2)

    H_max = math.sqrt(RHO_C / 12.0) / MRED
    H_gr = math.sqrt(RHO_C / 3.0) / MRED
    out = {
        "sympy_checks_all_zero": chk,
        "linear_deltaT_at_W0eq0": lin0_str,
        "second_order_potential_coefficient_of_deltaW^2": str(quad_mass),
        "decoupling_statement": "every term of delta T_mu nu linear in delta W carries dWbar/dt or U'(Wbar); both vanish at Wbar = 0, so delta W does not source metric (hence cuscuton) perturbations at linear order and m^2_eff = U''(0) exactly, in any gauge",
        "cuscuton_couples_to_W": False,
        "m2_eff_with_cuscuton_MeV2": -LAM * W0**2,
        "H_max_cuscuton_MeV": H_max, "H_GR_at_rho_c_MeV": H_gr, "H_cuscuton_at_rho_eq_rho_c": 0.0,
        "3H_max_over_m_tach": 3 * H_max / M_TACH, "3H_GR_over_m_tach": 3 * H_gr / M_TACH,
        "roll_time_relative_change_bound": 1.5 * H_max / M_TACH,
        "vacuum_core_cuscuton_degenerate": "rho + P = 0 gives Psidot = 2x(rho+P) = 0, i.e. X = 0 where L = -sqrt(2X) is not differentiable: the completion is at its singular point for a pure vacuum core",
    }
    dump("c_cuscuton", out)
    return out


def part_d():
    # cuscuton-only
    rows = []
    for x in (0.25, 0.5, 0.75, 1.0):
        rho = x * RHO_C
        F = rho * (1 - x)
        rows.append({"x": x, "rho_Psi_over_rho_c": -x * x, "F_over_rho_c": F / RHO_C,
                     "P_Psi_over_rho_c_for_w=1/3": -(1 + 2 / 3) * x * x,
                     "scales_vacuum_core": scales(F)})
    s_max = scales(RHO_C / 4)
    # duration of |w_eff + 1| < 0.1 around x = 1/2 for w = 1/3 and Paper-2 w
    dur = {}
    for w in (1.0 / 3.0, 0.3225, 0.0):
        dt_H = 0.1 / (3 * (1 + w) ** 2)    # in units of 1/H_max
        dur[f"w={w:.4f}"] = {"dt_over_1/H_max": dt_H, "dt_s": dt_H * s_max["ell_over_c_s"]}
    # dense matter P/eps from Paper-2 artefact
    p2 = json.loads((REPO / "verification" / "nvg_unified_trace_anomaly_dilaton_results.json").read_text())
    curve = p2["trace_anomaly_and_conformality"]["winner_conformality_curve"]
    ratios = [c["P_MeV_fm3"] / c["eps_MeV_fm3"] for c in curve if c["eps_MeV_fm3"] > 0]
    th = p2["finite_t_phase_diagram_and_asymmetry"]["thermal_axis_mu0"]["NVG_quartic"]
    th_ratio = [r["P_MeV_fm3"] / r["eps_MeV_fm3"] for r in th if r["eps_MeV_fm3"] > 0]
    out = {
        "cuscuton_alone": {
            "rho_Psi": "V = -rho^2/rho_c <= 0 (negative for every rho > 0)",
            "P_Psi": "-Psidot - V = -(1+2w) rho^2/rho_c for matter P = w rho",
            "w_Psi": "1 + 2w; equals -1 only if matter already has w = -1",
            "table": rows,
        },
        "total_effective": {
            "F": "rho (1 - rho/rho_c)", "F_max_over_rho_c": 0.25, "at": "rho = rho_c/2",
            "P_tot_at_F_max": "-F for every matter EOS (F'(rho_c/2) = 0): instantaneous de Sitter",
            "vacuum_core_rho_v_eq_U0_eq_rho_c": "F = 0, P_tot = 0: flat interior, no de Sitter core",
            "scales_at_F_max": s_max,
            "ell_prime_over_ell": s_max["ell_km"] / scales(RHO_C)["ell_km"],
            "duration_near_F_max": dur,
            "general": "F(rho) <= rho: the cuscuton can only lower the effective core density (ell' >= ell)",
        },
        "dense_matter_trace_anomaly": {
            "Bridge8_winner_P_over_eps_min": min(ratios), "Bridge8_winner_P_over_eps_max": max(ratios),
            "thermal_axis_P_over_eps_min": min(th_ratio), "thermal_axis_P_over_eps_max": max(th_ratio),
            "needed": -1.0,
            "statement": "with W at W0, U(W0) = 0 and there is no bag term; NVG matter has P/eps between the min and max above (all > 0), far from -1",
        },
    }
    dump("d_altsource", out)
    return out


# ----------------------------------------------------------------------------- part e
def part_e_validate():
    out = {}
    # (1) Coleman thin wall: v = (lam/8)(phi^2 - 1)^2 + (eps/2)(phi + 1)... tv at -1 side lower? use standard
    lam_t = 1.0
    rows = []
    for eps in (0.3, 0.2, 0.15, 0.1, 0.08, 0.07):
        v = lambda p, e=eps: lam_t / 8 * (p * p - 1) ** 2 - e / 2 * (p + 1)      # tv near +1 (lower), fv near -1
        dv = lambda p, e=eps: lam_t / 2 * p * (p * p - 1) - e / 2
        rr = np.roots([lam_t / 2, 0, -lam_t / 2, -eps / 2])
        assert np.all(np.abs(rr.imag) < 1e-12), "barrier must exist (eps < 0.385 lambda)"
        fv, top, tv = sorted(rr.real)
        r = bounce_flat(v, dv, fv, top, tv, d=4, mode="log_delta", r_scale=1.0)
        sigma = 2.0 / 3.0 * math.sqrt(lam_t)
        dV = v(fv) - v(tv)
        B_thin = 27 * math.pi**2 * sigma**4 / (2 * dV**3)
        rows.append({"eps": eps, "dV": dV, "B_numeric": r.get("B"), "B_direct": r.get("B_direct_undershoot"),
                     "B_thin_wall": B_thin, "ratio": (r["B"] / B_thin) if r.get("ok") else None,
                     "R_wall": r.get("R_wall"), "R_thin_3sigma_over_dV": 3 * sigma / dV,
                     "bracket_rel": r.get("B_bracket_rel")})
        log(f"thin-wall eps={eps}: B={r.get('B')} thin={B_thin:.4f}")
    out["coleman_thin_wall_O4"] = rows

    # (2) O(3) vs Frontier-8 own potential (its action integrand clips V - V_fv at 0)
    try:
        sys.path.insert(0, str(REPO / "verification"))
        import nvg_frontier8_cosmological_gw_comb_muares as f8
        f8rows = []
        for T, s3T_f8 in ((225.31380638881245, 54.16829935400479), (208.4867951186299, 41.298150006098666)):
            V, dV = f8.dilaton_potential_pair(T)
            fv, top, tv = f8.extrema_general(dV)
            r = bounce_flat(V, dV, fv, top, tv, d=3, mode="log_delta", r_scale=1.0 / T)
            # re-integrate the bounce with Frontier-8's clipped integrand max(0, V - V_fv)
            phi0 = r["phi0"]
            a0 = dV(phi0) / 3
            r0 = 1e-6 / T

            def rhs3(rr, y):
                return [y[1], dV(y[0]) - 2 / rr * y[1],
                        4 * math.pi * rr * rr * (0.5 * y[1] ** 2 + max(0.0, V(y[0]) - V(fv)))]

            def ev3(rr, y):
                return y[1]
            ev3.terminal = True
            ev3.direction = 1

            def ev3b(rr, y):
                return y[0] - fv
            ev3b.terminal = True
            ev3b.direction = -1
            s3c = solve_ivp(rhs3, (r0, 4000 / T), [phi0 + 0.5 * a0 * r0 * r0, a0 * r0, 0.0], method="DOP853",
                            rtol=1e-11, atol=1e-12, events=(ev3, ev3b))
            S3_clipped = s3c.y[2, -1]
            f8rows.append({"T_MeV": T, "S3_over_T_mine_Derrick": r["B"] / T,
                           "S3_over_T_same_bounce_with_F8_clipped_integrand": S3_clipped / T,
                           "S3_over_T_mine_direct": r["B_direct_undershoot"] / T,
                           "S3_over_T_Frontier8": s3T_f8, "W_fv": fv, "W_top": top, "W_tv": tv,
                           "phi0": r["phi0"], "bracket_rel": r["B_bracket_rel"]})
            log(f"F8 O(3) T={T:.2f}: mine {r['B']/T:.3f} vs F8 {s3T_f8:.3f}")
        out["frontier8_O3_crosscheck"] = f8rows
    except Exception as exc:  # pragma: no cover
        out["frontier8_O3_crosscheck"] = {"error": repr(exc)}

    # (3) Hawking-Moss / Herranen-Markkanen-Nurmi-Rajantie form: V = 6 xi H^2 phi^2 + lam phi^4/4, lam < 0
    hm = []
    for lam_h in (-0.01, -0.013, -0.02):
        for N in (60,):
            B_need = 3 * N           # e^{3N} independent Hubble patches must all survive
            xi_min = math.sqrt(B_need * abs(lam_h) / (96 * math.pi**2))
            # numeric HM at xi_min (units H = 1)
            m2 = 12 * xi_min
            vv = lambda p: 0.5 * m2 * p * p + lam_h / 4 * p**4
            ptop = math.sqrt(m2 / abs(lam_h))
            B_num = 8 * math.pi**2 / 3 * vv(ptop)
            hm.append({"lambda": lam_h, "N_efolds": N, "B_required_3N": B_need, "xi_min_HM": xi_min,
                       "B_HM_numeric_at_xi_min": B_num, "CDL_exists(|V''top| > 4H^2)": 24 * xi_min > 4})
    out["herranen_form_validation"] = {
        "rows": hm,
        "literature": "Herranen, Markkanen, Nurmi, Rajantie, PRL 113, 211102 (2014), arXiv:1407.3141: curvature mass from xi R stabilises the SM Higgs during inflation for xi_EW >~ 0.06; earlier tree-level analyses quoted xi >~ 0.1",
        "formula": "m^2 = xi R = 12 xi H^2; barrier phi_b^2 = 12 xi H^2/|lambda|; dV = 36 xi^2 H^4/|lambda|; B_HM = 8 pi^2 dV/(3 H^4) = 96 pi^2 xi^2/|lambda|",
    }
    dump("e_validate", out)
    return out


def ms_mass_potential(e, L):
    """Scaled potential (units of the core mass m): v = chi^2/2 + e chi^4 (4 ln chi - 4L - 1), L = ln(W0/m)."""
    def v(c):
        c = abs(c)
        if c == 0.0:
            return 0.0
        return 0.5 * c * c + e * c**4 * (4 * math.log(c) - 4 * L - 1)

    def dv(c):
        s = 1.0 if c >= 0 else -1.0
        c = abs(c)
        if c == 0.0:
            return 0.0
        return s * (c + 16 * e * c**3 * (math.log(c) - L))
    return v, dv


def ms_extrema(e, L):
    v, dv = ms_mass_potential(e, L)
    # dv > 0 near 0, crosses to < 0 at top, back to > 0 at tv (if any)
    grid = np.exp(np.linspace(-30, L + 3, 20000))
    vals = np.array([dv(c) for c in grid])
    idx = np.where(np.diff(np.sign(vals)) != 0)[0]
    roots = [brentq(dv, grid[i], grid[i + 1], xtol=1e-300, rtol=1e-15) for i in idx]
    if not roots:
        return None
    top = roots[0]
    tv = roots[1] if len(roots) > 1 else None
    return top, tv, v, dv


def part_e_xi(validate_out):
    res = {}
    # ---- quartic: exact statements
    xi_fixed_M = MRED2 / W0**2
    res["quartic"] = {
        "test_field_condition": "12 xi H_core^2 > lambda W0^2 with 3 M^2 H^2 = rho_c = lambda W0^4/4  <=>  xi > M^2/W0^2 (lambda drops out)",
        "xi_needed_if_core_Planck_mass_is_M_P": xi_fixed_M,
        "then_exterior_M_eff^2_over_M_P^2": 1 - xi_fixed_M * W0**2 / MRED2,
        "with_observed_M_P_in_W0_vacuum": "M_core^2 = M_P^2 + xi W0^2 => m^2_E(0) = -lambda W0^2 M_P^2/(M_P^2 + xi W0^2) < 0 for every xi > 0",
        "m2_E_at_xi": [{"xi": xi, "m2_over_lambdaW02": -1 / (1 + xi * W0**2 / MRED2)} for xi in (1 / 6, 1.0, 1e17, 1e36, xi_fixed_M, 1e40)],
        "conformal_xi_1/6_ratio_12xiH2_over_lambdaW02": 2 * (RHO_C / (3 * MRED2)) / (LAM * W0**2),
        "conformal_shortfall_factor": xi_fixed_M * 6,
        "kinetic_mixing_factor_K_at_xi_needed": 1 + 6 * xi_fixed_M**2 * W0**2 / MRED2,
    }
    # nuclear-sector limit on xi: K - 1 = 6 xi^2 W0^2 / M_P^2 < 0.01
    xi_nuc = math.sqrt(0.01 / 6) * MRED / W0
    res["xi_max_nuclear_sector_K-1<0.01"] = xi_nuc
    log(f"quartic xi needed {xi_fixed_M:.4e}; nuclear-sector xi limit {xi_nuc:.3e}")

    # ---- MS + xi in fixed dS
    tU_nat = T_U_S / HBAR_S
    ms_res = {}
    for label, ev in (("MS_matched_517MeV", E_VAC_MATCHED), ("MS_SVZ_250MeV", E_VAC_SVZ)):
        e = ev / W0**4
        H = math.sqrt(ev / (3 * MRED2))
        ell_n = 1.0 / H
        B_req_HM = math.log(T_U_S / (ell_n * HBAR_S))   # ln(t_U H)
        rows = []
        for xi in (1.0 / 6.0, 0.5, 1.0, 3.0, 10.0, 100.0, 1e4, 1e8, 1e12, xi_nuc):
            m = math.sqrt(12 * xi) * H
            L = math.log(W0 / m)
            h = H / m
            ext = ms_extrema(e, L)
            top, tv, v, dv = ext
            v_top = v(top)
            B_HM = 8 * math.pi**2 / 3 * v_top / h**4
            d2top = (dv(top * (1 + 1e-6)) - dv(top * (1 - 1e-6))) / (2e-6 * top)
            cdl_exists = abs(d2top) > 4 * h * h
            row = {"xi": xi, "m_MeV": m, "L=ln(W0/m)": L, "H_over_m": h, "chi_top": top, "W_top_MeV": top * m,
                   "lambda_eff_at_top": 4 * e * (4 * (L - math.log(top)) + 1),
                   "v''(top)/m^2": d2top, "CDL_exists": bool(cdl_exists), "B_HM": B_HM}
            B_list = [B_HM]
            if cdl_exists and xi <= 1e4:
                r = bounce_ds(v, dv, 0.0, top, tv, h)
                row["B_CDL_fixed_dS"] = r.get("B") if r.get("ok") else None
                row["CDL_info"] = r
                if r.get("ok"):
                    B_list.append(r["B"])
            if cdl_exists:
                rf = bounce_flat(v, dv, 0.0, top, tv, d=4, mode="log_phi0", r_scale=1.0)
                row["B_flat"] = rf.get("B") if rf.get("ok") else None
                row["flat_info"] = {k: rf.get(k) for k in ("B_direct_undershoot", "phi0", "R_wall", "B_bracket_rel")}
                if rf.get("ok") and xi > 1e4:
                    B_list.append(rf["B"])
            row["B_min"] = min(B_list)
            row["B_req_HM_ln(tU H)"] = B_req_HM
            row["B_req_CDL"] = math.log(m**4 * (4 * math.pi / 3) * ell_n**3 * tU_nat)
            row["lifetime_s_estimate"] = (ell_n * HBAR_S) * math.exp(min(row["B_min"], 700))
            rows.append(row)
            log(f"{label} xi={xi:.3g}: B_HM={B_HM:.4g} B_dS={row.get('B_CDL_fixed_dS')} B_flat={row.get('B_flat')}")
        ms_res[label] = {"E_vac_MeV4": ev, "H_MeV": H, "ell_km": scales(ev)["ell_km"], "rows": rows,
                         "m_max_xi_to_infinity_MeV": 2 * math.sqrt(ev) / W0}
        dump("e_xi_progress", {"quartic": res["quartic"], "ms": ms_res})
    res["MS_plus_xi"] = ms_res
    dump("e_xi", res)
    return res


def part_e_mass():
    """MS + any core mass term m (mechanism independent): B_flat(m) and the m needed."""
    out = {}
    tU_nat = T_U_S / HBAR_S
    for label, ev in (("MS_matched_517MeV", E_VAC_MATCHED), ("MS_SVZ_250MeV", E_VAC_SVZ)):
        e = ev / W0**4
        ell_n = ell_nat(ev)
        rows = []
        for L in (44.0, 35.0, 25.0, 15.0, 10.0, 7.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.6, 1.3, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0, -0.2, -0.4):
            m = W0 * math.exp(-L)
            ext = ms_extrema(e, L)
            if ext is None:
                rows.append({"L": L, "m_MeV": m, "note": "no barrier: W = 0 is the only minimum"})
                continue
            top, tv, v, dv = ext
            if tv is None:
                rows.append({"L": L, "m_MeV": m, "note": "no true vacuum found"})
                continue
            if v(tv) >= 0:
                rows.append({"L": L, "m_MeV": m, "v_tv": v(tv), "note": "W = 0 is the global minimum (absolutely stable)", "B": float("inf")})
                continue
            mode = "log_phi0" if L > 3 else "log_delta"
            try:
                r = bounce_flat(v, dv, 0.0, top, tv, d=4, mode=mode, r_scale=1.0)
            except RuntimeError as exc:
                r = {"ok": False, "reason": repr(exc)}
            B = r.get("B") if r.get("ok") else None
            Breq = math.log(m**4 * (4 * math.pi / 3) * ell_n**3 * tU_nat)
            rows.append({"L": L, "m_MeV": m, "chi_top": top, "chi_tv": tv, "v_tv_over_m4": v(tv),
                         "lambda_eff_top": 4 * e * (4 * (L - math.log(top)) + 1),
                         "B_flat": B, "B_bracket_rel": r.get("B_bracket_rel"), "B_direct": r.get("B_direct_undershoot"),
                         "B_req": Breq, "metastable_for_t_U": (B is not None and B > Breq), "info": r if not r.get("ok") else None})
            log(f"{label} L={L}: m={m:.4g} MeV B={B} req={Breq:.1f}")
        # absolute-stability threshold: min over W of (1/2) m^2 W^2 + U_MS(W) - E_vac = 0
        def g(m):
            f = lambda x: 0.5 * m * m * (x * W0) ** 2 + ev * x**4 * (4 * math.log(x) - 1)
            xs = np.linspace(0.05, 2.0, 4000)
            return min(f(xx) for xx in xs)
        m_abs = brentq(g, 1.0, 5000.0)
        out[label] = {"rows": rows, "m_abs_stable_MeV": m_abs, "m2_needed_for_local_min": 0.0,
                      "m_max_from_xi_R_any_xi_MeV": 2 * math.sqrt(ev) / W0}
        dump("e_mass_progress", out)
    dump("e_mass", out)
    return out


def part_e_sextic():
    out = {}
    tU_nat = T_U_S / HBAR_S
    # (i) fixed m_W: u = (c^2-1)^2 (a + (lam/4 - a) c^2), W0 scaled out
    rows = []
    for a in (0.0870, 0.085, 0.080, 0.075, 0.070, 0.065, 0.060, 0.055, 0.050, 0.045, 0.040, 0.035, 0.030, 0.025):
        bb = LAM / 4 - a
        u = lambda c, a=a, bb=bb: (c * c - 1) ** 2 * (a + bb * c * c)
        du = lambda c, a=a, bb=bb: 4 * c * (c * c - 1) * (a + bb * c * c) + 2 * bb * c * (c * c - 1) ** 2
        # top in (0,1)
        cs = np.linspace(1e-6, 0.999, 20000)
        vals = du(cs)
        idx = np.where(np.diff(np.sign(vals)) != 0)[0]
        if not idx.size:
            rows.append({"a": a, "note": "no barrier"})
            continue
        top = brentq(du, cs[idx[0]], cs[idx[0] + 1], xtol=1e-15)
        try:
            r = bounce_flat(u, du, 0.0, top, 1.0, d=4, mode="log_delta", r_scale=1.0)
        except RuntimeError as exc:
            r = {"ok": False, "reason": repr(exc)}
        rho = a * W0**4
        ell_n = ell_nat(rho)
        Breq = math.log(W0**4 * (4 * math.pi / 3) * ell_n**3 * tU_nat)
        sigma = math.sqrt(LAM / 2) / 4.0
        rows.append({"a": a, "U0_over_rho_c": rho / RHO_C, "U''(0)_over_W0^2": 2 * (LAM / 4 - 3 * a),
                     "chi_top": top, "B": r.get("B"), "B_direct": r.get("B_direct_undershoot"),
                     "B_bracket_rel": r.get("B_bracket_rel"), "R_wall_W0^-1": r.get("R_wall"),
                     "B_thin_wall_a->0": 27 * math.pi**2 * sigma**4 / (2 * a**3), "B_req": Breq,
                     "metastable": (r.get("B") or 0) > Breq, "scales": scales(rho), "fail": None if r.get("ok") else r})
        log(f"sextic a={a}: B={r.get('B')} req={Breq:.1f}")
    out["fixed_mW"] = {"family": "U = (W^2 - W0^2)^2 (A + B W^2), A + B W0^2 = lambda/4 (m_W fixed); local min at 0 iff A < lambda/12, i.e. U(0) < rho_c/3",
                       "rows": rows}
    dump("e_sextic_progress", out)
    # (ii) fixed U(0) = rho_c: u = (c^2-1)^2 (lam/4 + b c^2), b > lam/2
    rows2 = []
    for bb in (0.53, 0.55, 0.6, 0.7, 0.85, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0):
        aa = LAM / 4
        u = lambda c, aa=aa, bb=bb: (c * c - 1) ** 2 * (aa + bb * c * c)
        du = lambda c, aa=aa, bb=bb: 4 * c * (c * c - 1) * (aa + bb * c * c) + 2 * bb * c * (c * c - 1) ** 2
        cs = np.linspace(1e-6, 0.999, 20000)
        vals = du(cs)
        idx = np.where(np.diff(np.sign(vals)) != 0)[0]
        if not idx.size:
            rows2.append({"b": bb, "note": "no barrier"})
            continue
        top = brentq(du, cs[idx[0]], cs[idx[0] + 1], xtol=1e-15)
        try:
            r = bounce_flat(u, du, 0.0, top, 1.0, d=4, mode="log_delta", r_scale=1.0)
        except RuntimeError as exc:
            r = {"ok": False, "reason": repr(exc)}
        ell_n = ell_nat(RHO_C)
        Breq = math.log(W0**4 * (4 * math.pi / 3) * ell_n**3 * tU_nat)
        rows2.append({"b": bb, "m_W_MeV": math.sqrt(8 * (aa + bb)) * W0, "m_W_over_NVG": math.sqrt(8 * (aa + bb)) / math.sqrt(2 * LAM),
                      "U''(0)_over_W0^2": 2 * (bb - LAM / 2), "chi_top": top, "B": r.get("B"),
                      "B_bracket_rel": r.get("B_bracket_rel"), "B_req": Breq, "metastable": (r.get("B") or 0) > Breq,
                      "fail": None if r.get("ok") else r})
        log(f"sextic fixed U0 b={bb}: B={r.get('B')} req={Breq:.1f}")
    out["fixed_U0"] = {"family": "U = (W^2 - W0^2)^2 (lambda/4 + b W^2/W0^2): U(0) = rho_c kept, m_W = sqrt(8(lambda/4 + b)) W0 rises",
                       "rows": rows2}
    out["pure_W6_addon"] = "U_quartic + c W^6 leaves U''(0) = -lambda W0^2: cannot make W = 0 a minimum for any c"
    out["octic_note"] = "keeping U(0) = rho_c, U(W0) = U'(W0) = 0, U''(W0) = 2 lambda W0^2 and U''(0) > 0 forces the W^8 coefficient negative (unbounded below)"
    dump("e_sextic", out)
    return out


def part_refine():
    """Root-find the thresholds: m* (MS + core mass), a* and b* (sextic families)."""
    tU_nat = T_U_S / HBAR_S
    out = {}
    pop = math.log(1e20)   # optional: ~1e20 black holes in the observable Universe

    def B_ms(L, ev):
        e = ev / W0**4
        top, tv, v, dv = ms_extrema(e, L)
        mode = "log_phi0" if L > 3 else "log_delta"
        return bounce_flat(v, dv, 0.0, top, tv, d=4, mode=mode, r_scale=1.0)["B"]

    for label, ev, bracket in (("MS_matched_517MeV", E_VAC_MATCHED, (0.8, 1.0)), ("MS_SVZ_250MeV", E_VAC_SVZ, (3.0, 4.0))):
        ell_n = ell_nat(ev)
        req = lambda L, extra=0.0: math.log((W0 * math.exp(-L)) ** 4 * (4 * math.pi / 3) * ell_n**3 * tU_nat) + extra
        Ls = brentq(lambda L: B_ms(L, ev) - req(L), *bracket, xtol=1e-6)
        m_star = W0 * math.exp(-Ls)
        # xi needed in the test-field formula with observed M_P in the W0 vacuum
        m_max2 = 4 * ev / W0**2
        xi_star = m_star**2 * MRED2 / (4 * ev - m_star**2 * W0**2) if m_star**2 < m_max2 else float("inf")
        out[label] = {"L_star": Ls, "m_star_MeV": m_star, "B_at_m_star": B_ms(Ls, ev), "B_req": req(Ls),
                      "m_max_any_xi_MeV": math.sqrt(m_max2),
                      "xi_star_test_field": xi_star, "xi_star_W0^2_over_M_P^2": xi_star * W0**2 / MRED2,
                      "K_minus_1_at_xi_star": 6 * xi_star**2 * W0**2 / MRED2,
                      "physical_m_W_at_xi_star_MeV": M_W / math.sqrt(1 + 6 * xi_star**2 * W0**2 / MRED2) if math.isfinite(xi_star) else 0.0}
        log(f"refine {label}: m* = {m_star:.2f} MeV, xi* = {xi_star:.3e}")

    def sextic_B(a=None, b=None):
        if a is not None:
            bb = LAM / 4 - a
            aa = a
        else:
            aa, bb = LAM / 4, b
        u = lambda c: (c * c - 1) ** 2 * (aa + bb * c * c)
        du = lambda c: 4 * c * (c * c - 1) * (aa + bb * c * c) + 2 * bb * c * (c * c - 1) ** 2
        cs = np.linspace(1e-6, 0.999, 20000)
        idx = np.where(np.diff(np.sign(du(cs))) != 0)[0]
        top = brentq(du, cs[idx[0]], cs[idx[0] + 1], xtol=1e-15)
        return bounce_flat(u, du, 0.0, top, 1.0, d=4, mode="log_delta", r_scale=1.0)["B"]

    def req_a(a, extra=0.0):
        return math.log(W0**4 * (4 * math.pi / 3) * ell_nat(a * W0**4) ** 3 * tU_nat) + extra

    a_star = brentq(lambda a: sextic_B(a=a) - req_a(a), 0.060, 0.070, xtol=1e-7)
    a_star_pop = brentq(lambda a: sextic_B(a=a) - req_a(a, pop), 0.050, 0.065, xtol=1e-7)
    req_b = math.log(W0**4 * (4 * math.pi / 3) * ell_nat(RHO_C) ** 3 * tU_nat)
    b_star = brentq(lambda b: sextic_B(b=b) - req_b, 1.0, 1.5, xtol=1e-7)
    b_star_pop = brentq(lambda b: sextic_B(b=b) - req_b - pop, 1.0, 2.0, xtol=1e-7)
    for key, a in (("a_star", a_star), ("a_star_with_1e20_cores", a_star_pop)):
        rho = a * W0**4
        out[key] = {"a": a, "U0_over_rho_c": rho / RHO_C, "B": sextic_B(a=a), "B_req": req_a(a, pop if "1e20" in key else 0.0),
                    "m0_at_W0eq0_MeV": math.sqrt(2 * (LAM / 4 - 3 * a)) * W0, "scales": scales(rho)}
    for key, b in (("b_star", b_star), ("b_star_with_1e20_cores", b_star_pop)):
        out[key] = {"b": b, "m_W_MeV": math.sqrt(8 * (LAM / 4 + b)) * W0,
                    "m_W_over_NVG": math.sqrt(8 * (LAM / 4 + b)) / math.sqrt(2 * LAM),
                    "m0_at_W0eq0_MeV": math.sqrt(2 * (b - LAM / 2)) * W0, "B": sextic_B(b=b),
                    "B_req": req_b + (pop if "1e20" in key else 0.0), "scales": scales(RHO_C)}
    log(f"refine sextic: a* = {a_star:.6f} (U0/rho_c = {4*a_star/LAM:.4f}), b* = {b_star:.5f}")
    dump("e_refine", out)
    return out


def part_static():
    """Static spherically symmetric sources: which can give the Hayward stress structure?"""
    r = sp.symbols("r", positive=True)
    f = sp.Function("f")(r)
    Wr = sp.Function("W")(r)
    Vf = sp.Function("V")
    # metric ds^2 = f dt^2 - dr^2/f - r^2 dOmega^2 (+---), L = (1/2) g^{mn} dW dW - V
    X = sp.Rational(1, 2) * (-f) * sp.diff(Wr, r) ** 2
    L = X - Vf(Wr)
    eps = -L                                  # T_tt^ (orthonormal) = -eta_tt L, no time derivative
    P_r = f * sp.diff(Wr, r) ** 2 + L         # T_rr^ = (e_r^r)^2 W'^2 - eta_rr L
    P_t = L                                   # T_thth^ = -eta_thth L
    chk = {"eps_plus_P_t": str(sp.simplify(eps + P_t)), "eps_plus_P_r": str(sp.simplify(eps + P_r))}
    # radial magnetic field B(r): eps = B^2/2, P_r = -B^2/2, P_t = +B^2/2 (Maxwell)
    Bm = sp.symbols("B", positive=True)
    mag = {"eps_plus_P_r": 0, "eps_plus_P_t": str(Bm**2)}
    # Hayward source (causal/result.json): eps + P_r = 0, eps + P_t = 3 q eps/(1+q)
    out = {
        "static_scalar_sympy": chk,
        "statement_scalar": "static W(r): eps + P_t = 0 and eps + P_r = f W'^2; Hayward needs eps + P_r = 0 and eps + P_t > 0, so a static scalar profile cannot source Hayward except W = const (pure de Sitter or pure vacuum)",
        "radial_magnetic_field": mag,
        "statement_magnetic": "a radial (monopole-like) field has exactly the Hayward sign structure (this is why nonlinear-electrodynamics monopoles source Hayward-type metrics), but in linear Maxwell eps ~ r^-4, not a de Sitter plateau",
        "thin_wall_core": "W = 0 interior + wall of thickness ~1/m (fm) + Schwarzschild exterior = the sharp-core / BGG profile; static only at M~ = 1/2 and there at a maximum of the BGG potential (causal/result.json derivation 2-3): unstable",
    }
    dump("static", out)
    return out


def main():
    which = sys.argv[1:] or ["scales", "a", "b", "c", "d", "static", "ev", "exi", "emass", "esextic", "refine"]
    res = {}
    if "scales" in which:
        res["scales"] = part_scales()
    if "a" in which:
        res["a"] = part_a()
    if "b" in which:
        res["b"] = part_b()
    if "c" in which:
        res["c"] = part_c()
    if "d" in which:
        res["d"] = part_d()
    if "static" in which:
        res["static"] = part_static()
    if "ev" in which:
        res["ev"] = part_e_validate()
    if "exi" in which:
        res["exi"] = part_e_xi(res.get("ev"))
    if "emass" in which:
        res["emass"] = part_e_mass()
    if "esextic" in which:
        res["esextic"] = part_e_sextic()
    if "refine" in which:
        res["refine"] = part_refine()
    log("done")


if __name__ == "__main__":
    main()
