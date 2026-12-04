#!/usr/bin/env python3
"""Adversarial recomputation for structural/ (W = 0 metastability audit).

Independent bounce solver: shooting with an analytic linearised start near the
true vacuum (Bessel I1 for O(4), sinh for O(3)), bisection in ln(delta), so
arbitrarily thin walls do not hit double-precision limits.

Parts write refute_partial_<name>.json immediately.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ive

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)


def dump(name, obj):
    (HERE / f"refute_partial_{name}.json").write_text(json.dumps(obj, indent=1, default=float) + "\n")
    log(f"wrote {name}")


W0 = 859.0
LAM = 1.05
G_N = 6.70883e-45
HBARC_M = 197.3269804e-15      # MeV m
HBAR_S = 6.582119569e-22
MSUN_KM = 1.476625038
T_U = 4.35e17 / HBAR_S         # MeV^-1
MRED2 = 1.0 / (8 * math.pi * G_N)
RHO_C = LAM / 4 * W0**4


def ell_nat(rho):
    return math.sqrt(3 * MRED2 / rho)


def scales(rho):
    l = ell_nat(rho)
    lkm = l * HBARC_M / 1e3
    return {"rho_over_rho_c": rho / RHO_C, "ell_km": lkm,
            "M_crit_Hayward_Msun": 3 * math.sqrt(3) / 4 * lkm / MSUN_KM,
            "M_sharp_Msun": 0.5 * lkm / MSUN_KM}


def B_req(rho, pref4=W0**4):
    return math.log(pref4 * 4 * math.pi / 3 * ell_nat(rho)**3 * T_U)


# ------------------------------------------------------------------ bounce solver (independent)
def bounce(u, du, fv, top, tv, d=4, m2_tv=None, rtol=1e-10, n_bisect=120):
    s = 1.0 if tv > top else -1.0
    span = abs(tv - top)
    if m2_tv is None:
        h = 1e-5 * span
        m2_tv = (du(tv + h) - du(tv - h)) / (2 * h)
    m = math.sqrt(m2_tv)
    omega = 2 * math.pi**2 if d == 4 else 4 * math.pi
    thr = 1e-4 * span

    def g_and_dg(z):  # profile of linear growth and derivative, scaled by exp(-z)
        if d == 4:
            return 2 * ive(1, z) / z, 2 * ive(2, z) / z
        # sinh z / z, (z cosh z - sinh z)/z^2  times exp(-z)
        e2 = math.exp(-2 * z)
        sh = 0.5 * (1 - e2)
        ch = 0.5 * (1 + e2)
        return sh / z, (z * ch - sh) / z**2

    def start(lnd):
        dlt = math.exp(lnd)
        if dlt >= thr:
            phi0 = tv - s * dlt
            a0 = du(phi0) / d
            r0 = 1e-6 / m
            return r0, [phi0 + 0.5 * a0 * r0**2, a0 * r0, 0.0, 0.0], phi0
        # find z with dlt * g(z) = thr
        f = lambda z: lnd + math.log(g_and_dg(z)[0]) + z - math.log(thr)
        zs = brentq(f, 1e-8, 5000.0, xtol=1e-13)
        gz, dgz = g_and_dg(zs)
        r0 = zs / m
        phi = tv - s * thr
        dphi = -s * dlt * dgz * math.exp(zs) * m
        # interior: field ~ tv; integrate kinetic and potential approx analytically (small)
        T_in = 0.0
        S_in = omega * r0**d / d * (u(tv) - u(fv))
        return r0, [phi, dphi, T_in, S_in], tv - s * dlt

    def shoot(lnd):
        r0, y0, phi0 = start(lnd)

        def rhs(r, y):
            return [y[1], du(y[0]) - (d - 1) / r * y[1],
                    omega * r**(d - 1) * 0.5 * y[1]**2,
                    omega * r**(d - 1) * (0.5 * y[1]**2 + u(y[0]) - u(fv))]

        def ov(r, y):
            return s * (y[0] - fv)
        ov.terminal, ov.direction = True, -1

        def un(r, y):
            return s * y[1]
        un.terminal, un.direction = True, 1
        sol = solve_ivp(rhs, (r0, r0 + 400.0 / math.sqrt(abs(du(fv + s * 1e-3 * span) / (1e-3 * span)) + 1e-30) + 400 / m),
                        y0, method="DOP853", rtol=rtol, atol=1e-14 * max(1.0, abs(tv)) , events=(ov, un))
        if sol.t_events[0].size:
            return +1, sol.y_events[0][0], sol.t_events[0][0], phi0
        if sol.t_events[1].size:
            return -1, sol.y_events[1][0], sol.t_events[1][0], phi0
        return (+1 if s * (sol.y[0, -1] - fv) < 0 else -1), sol.y[:, -1], sol.t[-1], phi0

    hi = math.log(span * (1 - 1e-6))       # starts near top -> undershoot
    if shoot(hi)[0] != -1:
        return {"ok": False, "reason": "near-top start did not undershoot"}
    lo = math.log(span) - 5.0
    while shoot(lo)[0] != +1:
        hi = lo
        lo -= 5.0
        if lo < -690:
            return {"ok": False, "reason": "no overshoot"}
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        if shoot(mid)[0] == +1:
            lo = mid
        else:
            hi = mid
        if abs(hi - lo) < 1e-13:
            break
    fu = shoot(hi)
    fo = shoot(lo)
    Bu, Bo = 2 * fu[1][2] / d, 2 * fo[1][2] / d
    return {"ok": True, "B_derrick": 0.5 * (Bu + Bo), "B_bracket_rel": abs(Bu - Bo) / abs(Bu),
            "B_direct": 0.5 * (fu[1][3] + fo[1][3]), "phi0": fu[3], "ln_delta": 0.5 * (lo + hi),
            "r_end": [fu[2], fo[2]]}


def first_top(du, lo=1e-6, hi=0.999, n=40000):
    cs = np.linspace(lo, hi, n)
    v = np.array([du(c) for c in cs])
    idx = np.where(np.diff(np.sign(v)) != 0)[0]
    roots = [brentq(du, cs[i], cs[i + 1], xtol=1e-15) for i in idx]
    return roots


# ------------------------------------------------------------------ part 1: xi R W^2
def part_xi():
    W, xi, M, lam, w0 = sp.symbols("W xi M lambda W0", positive=True)
    U = lam / 4 * (W**2 - w0**2)**2
    F = M**2 - xi * W**2            # Jordan coefficient of R/2 (action (F/2)R - (1/2)(dW)^2 - U)
    VE = U / F**2                   # Einstein-frame potential up to M^4 normalisation
    VE2 = sp.simplify(sp.diff(VE, W, 2).subs(W, 0) * M**4)
    # test field in dS with R = 12 H^2, 3 M^2 H^2 = U(0)
    H2 = U.subs(W, 0) / (3 * M**2)
    m2_test = sp.simplify(sp.diff(U, W, 2).subs(W, 0) + 12 * xi * H2)
    xi_crit = sp.solve(sp.Eq(m2_test, 0), xi)
    # observed Planck mass M_P in the W0 vacuum: M^2 = M_P^2 + xi W0^2
    MP = sp.symbols("M_P", positive=True)
    m2_obs = sp.simplify(m2_test.subs(M, sp.sqrt(MP**2 + xi * w0**2)))
    num_xi = MRED2 / W0**2
    H2c = RHO_C / (3 * MRED2)
    ratio_16 = 12 * (1 / 6) * H2c / (LAM * W0**2)
    # Migdal-Shifman + xi = 1/6: Hawking-Moss (test field, fixed dS)
    hm = {}
    for lab, ev in (("matched", LAM * W0**4 / 8), ("SVZ_250", 250.0**4)):
        H2 = ev / (3 * MRED2)
        m2 = 12 * (1 / 6) * H2
        v = lambda w: 0.5 * m2 * w * w + ev * (w / W0)**4 * (4 * math.log(w / W0) - 1)
        dv = lambda w: m2 * w + 16 * ev * w**3 / W0**4 * math.log(w / W0)
        ws = np.exp(np.linspace(math.log(1e-30), math.log(W0), 20000))
        sg = np.sign([dv(w) for w in ws])
        i = np.where(np.diff(sg) != 0)[0][0]
        wt = brentq(dv, ws[i], ws[i + 1], rtol=1e-14)
        BHM = 8 * math.pi**2 * v(wt) / (3 * H2**2)
        hm[lab] = {"W_top_MeV": wt, "B_HM": BHM, "B_req_ln_tU_H": math.log(T_U * math.sqrt(H2)),
                   "B_req_CDL_style": math.log(m2**2 * 4 * math.pi / 3 * ell_nat(ev)**3 * T_U)}
    out = {
        "Einstein_frame_VE''(0)*M^4_symbolic": str(sp.factor(VE2)),
        "test_field_m2(0)": str(m2_test),
        "xi_crit_symbolic": [str(x) for x in xi_crit],
        "m2_with_observed_M_P": str(sp.factor(m2_obs)),
        "xi_crit_numeric": num_xi,
        "xi=1/6_ratio_12xiH2_over_lamW02": ratio_16,
        "shortfall_factor_1/(ratio)": 1 / ratio_16,
        "M_eff^2(W0)/M^2_at_xi_crit": 1 - num_xi * W0**2 / MRED2,
        "MS_xi_1/6_HM": hm,
    }
    dump("xi", out)
    return out


# ------------------------------------------------------------------ part 2: validation + sextic + decic
def part_validate():
    rows = []
    for eps in (0.2, 0.1, 0.05, 0.03):
        u = lambda p, e=eps: 1 / 8 * (p * p - 1)**2 - e / 2 * (p + 1)
        du = lambda p, e=eps: 0.5 * p * (p * p - 1) - e / 2
        fv, top, tv = sorted(np.roots([0.5, 0, -0.5, -eps / 2]).real)
        r = bounce(u, du, fv, top, tv, d=4)
        sig = 2 / 3
        dV = u(fv) - u(tv)
        Bt = 27 * math.pi**2 * sig**4 / (2 * dV**3)
        rows.append({"eps": eps, "B": r["B_derrick"], "B_direct": r["B_direct"], "B_thin": Bt,
                     "ratio": r["B_derrick"] / Bt, "bracket": r["B_bracket_rel"]})
        log(f"thin-wall eps={eps}: B={r['B_derrick']:.5g} thin={Bt:.5g}")
    dump("validate", {"coleman_thin_wall": rows})
    return rows


def sextic_pot(a):
    bb = LAM / 4 - a
    u = lambda c: (c * c - 1)**2 * (a + bb * c * c)
    du = lambda c: 4 * c * (c * c - 1) * (a + bb * c * c) + 2 * bb * c * (c * c - 1)**2
    return u, du


def decic_pot(b):
    g0 = LAM / 4
    u = lambda c: (1 - c * c)**2 * (g0 + b * c * c * (1 - c * c)**2)

    def du(c):
        x = c * c
        G = g0 + b * x * (1 - x)**2
        dG = b * ((1 - x)**2 - 2 * x * (1 - x)) * 2 * c
        return -4 * c * (1 - x) * G + (1 - x)**2 * dG
    return u, du


def part_sextic():
    # symbolic 1/3 condition
    W, w0, A, Bc, lam = sp.symbols("W W0 A B lambda", positive=True)
    U = (W**2 - w0**2)**2 * (A + Bc * W**2)
    Upp0 = sp.expand(sp.diff(U, W, 2).subs(W, 0))
    UppW0 = sp.expand(sp.diff(U, W, 2).subs(W, w0))
    Bsol = sp.solve(sp.Eq(UppW0, 2 * lam * w0**2), Bc)[0]
    Upp0_fixed = sp.factor(Upp0.subs(Bc, Bsol))
    A_crit = sp.solve(sp.Eq(Upp0_fixed, 0), A)[0]
    U0_crit_over_rho = sp.simplify(A_crit * w0**4 / (lam * w0**4 / 4))
    sym = {"U''(0)": str(Upp0), "B_for_mW_fixed": str(Bsol), "U''(0)_mW_fixed": str(Upp0_fixed),
           "A_crit": str(A_crit), "U0_crit_over_rho_c": str(U0_crit_over_rho)}
    log(f"sextic symbolic: {sym}")
    rows = []

    def Bof(a):
        u, du = sextic_pot(a)
        tops = first_top(du)
        r = bounce(u, du, 0.0, tops[0], 1.0, d=4, m2_tv=2 * LAM)
        return r, tops

    for a in (0.085, 0.075, 0.07, 0.0665, 0.065, 0.06, 0.05):
        r, tops = Bof(a)
        rows.append({"a": a, "U0_over_rho_c": 4 * a / LAM, "tops": tops, "B": r.get("B_derrick"),
                     "B_direct": r.get("B_direct"), "bracket": r.get("B_bracket_rel"),
                     "B_req": B_req(a * W0**4), "m0_MeV": math.sqrt(2 * (LAM / 4 - 3 * a)) * W0})
        log(f"sextic a={a}: B={r.get('B_derrick')} req={B_req(a*W0**4):.2f}")
    a_star = brentq(lambda a: Bof(a)[0]["B_derrick"] - B_req(a * W0**4), 0.0600, 0.0700, xtol=1e-7)
    # prefactor sensitivity: m0^4 instead of W0^4, and 1e20 cores
    def req_m0(a):
        m0 = math.sqrt(2 * (LAM / 4 - 3 * a)) * W0
        return B_req(a * W0**4, m0**4)
    a_star_m0 = brentq(lambda a: Bof(a)[0]["B_derrick"] - req_m0(a), 0.0600, 0.0700, xtol=1e-7)
    a_star_pop = brentq(lambda a: Bof(a)[0]["B_derrick"] - B_req(a * W0**4) - math.log(1e20), 0.050, 0.0680, xtol=1e-7)
    res = {"symbolic": sym, "rows": rows}
    for k, a in (("a_star", a_star), ("a_star_prefactor_m0^4", a_star_m0), ("a_star_1e20_cores", a_star_pop)):
        res[k] = {"a": a, "U0_over_rho_c": 4 * a / LAM, "B": Bof(a)[0]["B_derrick"], "scales": scales(a * W0**4)}
    log(f"sextic a*={a_star:.6f} U0/rho_c={4*a_star/LAM:.5f}")
    dump("sextic", res)
    return res


def part_decic():
    """One-parameter term that keeps U(0) = rho_c, W0 and m_W: g = lam/4 + b x^2 (1-x^2)^2 (degree 10)."""
    W, w0, lam, b = sp.symbols("W W0 lambda b", positive=True)
    x = W / w0
    U = w0**4 * (1 - x**2)**2 * (lam / 4 + b * x**2 * (1 - x**2)**2)
    chk = {"U(0)": str(sp.simplify(U.subs(W, 0))), "U(W0)": str(sp.simplify(U.subs(W, w0))),
           "U'(W0)": str(sp.simplify(sp.diff(U, W).subs(W, w0))),
           "U''(W0)": str(sp.simplify(sp.diff(U, W, 2).subs(W, w0))),
           "U''(0)": str(sp.simplify(sp.diff(U, W, 2).subs(W, 0))),
           "U'''(W0)": str(sp.simplify(sp.diff(U, W, 3).subs(W, w0))),
           "U''''(W0)": str(sp.simplify(sp.diff(U, W, 4).subs(W, w0))),
           "U''''(W0)_quartic": str(sp.simplify(sp.diff(lam / 4 * (W**2 - w0**2)**2, W, 4))),
           "bounded_below": "g = lam/4 + b x^2 (1-x^2)^2 >= lam/4 > 0 for b > 0, so U >= 0 everywhere"}
    req = B_req(RHO_C)
    rows = []

    def Bof(bb):
        u, du = decic_pot(bb)
        tops = first_top(du)
        if not tops:
            return None, tops
        r = bounce(u, du, 0.0, tops[0], 1.0, d=4, m2_tv=2 * LAM)
        return r, tops

    for bb in (0.6, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0):
        r, tops = Bof(bb)
        rows.append({"b": bb, "U''(0)/W0^2": 2 * (bb - LAM / 2), "m0_MeV": math.sqrt(2 * (bb - LAM / 2)) * W0,
                     "tops": tops, "B": r.get("B_derrick") if r else None, "B_direct": r.get("B_direct") if r else None,
                     "bracket": r.get("B_bracket_rel") if r else None, "B_req": req})
        log(f"decic b={bb}: B={rows[-1]['B']} tops={tops} req={req:.2f}")
    res = {"symbolic": chk, "rows": rows, "B_req_rho_c": req}
    dump("decic_progress", res)
    Bs = [(rw["b"], rw["B"]) for rw in rows if rw["B"] is not None]
    br = None
    for (b1, B1), (b2, B2) in zip(Bs, Bs[1:]):
        if B1 < req <= B2:
            br = (b1, b2)
            break
    if br:
        b_star = brentq(lambda bb: Bof(bb)[0]["B_derrick"] - req, *br, xtol=1e-6)
        res["b_star"] = {"b": b_star, "B": Bof(b_star)[0]["B_derrick"], "B_req": req,
                         "m0_at_W0eq0_MeV": math.sqrt(2 * (b_star - LAM / 2)) * W0,
                         "U''''(W0)_over_quartic": (6 * LAM + 0) and None,
                         "scales": scales(RHO_C)}
        # with 1e20 cores
        req2 = req + math.log(1e20)
        Bs2 = None
        for (b1, B1), (b2, B2) in zip(Bs, Bs[1:]):
            if B1 < req2 <= B2:
                Bs2 = (b1, b2)
                break
        if Bs2:
            b2s = brentq(lambda bb: Bof(bb)[0]["B_derrick"] - req2, *Bs2, xtol=1e-6)
            res["b_star_1e20_cores"] = {"b": b2s, "B_req": req2}
        log(f"decic b* = {b_star:.5f}")
    dump("decic", res)
    return res


# ------------------------------------------------------------------ part 3: static scalar stress
def part_static():
    r = sp.symbols("r", positive=True)
    f = sp.Function("f")(r)
    Wr = sp.Function("W")(r)
    V = sp.Function("V")
    # mostly-plus: ds^2 = -f dt^2 + dr^2/f + r^2 dOmega^2
    g = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(sp.Symbol("th"))**2)
    ginv = g.inv()
    dW = [0, sp.diff(Wr, r), 0, 0]
    X = sum(ginv[i, i] * dW[i]**2 for i in range(4))
    Tmix = [sp.simplify(ginv[i, i] * dW[i] * dW[i] - (sp.Rational(1, 2) * X + V(Wr))) for i in range(4)]
    rho = -Tmix[0]
    pr = Tmix[1]
    pt = Tmix[2]
    # Hayward: rho = 3 l^2 m... use generic Hayward profile rho(r) = 3 M l^2 / (4 pi (r^3 + 2 M l^2)^2) (G = 1 units)
    Mh, lh = sp.symbols("M l", positive=True)
    rhoH = 3 * Mh * lh**2 * 2 / (8 * sp.pi * (r**3 + 2 * Mh * lh**2)**2) * 1  # m(r) = M r^3/(r^3 + 2 M l^2), rho = m'/(4 pi r^2)
    mfun = Mh * r**3 / (r**3 + 2 * Mh * lh**2)
    rhoH = sp.simplify(sp.diff(mfun, r) / (4 * sp.pi * r**2))
    prH = -rhoH
    ptH = sp.simplify(-rhoH - r / 2 * sp.diff(rhoH, r))
    out = {
        "static_scalar": {"rho+p_r": str(sp.simplify(rho + pr)), "rho+p_t": str(sp.simplify(rho + pt)),
                          "T^t_t-T^theta_theta": str(sp.simplify(Tmix[0] - Tmix[2]))},
        "hayward": {"rho+p_r": str(sp.simplify(rhoH + prH)), "rho+p_t": str(sp.factor(rhoH + ptH)),
                    "rho+p_t_sign_r>0": "positive (product of positive factors)"},
        "verdict": "static W(r): T^t_t = T^theta_theta identically (rho + p_t = 0) and rho + p_r = f W'^2; "
                   "Hayward: T^t_t = T^r_r (rho + p_r = 0) and rho + p_t = -(r/2) rho' > 0. Either identity alone excludes Hayward unless W' = 0, which gives constant rho (pure dS), not Hayward.",
    }
    dump("static", out)
    return out


# ------------------------------------------------------------------ part 4: Frontier 8 O(3)
def part_f8():
    sys.path.insert(0, str(REPO / "verification"))
    import nvg_frontier8_cosmological_gw_comb_muares as f8
    rows = []
    for T in (225.31380638881245, 208.4867951186299):
        own = f8.solve_o3_bounce_action(T)
        V, dV = f8.dilaton_potential_pair(T)
        fv, top, tv = f8.extrema_general(dV)
        span = top - fv

        # replica of F8 _shoot with options
        m2 = abs(2.0 * (V(top + 0.05 * span) - 2.0 * V(top) + V(top - 0.05 * span)) / ((0.05 * span) ** 2)) + 1e-12
        m = math.sqrt(m2)

        def replica(drf, clip):
            dr = drf / m
            n_max = int(6000 * 0.06 / drf) + 10

            def shoot(phi0, collect=False):
                dv0 = dV(phi0)
                r = dr
                phi = phi0 + dv0 * dr * dr / 6
                dphi = dv0 * dr / 3
                S = 0.0
                K = 0.0
                pot = (lambda p: max(0.0, V(p) - V(fv))) if clip else (lambda p: V(p) - V(fv))
                if collect:
                    S += 4 * math.pi / 3 * dr**3 * pot(phi0)
                for _ in range(n_max):
                    acc = lambda p, dp, rr: dV(p) - 2 * dp / rr
                    k1p, k1d = dphi, acc(phi, dphi, r)
                    k2p, k2d = dphi + 0.5 * dr * k1d, acc(phi + 0.5 * dr * k1p, dphi + 0.5 * dr * k1d, r + 0.5 * dr)
                    k3p, k3d = dphi + 0.5 * dr * k2d, acc(phi + 0.5 * dr * k2p, dphi + 0.5 * dr * k2d, r + 0.5 * dr)
                    k4p, k4d = dphi + dr * k3d, acc(phi + dr * k3p, dphi + dr * k3d, r + dr)
                    if collect:
                        S += 4 * math.pi * r * r * (0.5 * dphi**2 + pot(phi)) * dr
                        K += 4 * math.pi * r * r * 0.5 * dphi**2 * dr
                    phi += dr / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
                    dphi += dr / 6 * (k1d + 2 * k2d + 2 * k3d + k4d)
                    r += dr
                    if phi < fv - 0.05 * span:
                        return +1, S, K
                    if dphi > 0 and phi > fv + 0.05 * span:
                        return -1, S, K
                    if abs(phi - fv) < 1e-4 * span and abs(dphi) * r < 1e-4 * span:
                        return 0, S, K
                return 0, S, K
            lo_hi = tv - 1e-9 * (tv - fv)
            if shoot(lo_hi)[0] <= 0:
                lo_hi = tv - 1e-12 * (tv - fv)
            lo, hi = top + 1e-4 * span, lo_hi
            for _ in range(56):
                mid = 0.5 * (lo + hi)
                if shoot(mid)[0] > 0:
                    hi = mid
                else:
                    lo = mid
            wb = 0.5 * (lo + hi)
            _, S, K = shoot(wb, collect=True)
            return {"dr_m": drf, "clip": clip, "phi0": wb, "S3_over_T": S / T, "Derrick_2K/3_over_T": 2 * K / 3 / T}

        reps = [replica(0.06, True), replica(0.06, False), replica(0.02, True), replica(0.02, False),
                replica(0.006, True), replica(0.006, False)]
        mine = bounce(V, dV, fv, top, tv, d=3)
        rows.append({"T_MeV": T, "F8_module_S3_over_T": own["S3_over_T"], "F8_module_phi0": own["W_bounce_center_MeV"],
                     "replicas": reps, "independent_O3": {"S3_over_T_Derrick": mine["B_derrick"] / T,
                                                        "S3_over_T_direct": mine["B_direct"] / T,
                                                        "phi0": mine["phi0"], "bracket": mine["B_bracket_rel"]},
                     "fv_top_tv": [fv, top, tv]})
        log(f"F8 T={T:.2f}: module {own['S3_over_T']:.3f}; replicas "
            + ", ".join(f"{x['dr_m']}/{'c' if x['clip'] else 'u'}={x['S3_over_T']:.3f}" for x in reps)
            + f"; mine {mine['B_derrick']/T:.3f}")
        dump("f8_progress", rows)
    dump("f8", rows)
    return rows


# ------------------------------------------------------------------ part 5: missed options (analytic numbers)
def part_missed():
    gs = 939.0 / W0
    q = 782.6 / W0
    # one-loop CW W^4 ln W terms with counterterms fixing W0 and m_W: delta U''(0) = 2 c W0^2 for c W^4 ln(W/W0)
    c_f = -4 * 2 * gs**4 / (64 * math.pi**2)
    c_A = 3 * 2 * q**4 / (64 * math.pi**2)
    out = {
        "CW_fermion_c": c_f, "CW_vector_c": c_A,
        "delta_U''(0)_over_W0^2_with_W0_mW_fixed": 2 * (c_f + c_A),
        "tree_U''(0)_over_W0^2": -LAM,
        "statement_CW": "W^4 ln W loop terms shift U''(0) only through the counterterms that hold W0 and m_W; the shift is 2c W0^2 = %.4f W0^2 vs -1.05 W0^2: cannot flip the sign" % (2 * (c_f + c_A)),
        "running_lambda": "U''(0) = -mu^2 = -lambda(mu_W0) W0^2 is fixed by the vacuum condition; a running quartic changes only the W^4 (ln) term, which has zero curvature at W = 0; m^2 runs multiplicatively and cannot change sign. A negative lambda at large W would destabilise W0, not stabilise W = 0.",
        "W2_F2_coupling": "kappa W^2 F_mu nu F^mu nu / 4 adds +kappa B^2 (magnetic) or -kappa E^2 to m^2(0); in a field-free de Sitter core F = 0, so it does nothing; with a field it is the gauge route of part b with a new parameter kappa.",
    }
    dump("missed", out)
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["xi", "static", "missed", "validate", "sextic", "decic", "f8"]
    if "xi" in which:
        part_xi()
    if "static" in which:
        part_static()
    if "missed" in which:
        part_missed()
    if "validate" in which:
        part_validate()
    if "sextic" in which:
        part_sextic()
    if "decic" in which:
        part_decic()
    if "f8" in which:
        part_f8()
    log("done")
