"""Own V4 cycle without the author's solver: early part (bounce to frozen phi) is a function of c_r and of the charge of quanta q (a=1 at the bounce);
matching to today is algebra; the late part is a separate integration. Then g of V7, edges, largest box, checks at the proposed point.
Usage: r2_region.py  (needs r1_quanta.json)"""
import json, math, sys
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize
from r1_quanta import Well, kin, HERE
MPL, EV = 2.435e18, 1.563738e38          # GeV; GeV in 1/Mpc
RDE, ODE, ZEQ = (2.25e-12)**4, 0.69, 3413.6
MST = math.sqrt(1e-7) * MPL
G = 106.75
PER = 8 / 7 * (11 / 4)**(4 / 3) * G / 2 * (3.91 / G)**(4 / 3)
AS, NS = 2.1e-9, 0.965


class Model:
    def __init__(s, alpha=1100.0, Ve=0.25, C=None, cde=1.3):
        s.w = Well(alpha, Ve)
        s.C, s.cde = C, cde
        s.spec = None
        s.early = lru_cache(None)(s._early)

    def _early(s, c, q):
        """frozen phi, a^4 rho_r, a^3 rho_m/f_mat, peak rho_r, rho_r+rho_q at equality with phi, N there"""
        V = s.w.V
        def src(H): return c * H**4 / (H**4 + 1e-8) if H > 0 else 0.0
        def f(t, y):
            p, v, H, N, cr, cm = y
            a = math.exp(N)
            r = v * v / 2 + V(p)[0] + (cr + q) / a**4
            j = src(H) * v**4
            return [v, -3 * H * v - V(p)[1] - src(H) * v**3, -0.5 * (v * v + 4 / 3 * (cr + q) / a**4) * (1 - 2 * r), H, j * a**4, j * a**3]
        v0 = math.sqrt(2 * (1 - q - V(s.w.phase)[0]))
        ev = lambda t, y: y[3] - 0.7
        ev.terminal = True
        A = solve_ivp(f, (0, 50), [s.w.phase, v0, 0, 0, 0, 0], method="DOP853", rtol=1e-11, atol=[1e-11] * 4 + [1e-13 * c] * 2, events=ev, max_step=0.05, dense_output=True)
        t = np.linspace(0, A.t[-1], 20001)
        rr = A.sol(t)
        rr = rr[4] * np.exp(-4 * rr[3])
        y = A.y[:, -1]
        def g(N, z):
            p, lv, cr, cm = z
            v, a = math.exp(lv), math.exp(N)
            r = v * v / 2 + V(p)[0] + (cr + q) / a**4
            H = math.sqrt(max(r * (1 - r), 1e-300) / 3)
            j = src(H) * v**3 / H
            return [v / H, -3 - V(p)[1] / v / H - src(H) * v * v / H, j * v * a**4, j * v * a**3]
        e = lambda N, z: 2 * z[1] - math.log(2) - math.log(z[2] + q) + 4 * N
        B = solve_ivp(g, (y[3], 45), [y[0], math.log(y[1]), y[4], y[5]], method="DOP853", rtol=1e-11, atol=[1e-10, 1e-10, 1e-12 * c, 1e-12 * c], events=e, dense_output=True, max_step=0.5)
        N = np.linspace(B.t[0], 8, 8001)
        z = B.sol(N)
        pk = max(rr.max(), (z[2] * np.exp(-4 * N)).max())
        ne = float(B.t_events[0][0])
        ze = B.y_events[0][0]
        return float(B.y[0, -1]), float(B.y[2, -1]), float(B.y[3, -1]), float(pk), float((ze[2] + q) * math.exp(-4 * ne)), ne

    def spectrum(s, k, d):
        """P_chi/hbar long after freeze-out, k/a at the bounce"""
        w = s.wide
        F = lambda p: math.exp(2 * kin(p, d, 2.0)[0])
        ts = w.t[w.t < w.tb]
        x = np.array([k / w.at(t)[3] / (abs(kin(t, d, 2.0)[1]) * w.at(t)[1] + 1e-300) for t in ts])
        i0 = np.where(x < 100)[0][0] - 1
        i1 = np.where(x < 1e-3)[0][0]
        def rhs(t, y):
            _, v, H, a, *_ = w.at(t)
            q = v * kin(t, d, 2.0)[1]
            X, Cc, P = y       # x=sqrt(F) chi
            K = k / a
            return [(2 * (q + H) * X + 2 * K * Cc) / v, (K * (P - X)) / v, (-2 * K * Cc - 2 * (q + H) * P) / v]
        # leading correction of the vacuum for z~1/eta: chi_k ~ (1-i/(k eta)) e^{-ik eta}/z
        at = w.at(ts[i0])
        e = (at[1] * kin(ts[i0], d, 2.0)[1] + at[2]) * at[3] / k
        r = solve_ivp(rhs, (ts[i0], ts[i1]), [1.0 + e * e, -e, 1.0], method="DOP853", rtol=1e-10, atol=1e-13)
        a = w.at(ts[i1])[3]
        return k * k / (4 * math.pi**2) * r.y[0, -1] / a**2 / F(ts[i1])

    def table(s, lo=-28.5, hi=-25.0, n=8):
        """delta(k) for n_s and P*(k)=P_chi/hbar"""
        s.wide = Well(s.w.a, s.w.Ve, arg0=200.0)
        L = np.linspace(lo, hi, n)
        D, P = [], []
        for x in L:
            k = 10.0**x
            tilt = lambda d: 1 + math.log(s.spectrum(k * math.e, d) / s.spectrum(k / math.e, d)) / 2 - NS
            d = brentq(tilt, 0.0, 0.03, xtol=1e-6)
            D.append(d); P.append(math.log(s.spectrum(k, d)))
        s.spec = L, np.array(D), np.array(P)

    def point(s, E, c, full=True):
        hb = (E / MPL)**4
        tot = sum(s.C.values())
        q = hb * tot
        phf, cr, cm, _, reh, nk = s.early(c, float("%.6g" % q))
        pk = s.early(c, 0.0)[3]
        k4 = math.pi**2 * G / 30
        rho0 = RDE / E**4 / ODE
        r0 = (1 - ODE) * rho0 / (2 + ZEQ)
        a0 = ((cr + q) / r0)**0.25
        m0 = r0 * (1 + ZEQ)
        x0 = rho0 / (1 + 2e-3)
        o = {"E": E, "c": c, "T_peak": E * (pk / k4)**0.25, "T_reh": E * (reh / k4)**0.25, "phi_frozen": phf, "N_kin": nk, "charge": cr, "q": q / cr, "N_today": math.log(a0),
             "f_mat": m0 * a0**3 / cm, "h": math.sqrt(x0 / 3) * E**2 / MPL * EV * 2997.92458, "MstHb": MST * math.sqrt(12) * MPL / E**2}
        o["peak"] = o["T_peak"] / (0.2 * MST)
        o["dN"] = {n: hb * v / cr * PER for n, v in s.C.items()}
        o["dNeff"] = sum(o["dN"].values())
        k = 0.05 * a0 / (E**2 / MPL * EV)
        o["k_pivot"] = k
        if s.spec:
            L, D, P = s.spec
            p = hb * math.exp(np.interp(math.log10(k), L, P))
            o["delta"], o["P_chi"] = float(np.interp(math.log10(k), L, D)), p
            o["g0"] = 4 * math.sqrt(AS / p)
            o["g"] = o["g0"] * (1 + o["q"])
        return o


class Fast:
    """The same algebra with ln charge and ln peak as splines in ln c. The charge of radiation does not depend on q (checked in main), so nothing else is needed."""

    def __init__(s, M, lo=3e-11, hi=3e-5, n=33):
        from scipy.interpolate import CubicSpline
        L = np.linspace(math.log(lo), math.log(hi), n)
        e = [M._early(math.exp(x), 0.0) for x in L]
        s.cr, s.pk = CubicSpline(L, [math.log(x[1]) for x in e]), CubicSpline(L, [math.log(x[3]) for x in e])
        s.C, s.spec = M.C, M.spec

    def point(s, E, c):
        hb, x = (E / MPL)**4, math.log(c)
        q, cr = hb * sum(s.C.values()), math.exp(s.cr(x))
        r0 = (1 - ODE) * RDE / E**4 / ODE / (2 + ZEQ)
        k = 0.05 * ((cr + q) / r0)**0.25 / (E**2 / MPL * EV)
        g0 = 4 * math.sqrt(AS / hb / math.exp(np.interp(math.log10(k), s.spec[0], s.spec[2])))
        return {"peak": E * (math.exp(s.pk(x)) / (math.pi**2 * G / 30))**0.25 / (0.2 * MST), "dNeff": PER * q / cr, "g0": g0, "g": g0 * (1 + q / cr)}


def region(M, cap=0.076, gmax=1.0, key="g", verbose=False):
    """edges on solved cycles; largest s with a box [E1,E1 1.5^s]x[c1,c1 3^s]"""
    lf = lambda f, a, b: math.exp(brentq(f, math.log(a), math.log(b), xtol=1e-7))
    cmax = lambda E: lf(lambda x: M.point(E, math.exp(x))["peak"] - 1, 3e-11, 3e-5)
    cmin = lambda E: lf(lambda x: math.log(M.point(E, math.exp(x))["dNeff"] / cap), 3e-11, 3e-5)
    Eg = lambda c: lf(lambda x: math.log(M.point(math.exp(x), c)[key] / gmax), 8e15, 3.5e16)
    # monotone: worst corners are (E2,c1) for quanta, (E2,c2) for the peak, and E1 >= max of Eg over the c side
    tip = lf(lambda x: math.log(cmin(math.exp(x)) / cmax(math.exp(x))), 1.05e16, 3.5e16)
    def gap(s):
        """For the smallest E1 allowed by g, does [cmin(E2), cmax(E2)] hold a ratio 3^s?"""
        E1 = Eg(1e-7)
        for _ in range(4):
            c1 = cmin(E1 * 1.5**s)
            E1 = max(Eg(c1 * 3**(s * x)) for x in (0, 0.33, 0.66, 1))
        c1, c2 = cmin(E1 * 1.5**s), cmax(E1 * 1.5**s)
        return math.log(c2 / c1) - s * math.log(3), E1, c1
    s = brentq(lambda s: gap(s)[0], 0.05, 2.5, xtol=1e-4)
    _, E1, c1 = gap(s)
    r = {"cap": cap, "s": s, "E_b": [E1, E1 * 1.5**s], "c_r": [c1, c1 * 3**s], "tip": [tip, cmax(tip)], "Eg_at_1e-7": Eg(1e-7), "Eg_at_3e-8": Eg(3e-8)}
    E2 = E1 * 1.5
    r["c_ratio_at_E_ratio_1.5"] = cmax(E2) / cmin(E2)
    r["E_ratio_at_c_ratio_3"] = lf(lambda x: math.log(cmax(math.exp(x)) / cmin(math.exp(x)) / 3), 1.05e16, 3.5e16) / E1
    return r


if __name__ == "__main__":
    A = json.load(open(HERE / "r1_quanta.json"))
    C = {"phi": A["phi_pair_180"]["charge"], "chi": A["chi_600"]["charge"], "grav": A["grav_900"]["charge"]}
    M = Model(C=C)
    out = {"charges": C}
    b = M.point(2.2e16, 3e-8)
    print(b, flush=True)
    M.table()
    out["chi_table"] = {"log10_k": M.spec[0].tolist(), "delta": M.spec[1].tolist(), "ln_P_over_hbar": M.spec[2].tolist()}
    print(out["chi_table"], flush=True)
    out["points"] = [M.point(E, c) for E, c in ((2.2e16, 3e-8), (2.2e16, 7.95e-8), (1.6e16, 1e-7), (1.3e16, 1e-7), (1.5e16, 3e-7), (2.5e16, 3e-8), (1.3320595780460338e16, 6.451272799803284e-08), (1.8583595508036276e16, 6.451272799803284e-08), (1.8583595508036276e16, 1.5902201509180152e-07))]
    for p in out["points"]: print({k: (float("%.5g" % v) if isinstance(v, float) else v) for k, v in p.items()}, flush=True)
    F = Fast(M)
    chk = [(E, c, M.point(E, c), F.point(E, c)) for E, c in ((1.45e16, 5.5e-8), (2.08e16, 1.01e-7), (1.9e16, 1.3e-7))]
    out["spline_error"] = max(abs(a[k] / b[k] - 1) for _, _, a, b in chk for k in b)
    print("spline error", out["spline_error"], flush=True)
    out["region"] = {str(c): region(F, c) for c in (0.076, 0.17, 0.3, 0.05343643430174775)}
    out["region_g_without_1+q"] = region(F, 0.076, key="g0")
    for q in (0.9, 1.1):
        F.C = {k: v * q for k, v in C.items()}
        out[f"region_charge_x{q}"] = region(F)
    F.C = C
    for n in ("region", "region_g_without_1+q", "region_charge_x0.9", "region_charge_x1.1"): print(n, json.dumps(out[n]), flush=True)
    (HERE / "r2_region.json").write_text(json.dumps(out, indent=1, default=float))
