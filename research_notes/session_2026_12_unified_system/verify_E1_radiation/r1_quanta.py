"""Charges a^4 rho/hbar (a=1 at the bounce) of quanta of phi, chi, gravitons from the first contraction, well and bounce. Own code.
Units rho_c=1, M_Pl=1. Pure phi: 3H^2=rho(1-rho), Hdot=-(v^2/2)(1-2rho), v'=-3Hv-V'.

Pair phi-cuscuton, slices of constant cuscuton (its flux vanishes, delta theta=0). With h_ij=a^2 exp(2 zeta), K=k^2/a^2, u=delta phi:
 Hamiltonian:   v(du - v al) + V'u = 2 K zeta
 momentum:      dzeta = H al - v u/2
 Raychaudhuri:  (K + 3v^2/2) al = V'u - 2v(du - v al)      (delta p of the cuscuton is -(rho+p) al; Hdot cancels)
 so al=(3V'u-4K zeta)/S, S=K+3v^2/2; du = v al+(2K zeta-V'u)/v.  Canonical momentum of u is proportional to a^3 S zeta/v (trace of the system).
Vacuum: the covariance matrix of a canonical pair (x,p) with frequency w is diag(1/w, w)(1/2) and follows it adiabatically; |beta|^2=(tr-2)/4."""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
HERE = Path(__file__).resolve().parent
W0 = math.pi / 40


class Well:
    def __init__(s, alpha=1100.0, Ve=0.25, arg0=60.0, N_after=9.0):
        s.a, s.Ve = alpha, Ve
        p0 = -math.asin(math.sqrt(arg0 / alpha)) / W0
        V, V1, _ = s.V(p0)
        eps = (V1 / V)**2 / 2
        rho = -V * 3 / eps      # scaling solution: K/rho = eps/3 at large eps, K+V=rho
        v = math.sqrt(2 * (rho - V))
        # contraction: H from the constraint; phi is the clock (cosmic time loses all digits far up the slope)
        def alg(sg): return lambda p, y: s.f(p, y, sg * math.sqrt(max(s.rho(p, y) * (1 - s.rho(p, y)), 0) / 3))
        ev = lambda p, y: s.rho(p, y) - 0.7
        ev.terminal = True
        opt = dict(method="DOP853", rtol=1e-12, atol=1e-13, dense_output=True, max_step=0.05)
        A = solve_ivp(alg(-1), (p0, p0 + 40), [math.log(v), 0.0], events=ev, **opt)
        y, P = A.y[:, -1], A.t[-1]
        r = s.rho(P, y)
        f2 = lambda p, y: [*s.f(p, y, y[2]), -math.exp(y[0]) / 2 * (1 - 2 * s.rho(p, y))]
        B = solve_ivp(f2, (P, P + 8), [*y, -math.sqrt(r * (1 - r) / 3)], events=lambda p, y: y[2], **opt)
        s.phase, s.Nb = float(B.t_events[0][0]), float(B.y_events[0][0][1])
        s.tb = s.phase
        i = np.argmax((B.t > s.tb) & (np.array([s.rho(p, q) for p, q in zip(B.t, B.y.T)]) < 0.7))
        y = B.y[:, i]
        r = s.rho(B.t[i], y)
        s.constraint = abs(y[2] / math.sqrt(r * (1 - r) / 3) - 1)
        e3 = lambda p, y: y[1] - s.Nb - N_after
        e3.terminal = True
        C = solve_ivp(alg(1), (B.t[i], B.t[i] + 200), y[:2], events=e3, **opt)
        s.parts = [(A.t[-1], A.sol, -1), (B.t[i], B.sol, 0), (C.t[-1], C.sol, 1)]
        s.t = np.concatenate([A.t, B.t[1:i + 1], C.t[1:]])

    def V(s, p):
        q = s.a * math.sin(W0 * p)**2
        if q > 600: return 0.0, 0.0, 0.0
        e = -s.Ve * math.exp(-q)
        a1, a2 = s.a * W0 * math.sin(2 * W0 * p), 2 * s.a * W0**2 * math.cos(2 * W0 * p)
        return e, -a1 * e, (a1 * a1 - a2) * e

    def rho(s, p, y):
        return math.exp(2 * y[0]) / 2 + s.V(p)[0]

    def f(s, p, y, H):
        v = math.exp(y[0])
        return [-3 * H / v - s.V(p)[1] / v**2, H / v]

    def at(s, p):
        """phi, v, H, a, V', V''; a=1 at the bounce."""
        for te, sol, sg in s.parts:
            if p <= te or sg == 1:
                y = sol(p)
                H = y[2] if sg == 0 else sg * math.sqrt(max(s.rho(p, y) * (1 - s.rho(p, y)), 0) / 3)
                V = s.V(p)
                return p, math.exp(y[0]), H, math.exp(y[1] - s.Nb), V[1], V[2]

    def number(s, k, mode, depth=60.0, delta=0.0106, width=2.0, info=False):
        import warnings
        rate = []
        for t in s.t:
            p, v, H, a, V1, V2 = s.at(t)
            r = max(abs(H), math.sqrt(abs(V2)) if mode in ("pair", "test") else 0, v * abs(kin(p, delta, width)[1]) if mode == "chi" and t < s.tb else 0, v if mode == "pair" else 0)
            rate.append(k / a / max(r, 1e-300))
        rate = np.array(rate)
        ib = int(np.searchsorted(s.t, s.tb))
        bad = np.where(rate < depth)[0]
        i0, i1 = bad[0] - 1, bad[-1] + 1
        if i0 < 0 or i1 >= len(s.t): raise RuntimeError(f"range k={k}")

        def sysm(t):
            """dx=a x+b p, dp=c x+d p, and the canonical frequency w (x p=1 units)"""
            p, v, H, a, V1, V2 = s.at(t)
            K, a3 = (k / a)**2, a**3
            if mode == "pair":
                S = K + 1.5 * v * v
                g = 2 * a3 * S / v                          # P=g zeta, du ~ 2K zeta/v ~ P/a3 at large K
                auu, auz = (3 * v * V1 / S - V1 / v), (2 * K / v - 4 * K * v / S)
                azu, azz = 3 * H * V1 / S - v / 2, -4 * H * K / S
                gd = 4 * H * K / S + V1 * (K - 1.5 * v * v) / (v * S)
                return auu, auz / g, azu * g, azz + gd, 1 / a3, a3 * K
            z2 = 1.0
            q = 0.0
            if mode == "chi" and t < s.tb: q = v * kin(p, delta, width)[1]
            m2 = V2 if mode == "test" else 0.0
            return q, 1 / a3, -a3 * (K + m2), -q, 1 / a3, a3 * K

        # variables: X=<xx> w, C=<xp>, P=<pp>/w with w=k a^2: vacuum X=P=1, C=0
        def rhs(t, y):
            A, B, C_, D, _, _ = sysm(t)
            _, v, H, a, *_ = s.at(t)
            w = k * a * a
            x, c, p = y
            return [(2 * A * x + 2 * B * w * c + 2 * H * x) / v, (A * c + B * w * p + C_ / w * x + D * c) / v, (2 * C_ / w * c + 2 * D * p - 2 * H * p) / v]
        r = solve_ivp(rhs, (s.t[i0], s.t[i1]), [1.0, 0.0, 1.0], method="DOP853", rtol=1e-9, atol=1e-11, max_step=0.05)
        x, c, p = r.y[:, -1]
        return (x + p - 2) / 4, x * p - c * c - 1


def kin(p, delta, width):
    """b and db/dphi of V7: b=-L(1+(L/130)^16)^(-1/16), L=(1+delta) 550 sin^2, on for phi mod 40 above 31; smoothed over width before 40"""
    f = p % 40.0
    if f < 24.0: return 0.0, 0.0
    L, L1 = 550 * (1 + delta) * math.sin(W0 * f)**2, 550 * (1 + delta) * W0 * math.sin(2 * W0 * f)
    r = (L / 130)**16
    b, b1 = -L * (1 + r)**(-1 / 16), -L1 * (1 + r)**(-17 / 16)
    if f < 31.0:
        x = (f - 24) / 7
        S, S1 = x**3 * (10 - 15 * x + 6 * x * x), 30 * x * x * (1 - x)**2 / 7
        b, b1 = b * S, b1 * S + b * S1
    x = (40 - f) / width if width > 0 else 2.0
    if x < 1:
        S, S1 = x**3 * (10 - 15 * x + 6 * x * x), -30 * x * x * (1 - x)**2 / width
        b, b1 = b * S, b1 * S + b * S1
    return b, b1


WELL = None


def one(x, mode, kw):
    global WELL
    WELL = WELL or Well()
    try: return float(WELL.number(10.0**x, mode, **kw)[0])
    except RuntimeError: return 0.0


def charge(well, mode, e=np.arange(-28, 15) / 14, given=None, **kw):
    n = given
    if n is None:
        n = []
        for x in e:
            try: n.append(float(well.number(10.0**x, mode, **kw)[0]))
            except RuntimeError: n.append(0.0)
    q = 10**(4 * e) * np.array(n) / (2 * math.pi**2)
    return (2 if mode == "grav" else 1) * float(np.sum((q[1:] + q[:-1]) / 2) * (e[1] - e[0]) * math.log(10)), n


if __name__ == "__main__":
    from multiprocessing import Pool
    w = Well()
    print("phase", w.phase, "constraint", w.constraint, flush=True)
    out = {"phase": w.phase, "constraint_at_exit": w.constraint}
    for k in (0.1, 1.0, 2.738):
        print(k, [w.number(k, "pair", depth=d) for d in (30, 60, 120)], w.number(k, "test"), flush=True)
    E = np.arange(-28, 15) / 14
    cases = [("phi_pair_60", "pair", dict(depth=60.0)), ("phi_pair_180", "pair", dict(depth=180.0)), ("phi_test_60", "test", dict(depth=60.0)), ("phi_test_180", "test", dict(depth=180.0)),
             ("grav_300", "grav", dict(depth=300.0)), ("grav_900", "grav", dict(depth=900.0)), ("chi_300", "chi", dict(depth=300.0)), ("chi_600", "chi", dict(depth=600.0))]
    with Pool(2) as pool:
        for name, m, kw in cases:
            r = pool.starmap(one, [(x, m, kw) for x in E], 1)
            c, n = charge(None, m, E, given=r)
            out[name] = {"charge": c, "charge_other_grid": charge(None, m, E[::2], given=r[::2])[0], "n": [float("%.4g" % x) for x in n]}
            print(name, c, out[name]["charge_other_grid"], flush=True)
            (HERE / "r1_quanta.json").write_text(json.dumps(out, indent=1))
