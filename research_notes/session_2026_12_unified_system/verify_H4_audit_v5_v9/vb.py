"""Own background and linear system for the V4 cycle. Clock everywhere: ds = E dt, E^2 = v^2/2+|V|+rho_r+rho_m.

Differences from the builder: one clock for the whole cycle, H integrated as a variable near the bounce and the
turnaround, constraint damping in the lapse equation (the energy constraint error decays as a^(-2 kappa)),
fluids carried as contrast and velocity per enthalpy. Units: rho_c=1, M_Pl=1, H in E_b^2/M_Pl.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
PER = 40.0; W = math.pi / PER
HB = (2.2e16 / 2.435e18)**4
XT = 1.5824228041267403e-112       # x today, recorded input
SQ = math.sqrt

class Cyc:
    def __init__(s, cr=3e-8, fm=2.52529848e-24, VDE=1.15714313e-111, cde=1.3, d0=1.0, xs=1e-3 * XT, Vek=0.25, al=1100.0, Hsw=0.01, lr=0.0, lm=0.0):
        s.cr, s.cm = cr * math.exp(lr), cr * fm * math.exp(lm)
        s.VDE, s.A, s.d0, s.xs, s.Vek, s.al, s.Hsw = VDE, cde * PER / (2 * math.pi), d0, xs, Vek, al, Hsw
    def V(s, f):
        S = math.sin(W * f); ex = s.al * S * S
        t = -s.Vek * math.exp(-ex) if ex < 740 else 0.0
        l1 = s.al * W * math.sin(2 * W * f); l2 = 2 * s.al * W * W * math.cos(2 * W * f)
        th = 2 * W * f; g = g1 = g2 = 0.0
        for n, c in ((1, 1.0), (2, .45), (3, .18), (4, .05)):
            g += c * math.sin(n * th); g1 += n * c * math.cos(n * th); g2 -= n * n * c * math.sin(n * th)
        g1 *= 2 * W * s.A; g2 *= 4 * W * W * s.A
        p = s.VDE * math.exp(s.A * g)
        return t + p, -l1 * t + g1 * p, (l1 * l1 - l2) * t + (g1 * g1 + g2) * p
    def x_rho(s, rho):
        if rho > 700 * s.xs: return rho - 2 * s.d0 * s.xs
        r = rho / s.xs; y = max(r / (1 + 2 * s.d0), r - 2 * s.d0)      # g(y)=y+2d0(1-e^-y) concave: Newton from the left
        for _ in range(60):
            e = math.exp(-y); d = (y - 2 * s.d0 * math.expm1(-y) - r) / (1 + 2 * s.d0 * e); y -= d
            if abs(d) < 1e-15 * y: break
        return y * s.xs
    def state(s, y, seg):
        """y=(phi, ln v, ln rho_r, ln rho_m, N, g); seg=(mode, sign, H scale)"""
        mode, sg, Hs = seg
        f, v, rr, rm = y[0], math.exp(y[1]), math.exp(y[2]), math.exp(y[3])
        V, V1, V2 = s.V(f); Y = v * v / 2; rho = Y + V + rr + rm
        if mode == "H":
            H = y[5] * Hs
            x = 6 * H * H / (1 + SQ(1 - 12 * H * H)) if sg == 0 else s.x_rho(rho)
        else:
            x = s.x_rho(rho); H = sg * SQ(max(x * (1 - x), 0) / 3)
        P = v * v + 4 * rr / 3 + rm
        ex = math.exp(-min(x / s.xs, 700.0))
        Hd = -0.5 * P * (1 - 2 * x) / (1 + 2 * s.d0 * ex)
        S = H**4 / (H**4 + s.Hsw**4) if H > 0 and sg == 1 else 0.0
        return dict(f=f, v=v, rr=rr, rm=rm, V=V, V1=V1, V2=V2, rho=rho, x=x, H=H, P=P, Hd=Hd, Jr=s.cr * v**3 * S, Jm=s.cm * v**3 * S,
                    E=SQ(Y + abs(V) + rr + rm), N=y[4], Y=Y)
    def bgdot(s, b, Hs):
        v, H = b["v"], b["H"]
        return [v, -3 * H - (b["V1"] + b["Jr"] + b["Jm"]) / v, -4 * H + b["Jr"] * v / b["rr"], -3 * H + b["Jm"] * v / b["rm"], H, b["Hd"] / Hs]
    # perturbations: Z=(z,u,pi/v,Dr=drho_r/(4rho_r/3),Tr=q_r/(4rho_r/3),Dm,Tm); lin source: dlnc_r=src, dlnc_m=.75 src
    def pdot(s, b, Z, k, src=0.0, kap=3.0):
        z, u, pv, Dr, Tr, Dm, Tm = Z
        v, H, Pr, Pm = b["v"], b["H"], 4 * b["rr"] / 3, b["rm"]
        K = k * k * math.exp(-2 * b["N"]); p = pv * v
        drf, dpf = v * p + b["V1"] * u, v * p - b["V1"] * u
        dr, dp = drf + Pr * Dr + Pm * Dm, dpf + Pr * Dr / 3
        q = v * u + Pr * Tr + Pm * Tm
        C = 2 * K * z - dr
        al = (2 * K * z - 1.5 * (dr + dp) - kap * (1 if H > 0 else -1) * C) / (K + 1.5 * b["P"])
        J = b["Jr"] + b["Jm"]; vd = -3 * H * v - b["V1"] - J
        dJr, dJm = b["Jr"] * (3 * pv + src), b["Jm"] * (3 * pv + .75 * src)
        zd = H * al - q / 2
        ud = p + v * al
        pid = al * vd - 3 * H * p - (K + b["V2"]) * u - dJr - dJm
        # drho_i' = -3H(drho+dp) -3H P al -K q + J v(dJ/J + pi/v + al); divide by P_i
        Gr, Gm = b["Jr"] * v / Pr, b["Jm"] * v / Pm          # source over enthalpy
        lPr, lPm = -4 * H + 4 / 3 * Gr, -3 * H + Gm
        er = Gr * (4 * pv + src + al); em = Gm * (4 * pv + .75 * src + al)
        Drd = -4 * H * Dr - 3 * H * al - K * Tr + er - lPr * Dr
        Trd = -3 * H * Tr + Dr / 3 + al + Gr * u / v - lPr * Tr
        Dmd = -3 * H * Dm - 3 * H * al - K * Tm + em - lPm * Dm
        Tmd = -3 * H * Tm + al + Gm * u / v - lPm * Tm
        return [zd, ud, pid / v - pv * vd / v, Drd, Trd, Dmd, Tmd], C, al, q, dr
    def start(s, fb, t0=1e-3):
        """Just after the bounce with empty fluids: H=t P/2 (1-2x=-1), J ~ (t P/2/Hsw)^4."""
        V, V1, _ = s.V(fb); v = SQ(2 * (1 + 2 * s.d0 * s.xs - V)); g = v * v / 2 / s.Hsw
        I = g**4 * t0**5 / 5
        vd = -V1
        return [fb + v * t0, math.log(v + vd * t0), math.log(s.cr * v**4 * I), math.log(s.cm * v**4 * I), v * v * t0 * t0 / 4, v * v / 2 * t0]
    def run(s, fb, k=None, Z0=(1.0, 0.0), src=0.0, rtol=1e-9, extra=None, x0=(), atx=1e-10, stop=None, method="DOP853", kap=3.0):
        """bounce to bounce. extra(b,tail)->d tail/dt. Returns list of (seg, sol)."""
        y = list(s.start(fb)); nz = 0
        b = s.state(y, ("H", 1, 1.0))
        if k is not None:
            z, u = Z0; K = k * k * math.exp(-2 * b["N"])
            p = (2 * K * z - b["V1"] * u) / b["v"]
            # fluid values of the leading order t^5 source: D_i = (4 pi/v + al + src)(rho/P), T_i = u/v*(rho/P)
            A = (2 * K * z - 1.5 * (2 * b["v"] * p)) / (K + 1.5 * b["P"])
            y += [z, u, p / b["v"], (4 * p / b["v"] + A + src) * .75, u / b["v"] * .75, 4 * p / b["v"] + A + .75 * src, u / b["v"]]; nz = 7
        y += list(x0); out = []; t = 0.0
        ne = 6 + nz
        def seg_run(seg, y, t, cond, dirn, T=400.0):
            Hs = seg[2]
            def f(_, q):
                try: b = s.state(q, seg); d = s.bgdot(b, Hs)
                except (OverflowError, ZeroDivisionError, ValueError): return [math.nan] * len(q)      # trial step rejected
                if nz: d += s.pdot(b, q[6:13], k, src, kap)[0]
                if x0: d += list(extra(b, q[ne:]))
                e = 1 / b["E"]; return [a * e for a in d]
            def ev(_, q): return cond(s.state(q, seg), q)
            ev.terminal, ev.direction = True, dirn
            tol = [1e-11, 1e-11, 1e-11, 1e-11, 1e-11, 1e-12] + [1e-11] * nz + ([atx] * len(x0) if np.isscalar(atx) else list(atx))
            o = solve_ivp(f, (t, t + T), y, method=method, rtol=rtol, atol=tol, events=ev, dense_output=True, max_step=0.4)
            if o.status != 1: raise RuntimeError(f"{seg} {o.message} t={o.t[-1]} {s.state(o.y[:,-1],seg)}")
            out.append((seg, o)); return o.y_events[0][0].copy(), o.t_events[0][0]
        y, t = seg_run(("H", 1, 1.0), y, t, lambda b, q: b["rho"] - 0.5, -1)
        if stop is not None:
            y, t = seg_run(("C", 1, 1.0), y, t, lambda b, q: stop(b), 0); return out
        y, t = seg_run(("C", 1, 1.0), y, t, lambda b, q: b["V"] / b["E"]**2 - .4, -1)
        b = s.state(y, ("C", 1, 1.0)); Hs = b["H"]; y[5] = 1.0; s.H_in = Hs
        y, t = seg_run(("H", 0, Hs), y, t, lambda b, q: q[5] + 1, -1)
        y, t = seg_run(("C", -1, 1.0), y, t, lambda b, q: b["rho"] - 0.5, 1)
        b = s.state(y, ("C", -1, 1.0)); y[5] = b["H"]
        y, t = seg_run(("H", -1, 1.0), y, t, lambda b, q: q[5], 1)
        return out
    def zeta(s, b, Z):
        q = b["v"] * Z[1] + 4 * b["rr"] / 3 * Z[4] + b["rm"] * Z[6]
        return Z[0] - b["H"] * q / b["P"], Z[0] - b["H"] * Z[1] / b["v"]

def settle(c, n=4):
    f = 1.309; h = []
    for _ in range(n):
        o = c.run(f); y = o[-1][1].y[:, -1]; f = (y[0] + 20) % 40 - 20; h.append((f, y[4]))
    return f, h

def find(c, out, fun, seg_i=1):
    """root of fun(b) on segment seg_i"""
    from scipy.optimize import brentq
    seg, o = out[seg_i]
    g = lambda t: fun(c.state(o.sol(t), seg))
    ts = np.linspace(o.t[0], o.t[-1], 3000); v = [g(t) for t in ts]
    i = next(i for i in range(len(ts) - 1) if v[i] * v[i + 1] <= 0)
    t = brentq(g, ts[i], ts[i + 1], xtol=1e-13, rtol=1e-15); y = o.sol(t); return y, c.state(y, seg)
