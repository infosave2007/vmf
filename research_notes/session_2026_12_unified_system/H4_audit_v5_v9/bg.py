"""Own background integrator for the V4 cycle (does not import the author's code).

Clocks. Expansion after reheating: N = ln a. Everywhere else: phi, which grows
monotonically (phidot > 0). All densities in rho_c, H in E_b^2/M_Pl.
State in the phi clock: (ln v, ln rho_r, ln rho_m, N, g); in the bounce stage rho_i/c_i instead of logs. g is q (x=cos^2 q) near the
bounce, h=H/v at the turnaround and unused in contraction (H from the constraint).
"""
import math
import numpy as np
from scipy.integrate import solve_ivp

PER = 40.0
E_B, M_PL = 2.2e16, 2.435e18
HBAR = (E_B / M_PL)**4
BENCH = dict(V_DE=1.15714313e-111, f_mat=2.52529848e-24, c_r=3e-8, c_de=1.3, d0=1.0, H_sw=0.01, V_ek=0.25, alpha=1100.0)


class Model:
    def __init__(self, x_s=None, log_r=0.0, log_m=0.0, **kw):
        self.p = {**BENCH, **kw}
        self.c_r = self.p["c_r"] * math.exp(log_r)
        self.c_m = self.p["c_r"] * self.p["f_mat"] * math.exp(log_m)
        self.x_s = x_s
        self.d0 = self.p["d0"]

    # potential, first and second derivative (analytic)
    def V(self, f):
        p = self.p
        w = math.pi / PER
        s2, S2, C2 = math.sin(w * f)**2, math.sin(2 * w * f), math.cos(2 * w * f)
        arg = p["alpha"] * s2
        tr = -p["V_ek"] * math.exp(-arg) if arg < 740 else 0.0
        L1, L2 = p["alpha"] * w * S2, 2 * p["alpha"] * w * w * C2
        t = 2 * w * f
        A, k = p["c_de"] * PER / (2 * math.pi), 2 * w
        cs = (1.0, 0.45, 0.18, 0.05)
        g = sum(c * math.sin((i + 1) * t) for i, c in enumerate(cs))
        g1 = k * sum((i + 1) * c * math.cos((i + 1) * t) for i, c in enumerate(cs))
        g2 = -k * k * sum((i + 1)**2 * c * math.sin((i + 1) * t) for i, c in enumerate(cs))
        pl = p["V_DE"] * math.exp(A * g)
        return tr + pl, -tr * L1 + pl * A * g1, tr * (L1 * L1 - L2) + pl * ((A * g1)**2 + A * g2)

    def screen(self, x):
        r = x / self.x_s
        return 2 * self.d0 * math.exp(-r) if r < 740 else 0.0

    def rho_of_x(self, x):
        return x - 2 * self.d0 * self.x_s * math.expm1(-min(x / self.x_s, 740.0))

    def x_of_rho(self, rho):
        """Bisection-safe Newton for rho(x)=rho, x>=0."""
        if rho > 800 * self.x_s:
            return rho - 2 * self.d0 * self.x_s
        lo, hi = 0.0, rho
        x = rho / (1 + 2 * self.d0)
        for _ in range(200):
            f = self.rho_of_x(x) - rho
            if f > 0:
                hi = x
            else:
                lo = x
            new = x - f / (1 + self.screen(x))
            x_new = new if lo < new < hi else 0.5 * (lo + hi)
            if abs(x_new - x) < 1e-15 * x_new:
                return x_new
            x = x_new
        return x

    def gate(self, H):
        return 0.0 if H <= 0 else H**4 / (H**4 + self.p["H_sw"]**4)

    # ------------------------------------------------------------------
    def point(self, stage, clock, y):
        """All background quantities at a state."""
        if stage == "N":
            phi, fp, lr, lm = y[:4]
            N, rr, rm = clock, math.exp(lr), math.exp(lm)
            V, V1, V2 = self.V(phi)
            # rho(x) = x(1-x) fp^2/6 + V + rr + rm
            src = V + rr + rm
            if src <= 0:
                return dict(phi=phi, v=0.0, rr=rr, rm=rm, N=N, V=V, V1=V1, V2=V2, x=0.0, H=0.0, P=1.0, Hd=0.0, Fr=0.0, Fm=0.0, rho=1.0)
            x = src / (1 + 2 * self.d0)          # left of the root of a concave function: Newton is monotone
            for _ in range(100):
                f = self.rho_of_x(x) - x * (1 - x) * fp * fp / 6 - src
                step = f / (1 + self.screen(x) - (1 - 2 * x) * fp * fp / 6)
                xn = x - step
                if xn <= 0:
                    xn = x / 2
                done = abs(xn - x) < 1e-15 * xn
                x = xn
                if done:
                    break
            H = math.sqrt(x * (1 - x) / 3)
            v = fp * H
        else:
            phi, lv, lr, lm, N = clock, y[0], y[1], y[2], y[3]
            v = math.exp(lv)
            if stage == "bounce":          # linear, in units of the couplings
                rr, rm = self.c_r * max(lr, 0.0), self.c_m * max(lm, 0.0)
            else:
                rr, rm = math.exp(lr), math.exp(lm)
            V, V1, V2 = self.V(phi)
            if stage == "bounce":
                q = y[4]
                x, H = math.cos(q)**2, math.sin(2 * q) / (2 * math.sqrt(3))
            elif stage == "turn":
                H = y[4] * v
                x = 6 * H * H / (1 + math.sqrt(1 - 12 * H * H))
            else:
                rho = v * v / 2 + V + rr + rm
                x = self.x_of_rho(rho)
                H = (1 if stage == "kin" else -1) * math.sqrt(x * (1 - x) / 3)
        P = v * v + 4 * rr / 3 + rm
        Hd = -0.5 * P * (1 - 2 * x) / (1 + self.screen(x))
        S = self.gate(H)
        return dict(phi=phi, v=v, rr=rr, rm=rm, N=N, V=V, V1=V1, V2=V2, x=x, H=H, P=P, Hd=Hd,
                    Fr=self.c_r * v**3 * S, Fm=self.c_m * v**3 * S, rho=v * v / 2 + V + rr + rm)

    def rhs(self, stage, clock, y, b=None):
        b = b or self.point(stage, clock, y)
        v, H = b["v"], b["H"]
        F = b["Fr"] + b["Fm"]
        if stage == "bounce":
            lr_t = -4 * H * y[1] + b["Fr"] * v / self.c_r
            lm_t = -3 * H * y[2] + b["Fm"] * v / self.c_m
        else:
            lr_t = -4 * H + b["Fr"] * v / b["rr"]
            lm_t = -3 * H + b["Fm"] * v / b["rm"]
        if stage == "N":
            fp = y[1]
            return [fp, -(3 + b["Hd"] / H**2) * fp - (b["V1"] + F) / H**2, lr_t / H, lm_t / H]
        lv = (-3 * H * v - b["V1"] - F) / v**2
        out = [lv, lr_t / v, lm_t / v, H / v]
        if stage == "bounce":
            out.append(math.sqrt(3) / 2 * b["P"] / (1 + self.screen(b["x"])) / v)
        elif stage == "turn":
            out.append(b["Hd"] / v**2 - y[4] * lv)
        else:
            out.append(0.0)
        return out

    # ------------------------------------------------------------------
    def cycle(self, phi_b, rtol=1e-10, stop_N=None, extra=None, y_extra=(), atol_extra=1e-12, method="DOP853"):
        """One cycle from a bounce at phi_b. Returns list of (stage, solution) and the end state.

        extra(stage, b, dclock_dt_inverse, tail) -> d tail / d t   (physical time), appended to the state.
        """
        ne = len(y_extra)
        segs = []

        def go(stage, c0, c1, y, event, direction, atol, max_step=np.inf):
            nb = 4 if stage == "N" else 5

            def f(c, s):
                b = self.point(stage, c, s)
                if not b["H"] and stage == "N":      # trial step beyond the turnaround: reject it
                    return [math.nan] * len(s)
                d = self.rhs(stage, c, s, b)
                if ne:
                    rate = 1 / (b["H"] if stage == "N" else b["v"])
                    d = [*d, *(np.asarray(extra(stage, b, s[nb:])) * rate)]
                return d

            def ev(c, s):
                return event(c, s, self.point(stage, c, s))
            ev.terminal, ev.direction = True, direction
            sol = solve_ivp(f, (c0, c1), y, method=method, rtol=rtol, atol=[*atol, *([atol_extra] * ne if np.isscalar(atol_extra) else atol_extra)],
                            events=ev, dense_output=True, max_step=max_step)
            if sol.status != 1:
                raise RuntimeError(f"{stage}: {sol.message} {c0} {sol.t[-1]}")
            segs.append((stage, sol))
            return sol.t_events[0][0], sol.y_events[0][0].copy()

        V, _, _ = self.V(phi_b)
        v = math.sqrt(2 * (self.rho_of_x(1.0) - V))
        a5 = [1e-11, 1e-10, 1e-10, 1e-11, 1e-12]
        y = np.array([math.log(v), 0.0, 0.0, 0.0, 0.0, *y_extra])
        phi, y = go("bounce", phi_b, phi_b + 60, y, lambda c, s, b: b["x"] - 3e-3, -1, a5, 0.05)
        b = self.point("bounce", phi, y)
        # kination: phi clock, H from the constraint, until the kinetic share falls to 0.9
        y[1:3] = math.log(b["rr"]), math.log(b["rm"])
        phi, y = go("kin", phi, phi + 60, y, lambda c, s, b: b["v"]**2 / 2 - 0.9 * b["rho"], -1, a5, 0.05)
        b = self.point("kin", phi, y)
        yN = np.array([phi, b["v"] / b["H"], y[1], y[2], *y[5:]])
        N0 = y[3]
        a4 = [1e-11, 1e-13, 1e-10, 1e-10]
        if stop_N is not None:
            N, yN = go("N", N0, stop_N + 50, yN, lambda c, s, b: c - stop_N, 1, a4, 0.25)
            return segs, ("N", N, yN)
        # leave the N clock when the field has become kinetic again (V/rho falls through 0.3)
        N, yN = go("N", N0, 400.0, yN, lambda c, s, b: b["V"] / b["rho"] - 0.3, -1, a4, 0.25)
        b = self.point("N", N, yN)
        y = np.array([math.log(b["v"]), yN[2], yN[3], N, b["H"] / b["v"], *yN[4:]])
        self.H_in = b["H"]
        phi, y = go("turn", yN[0], yN[0] + 40, y, lambda c, s, b: s[4] * math.exp(s[0]) / self.H_in + 1, -1, a5, 0.02)
        self.turn_mismatch = abs(self.x_of_rho(self.point("turn", phi, y)["rho"]) / self.point("turn", phi, y)["x"] - 1)
        phi, y = go("contract", phi, phi + 60, y, lambda c, s, b: b["x"] - 3e-3, 1, a5, 0.02)
        # bounce branch from below: q in (-pi/2, 0)
        b = self.point("contract", phi, y)
        y[1], y[2] = b["rr"] / self.c_r, b["rm"] / self.c_m
        y[4] = -math.acos(math.sqrt(b["x"]))
        phi, y = go("bounce", phi, phi + 60, y, lambda c, s, b: s[4], 1, a5, 0.05)
        return segs, ("bounce", phi, y)


def x_today(model_x0=None):
    return model_x0


def settled(x_s, **kw):
    """Iterate cycles until the bounce phase repeats."""
    m = Model(x_s, **kw)
    phi, hist = 0.0, []
    for _ in range(3):
        _, (_, f, y) = m.cycle(phi)
        hist.append((f % PER, y[3]))
        phi = f % PER
        phi = phi - PER if phi > PER / 2 else phi
    return m, phi, hist
