#!/usr/bin/env python3
"""One action, two fields, one cycle: background solver from bounce to bounce.

S = R/2 - (d phi)^2/2 - V(phi) - F(phi)(d chi)^2/2 - W(phi,chi) - mu^2 sqrt(2X) - U(Psi).
Units M_Pl=1, densities in rho_c=E_b^4, time in M_Pl/E_b^2.
State in the density branches: phi, p=phidot a^3, chi, pi=F chidot a^3, R=rho_r a^4, M=rho_m a^3; variable N.
a=1 at the bounce that opens the cycle.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field, replace

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, "/home/user/infosave2007/cuscuton-cycles/verification")
sys.dont_write_bytecode = True

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from cuscuton_common import invert_screened_rho_to_x

M_PL_GEV = 2.435e18
GEV_IN_INV_MPC = 1.563738e38
OMEGA_R_H2 = 4.18e-5
PHI_FREEZE_40 = 23.64604833
G_STAR = 106.75
B_FLOOR = 130.0


def step(x: float) -> tuple[float, float, float]:
    """Quintic step 0..1 with two derivatives."""
    if x <= 0:
        return 0.0, 0.0, 0.0
    if x >= 1:
        return 1.0, 0.0, 0.0
    return x**3 * (10 - 15 * x + 6 * x * x), 30 * x**2 * (1 - x)**2, 60 * x * (1 - x) * (1 - 2 * x)


@dataclass
class Params:
    P: float = 40.0
    V_ek: float = 0.25
    V_DE: float = 1.15714313e-111
    c_de: float = 1.3
    x_s: float = 0.0
    delta0: float = 1.0
    chi0: float = 0.5
    m: float = 1e-10
    alpha: float = 1e-6
    B: float = 1e-17
    C: float = 1.0
    f: float | None = None      # axion-like W if given
    R0: float = 0.0             # rho_r a^4 made gravitationally at each bounce
    E_b: float = 2.2e16
    n_sw: float = 100.0
    rtol: float = 1e-10


class Model:
    def __init__(self, p: Params):
        self.p = p
        s = p.P / 40.0
        self.s = s
        self.well = 1100.0 * s * s
        self.A_de = p.c_de * p.P / (2 * math.pi)
        self.kp = 2 * math.pi / p.P
        self.z_C, self.z_on = (0.0, 4.0 * s), (2.0 * s, 6.0 * s)
        self.z_F, self.z_A, self.z_off = (24 * s, 31 * s), (26 * s, 31 * s), (31.5 * s, 33 * s)

    # --- functions of phi -------------------------------------------------
    def V(self, phi):
        p = self.p
        th = self.kp * phi
        sn, cs = math.sin(th / 2), math.cos(th / 2)
        arg = self.well * sn * sn
        tr = dtr = 0.0
        if arg < 700:
            e = p.V_ek * math.exp(-arg)
            tr, dtr = -e, e * 2 * self.well * sn * cs * math.pi / p.P
        g = math.sin(th) + 0.45 * math.sin(2 * th) + 0.18 * math.sin(3 * th) + 0.05 * math.sin(4 * th)
        dg = math.cos(th) + 0.9 * math.cos(2 * th) + 0.54 * math.cos(3 * th) + 0.2 * math.cos(4 * th)
        pl = p.V_DE * math.exp(self.A_de * g)
        return tr + pl, dtr + pl * self.A_de * self.kp * dg

    def F(self, phi):
        """F and F'. delta of the tilt is irrelevant for the background (chidot=0 in contraction)."""
        q = phi % self.p.P
        a, b = self.z_F
        if q <= a:
            if q >= self.z_C[1]:
                return 1.0, 0.0
            S, Sp, _ = step(q / self.z_C[1])
            return self.p.C + (1 - self.p.C) * S, (1 - self.p.C) * Sp / self.z_C[1]
        w = math.pi / self.p.P
        k = self.well / 2
        L, Lp = k * math.sin(w * q)**2, k * w * math.sin(2 * w * q)
        r = (L / B_FLOOR)**16
        gg = (1 + r)**(-1 / 16)
        lb, lbp = -2 * L * gg + math.log(self.p.C), -2 * Lp * gg / (1 + r)
        if q < b:
            S, Sp, _ = step((q - a) / (b - a))
            lb, lbp = S * lb, S * lbp + Sp / (b - a) * lb
        val = math.exp(lb)
        return val, val * lbp

    def mass(self, phi):
        q = phi % self.p.P
        a, b = self.z_on
        c, d = self.z_off
        if q <= a or q >= d:
            return 0.0, 0.0
        if q < b:
            S, Sp, _ = step((q - a) / (b - a))
            return self.p.m * S, self.p.m * Sp / (b - a)
        if q <= c:
            return self.p.m, 0.0
        S, Sp, _ = step((q - c) / (d - c))
        return self.p.m * (1 - S), -self.p.m * Sp / (d - c)

    def A(self, phi):
        q = phi % self.p.P
        a, b = self.z_A
        S, Sp, Spp = step((q - a) / (b - a))
        return self.p.chi0 * S, self.p.chi0 * Sp / (b - a), self.p.chi0 * Spp / (b - a)**2

    def W(self, phi, chi):
        """W, W_phi, W_chi in the epoch before the displacement (A=0)."""
        F, Fp = self.F(phi)
        m, mp = self.mass(phi)
        if self.p.f is None:
            u, up = 0.5 * chi * chi, chi
        else:
            f = self.p.f
            u, up = 2 * f * f * math.sin(chi / f / 2)**2, f * math.sin(chi / f)
        return F * m * m * u, (Fp * m * m + 2 * F * m * mp) * u, F * m * m * up, F, Fp, m

    def x_of(self, rho):
        return invert_screened_rho_to_x(rho, self.p.delta0, self.p.x_s)

    def H_of(self, rho):
        x = self.x_of(rho)
        return math.sqrt(max(x * (1 - x), 0.0) / 3)

    def Hdot(self, rho, enthalpy):
        x = self.x_of(rho)
        e = math.exp(-x / self.p.x_s) if self.p.x_s > 0 and x < 700 * self.p.x_s else 0.0
        return -0.5 * enthalpy * (1 - 2 * x) / (1 + 2 * self.p.delta0 * e)

    # --- branches ---------------------------------------------------------
    def bounce(self, y, rising: bool, displaced: bool):
        """Cosmic time. y=(phi,v,chi,w,R,M,H,N). rising: from H=0 to rho=0.9, else from rho=0.9 to H=0."""
        al, B = self.p.alpha, self.p.B

        def rates(y):
            phi, v, chi, w, R, M, H, N = y
            V, Vp = self.V(phi)
            if displaced:
                F, Fp = self.F(phi)
                W = Wp = Wc = m = 0.0
            else:
                W, Wp, Wc, F, Fp, m = self.W(phi, chi)
            rr, rm = R * math.exp(-4 * N), M * math.exp(-3 * N)
            rho = v * v / 2 + V + F * w * w / 2 + W + rr + rm
            G = al * m
            Hd = self.Hdot(rho, v * v + F * w * w + 4 * rr / 3 + rm)
            return rho, [v, -3 * H * v - Vp - Wp + Fp * w * w / 2, w,
                         -(3 * H + G + Fp / F * v) * w - Wc / F,
                         (1 - B) * F * G * w * w * math.exp(4 * N), B * F * G * w * w * math.exp(3 * N), Hd, H]

        if rising:
            ev = lambda t, y: rates(y)[0] - 0.9  # noqa: E731
            ev.direction = -1
        else:
            ev = lambda t, y: y[6]  # noqa: E731
            ev.direction = 1
        ev.terminal = True
        sol = solve_ivp(lambda t, y: rates(y)[1], (0, 50), y, method="DOP853", rtol=self.p.rtol, events=ev, max_step=0.05,
                        atol=[1e-13, 1e-13, 1e-13, 1e-13, 1e-25, 1e-42, 1e-13, 1e-13])
        assert sol.status == 1, "bounce branch"
        return sol.y_events[0][0].copy(), sol

    def full_rates(self, N, y):
        phi, p, chi, pi, R, M = y
        a3 = math.exp(3 * N)
        V, Vp = self.V(phi)
        W, Wp, Wc, F, Fp, m = self.W(phi, chi)
        v, w = p / a3, pi / a3 / F
        G = self.p.alpha * m
        rho = v * v / 2 + V + F * w * w / 2 + W + R * math.exp(-4 * N) + M / a3
        H = self.H_of(rho)
        heat = F * G * w * w / H
        return rho, H, m, [v / H, a3 / H * (-Vp - Wp + Fp * w * w / 2), w / H, a3 / H * (-Wc - F * G * w),
                           (1 - self.p.B) * heat * a3 * math.exp(N), self.p.B * heat * a3], (v, w, F, W, G)

    def fluid_rates(self, N, y):
        phi, p, lx, R, M = y
        a3 = math.exp(3 * N)
        V, Vp = self.V(phi)
        X = math.exp(lx)
        G = self.p.alpha * self.p.m
        rho = p * p / a3 / a3 / 2 + V + (X + M) / a3 + R * math.exp(-4 * N)
        H = self.H_of(rho)
        return rho, H, [p / a3 / H, -a3 * Vp / H, -G / H, (1 - self.p.B) * G * X * math.exp(N) / H, self.p.B * G * X / H]

    def valley(self, phi):
        F, Fp = self.F(phi)
        _, A1, A2 = self.A(phi)
        return 1 + F * A1 * A1, Fp * A1 * A1 + 2 * F * A1 * A2

    def valley_rates(self, N, y, R, M):
        phi, p = y
        a3 = math.exp(3 * N)
        V, Vp = self.V(phi)
        G, Gp = self.valley(phi)
        v = p / a3 / G
        rho = G * v * v / 2 + V + R * math.exp(-4 * N) + M / a3
        # The floor is reached only by trial steps beyond the turnaround-entry event.
        H = max(self.H_of(rho), 1e-3 * math.sqrt(G * v * v + abs(V)))
        return rho, H, [v / H, a3 / H * (Gp * v * v / 2 - Vp)], V, G * v * v / 2

    # --- one cycle ---------------------------------------------------------
    def cycle(self, phi0, chi_start, R_old=0.0, M_old=0.0, w0=0.0, stop_H=None, dense=False) -> dict:
        """From the bounce phi0 (mod P) to the next bounce, or to H=stop_H in the expansion."""
        p, out = self.p, {}
        rt = p.rtol
        R, M = R_old + p.R0, M_old
        F0 = self.F(phi0)[0]
        W0 = self.W(phi0, chi_start)[0]
        v0 = math.sqrt(2 * (1 + (2 * p.delta0 * p.x_s) - self.V(phi0)[0] - W0 - R - M) - F0 * w0 * w0)
        y, sb = self.bounce([phi0, v0, chi_start, w0, R, M, 0.0, 0.0], True, False)
        out["H_residual_bounce_exit"] = y[6] / self.H_of(0.9) - 1
        N, a3 = y[7], math.exp(3 * y[7])
        Fe = self.F(y[0])[0]
        s = [y[0], y[1] * a3, y[2], Fe * y[3] * a3, y[4], y[5]]
        seg = []

        # field chi resolved
        def ev(N, y):
            _, H, m, _, _ = self.full_rates(N, y)
            return m / H / p.n_sw - 1
        ev.terminal, ev.direction = True, 1
        sol = solve_ivp(lambda N, y: self.full_rates(N, y)[3], (N, 60), s, method="DOP853", rtol=rt, events=ev, max_step=0.2,
                        atol=[1e-12, 1e-12, 1e-12, 1e-12, 1e-25, 1e-42], dense_output=dense)
        assert sol.status == 1, f"chi branch {sol.message}"
        seg.append(("field", sol))
        N, s = sol.t_events[0][0], sol.y_events[0][0]
        rho, H, m, _, (v, w, F, W, G) = self.full_rates(N, s)
        # Second-order adiabatic average; the total rho (hence H) is averaged the same way.
        rchi = F * w * w / 2 + W + 0.5 * (3 * H + G) * F * w * s[2]
        out.update(N_switch=N, chi_fraction_at_switch=rchi / rho, phi_switch=s[0])
        N_sw = N

        def ev2(N, y):
            return y[2] - lx0 + 60
        ev2.terminal = True
        lx0 = math.log(rchi) + 3 * N
        s = [s[0], s[1], lx0, s[4], s[5]]
        events = [ev2]
        if stop_H:
            es = lambda N, y: self.fluid_rates(N, y)[1] / stop_H - 1  # noqa: E731
            es.terminal = True
            events.append(es)
        sol = solve_ivp(lambda N, y: self.fluid_rates(N, y)[2], (N, 90), s, method="DOP853", rtol=rt, events=events, max_step=0.2,
                        atol=[1e-12, 1e-12, 1e-11, 1e-25, 1e-42], dense_output=dense)
        assert sol.status == 1, f"fluid branch {sol.message}"
        seg.append(("fluid", sol))
        if stop_H and len(sol.t_events[1]):
            out["N_stop"] = sol.t_events[1][0]
            return out
        N, s = sol.t_events[0][0], sol.y_events[0][0]
        out["N_chi_gone"], out["phi_freeze"] = N, s[0]
        R, M = s[3], s[4]
        out["R"], out["M"] = R, M

        # chi in its minimum A(phi)
        def ev3(N, y):
            rho, _, _, V, _ = self.valley_rates(N, y, R, M)
            return 1.0 if V >= 0 else rho + 0.1 * V
        ev3.terminal, ev3.direction = True, -1
        trap = lambda N, y: y[1]  # noqa: E731  phi turns back: it is caught in a minimum of the plateau
        trap.terminal, trap.direction = True, -1
        events = [ev3]
        if stop_H:
            es = lambda N, y: self.valley_rates(N, y, R, M)[1] / stop_H - 1  # noqa: E731
            es.terminal = True
            events.append(es)
        sol = solve_ivp(lambda N, y: self.valley_rates(N, y, R, M)[2], (N, 200), [s[0], s[1]], method="DOP853", rtol=rt,
                        events=events + [trap], max_step=0.2, atol=[1e-12, 1e-12], dense_output=dense)
        assert sol.status == 1, f"valley branch {sol.message}"
        assert not len(sol.t_events[-1]), "plateau trap"
        seg.append(("valley", sol))
        if stop_H:
            out["N_stop"] = sol.t_events[1][0]
            out["y_stop"] = sol.y_events[1][0].tolist()
            if dense:
                out["segments"] = seg
            return out
        N, s = sol.t_events[0][0], sol.y_events[0][0]
        out["phi_turn_entry"] = s[0] % p.P
        # turnaround in time, own Friedmann variable H
        rho, H, _, V, K = self.valley_rates(N, s, R, M)
        Hin, a3 = H, math.exp(3 * N)

        def turn(t, y):
            phi, v, h, n = y  # dt=dT/sqrt(H^2+v^2), v in Hin, h=H/Hin
            V, Vp = self.V(phi)
            G, Gp = self.valley(phi)
            vv = v * Hin
            rr, rm = R * math.exp(-4 * n), M * math.exp(-3 * n)
            rho = G * vv * vv / 2 + V + rr + rm
            u = 1 / math.sqrt(h * h + v * v)
            return [v * u, (-3 * h * v - (Vp + Gp * vv * vv / 2) / G / Hin**2) * u,
                    self.Hdot(rho, G * vv * vv + 4 * rr / 3 + rm) / Hin**2 * u, h * u]
        e4 = lambda t, y: y[2] + 1  # noqa: E731
        e4.terminal, e4.direction = True, -1
        sol = solve_ivp(turn, (0, 1e4), [s[0], s[1] / a3 / self.valley(s[0])[0] / Hin, 1.0, N], method="DOP853", rtol=rt,
                        events=e4, atol=1e-13, max_step=0.02)
        assert sol.status == 1, "turnaround"
        phi, v, h, N = sol.y_events[0][0]
        i = int(np.argmin(np.abs(sol.y[2])))
        out.update(phi_turn=float(np.interp(0, -sol.y[2], sol.y[0])) % p.P, N_turn=float(np.interp(0, -sol.y[2], sol.y[3])),
                   turn_time_index=i)
        seg.append(("turn", sol))
        out["turn_state"] = [phi, v * Hin, -Hin, N, R, M]
        rho = (v * Hin)**2 / 2 + self.V(phi)[0] + R * math.exp(-4 * N) + M * math.exp(-3 * N)
        out["H_residual_turnaround"] = self.H_of(rho) / Hin - 1

        # contraction: chi rests at chi_0, W=0
        def con(T, y):  # y=(phi, ln v, N), dT=dt sqrt(H^2+v^2)
            phi, lv, n = y
            V, Vp = self.V(phi)
            v = math.exp(lv)
            rho = v * v / 2 + V + R * math.exp(-4 * n) + M * math.exp(-3 * n)
            H = -self.H_of(rho)
            u = 1 / math.sqrt(H * H + v * v)
            return rho, H, [v * u, (-3 * H - Vp / v) * u, H * u]
        e5 = lambda T, y: con(T, y)[0] - 0.9  # noqa: E731
        e5.terminal = True
        sol = solve_ivp(lambda T, y: con(T, y)[2], (0, 100), [phi, math.log(v * Hin), N], method="DOP853", rtol=rt,
                        events=e5, atol=1e-13, max_step=0.02)
        assert sol.status == 1, "contraction"
        seg.append(("contraction", sol))
        s = sol.y_events[0][0]
        v, N = math.exp(s[1]), s[2]
        y, _ = self.bounce([s[0], v, p.chi0, 0.0, R, M, -self.H_of(0.9), N], False, True)
        rho = y[1]**2 / 2 + self.V(y[0])[0]
        out.update(phi_end=y[0], N_end=y[7], phase_end=(y[0] + p.P / 2) % p.P - p.P / 2, chi_end=p.chi0, w_end=0.0,
                   constraint_at_bounce=rho / (1 + 2 * p.delta0 * p.x_s) - 1,
                   R_end=R * math.exp(-4 * y[7]), M_end=M * math.exp(-3 * y[7]))
        out["N_sw"] = N_sw
        if dense:
            out["segments"] = seg
            out["bounce_solution"] = sb
        return out


# ---------------------------------------------------------------------------
# late universe (V8 method, any P and delta0) and calibration
# ---------------------------------------------------------------------------
def x0_of(h, E_b):
    H0 = h / 2997.92458 / GEV_IN_INV_MPC
    return 3 * H0**2 * M_PL_GEV**2 / E_b**4


def late_universe(omega_m, h, c_de, s, delta0=1.0, P=40.0):
    """Field released from rest at the freeze point; returns V_DE/x0 and tables. Copy of the V8 method with P and delta0 free."""
    omega_r = OMEGA_R_H2 / h**2
    frz = PHI_FREEZE_40 * P / 40
    probe = Model(Params(P=P, c_de=c_de, V_DE=1.0, V_ek=0.0))

    def x_of(source, kin):
        q = 1 - kin
        x = source / q
        for _ in range(80):
            e = math.exp(-x / s) if x < 700 * s else 0.0
            d = (q * x + 2 * delta0 * s * (1 - e) - source) / (q + 2 * delta0 * e)
            x = max(x - d, 1e-9)
            if abs(d) < 1e-13 * x:
                return x
        raise ArithmeticError("late inversion")

    fl = lambda N: omega_m * np.exp(-3 * N) + omega_r * np.exp(-4 * N)  # noqa: E731

    def run(lv, dense=False):
        amp = math.exp(lv)

        def rhs(N, y):
            V, Vp = (amp * q for q in probe.V(y[0]))
            x = x_of(fl(N) + V, y[1]**2 / 6)
            e = math.exp(-x / s) if x < 700 * s else 0.0
            P3 = 3 * omega_m * math.exp(-3 * N) + 4 * omega_r * math.exp(-4 * N) + y[1]**2 * x
            return [y[1], -(3 - 0.5 * P3 / (x * (1 + 2 * delta0 * e))) * y[1] - 3 * Vp / x]
        sol = solve_ivp(rhs, (-7, 0), [frz, 0], rtol=1e-9, atol=1e-12, dense_output=dense)
        if dense:
            return sol.sol
        q, dq = sol.y[:, -1]
        return x_of(fl(0.0) + amp * probe.V(q)[0], dq * dq / 6) - 1
    c = math.log(1 - omega_m + 2 * delta0 * s) - math.log(probe.V(frz)[0])
    lv = brentq(run, c - 2.5, c + 1.2, xtol=1e-10)
    sol, N = run(lv, True), np.linspace(-7, 0, 901)
    amp, y = math.exp(lv), sol(N)
    x = np.array([x_of(fl(n) + amp * probe.V(q)[0], d * d / 6) for n, q, d in zip(N, *y)])
    de = x - fl(N)
    return {"V_DE_over_x0": amp, "omega_r": omega_r, "N": N, "x": x, "phi": y[0], "w": -1 - CubicSpline(N, de)(N, 1) / (3 * de)}


SETS = {
    "v4_weak": dict(omega_m=0.31, h=0.677, c_de=1.3, xs=1e-3, delta0=1.0),
    "pd_dovekie_d1": dict(omega_m=0.3130337252243024, h=0.6733811628737679, c_de=1.4111471113727085, xs=1.3127801571261422, delta0=1.0),
    "pd_d1": dict(omega_m=0.3408700635960102, h=0.6464869027128806, c_de=1.6955467109467766, xs=2.282065195513692, delta0=1.0),
    "pd_dovekie_d03": dict(omega_m=0.3127401165714103, h=0.6744109380116616, c_de=1.8097731542446358, xs=2.0009354876992385, delta0=0.3),
}

MAIN = tuple(SETS)  # the four sets of declared.json


def _add_v8_fits():
    """All ten strong-screening best fits of V8, named data_d1 or data_d03."""
    import json
    f = json.load(open("/home/user/infosave2007/cuscuton-cycles/verification/data/v8_likelihood_fits.json"))
    for r in f["fits"]:
        if r["model"] == "strong_screening":
            name = r["data"].replace("planck_desi", "pd") + ("_d1" if r["delta0"] == 1.0 else "_d03")
            SETS.setdefault(name, dict(omega_m=r["omega_m"], h=r["h"], c_de=r["c_de"], xs=r["x_s_over_x0"], delta0=r["delta0"]))


_add_v8_fits()


def calibrate(name: str, fit_P: bool = False, phi_b: float = 0.0, **kw) -> tuple[Model, dict]:
    """Fit m (or P if fit_P) to the freeze point, B to Omega_m/Omega_r^(3/4), V_DE to H0."""
    d = SETS[name]
    p = Params(c_de=d["c_de"], delta0=d["delta0"], **kw)
    x0 = x0_of(d["h"], p.E_b)
    p = replace(p, x_s=d["xs"] * x0, V_DE=1e-3 * x0 / math.exp(3))

    def freeze(q):
        return Model(q).cycle(phi_b, q.chi0, stop_H=1e-49 if q.E_b < 1e17 else 1e-50)
    # The freeze point does not depend on V_DE or B.
    if fit_P:
        P = p.P
        for _ in range(8):
            q = replace(p, P=P)
            r = freeze(q)
            new = r["phi_freeze"] * 40 / PHI_FREEZE_40
            if abs(new - P) < 1e-9:
                break
            P = new
        p = replace(p, P=P)
    else:
        l0, l1 = math.log(p.m), math.log(p.m) + 0.1
        f0 = freeze(p)["phi_freeze"] - PHI_FREEZE_40
        for _ in range(40):
            f1 = freeze(replace(p, m=math.exp(l1)))["phi_freeze"] - PHI_FREEZE_40
            if abs(f1) < 1e-9 or l1 == l0:
                break
            slope = (f1 - f0) / (l1 - l0)
            l0, f0, l1 = l1, f1, l1 - max(-0.7, min(0.7, f1 / slope))
        assert abs(f1) < 1e-7, "freeze point not reached"
        p = replace(p, m=math.exp(l1))
    late = late_universe(d["omega_m"], d["h"], d["c_de"], d["xs"], d["delta0"], p.P)
    p = replace(p, V_DE=late["V_DE_over_x0"] * x0)
    H0 = math.sqrt(x0 * (1 - x0) / 3)
    target = d["omega_m"] / late["omega_r"]**0.75 * x0**0.25
    for _ in range(4):
        r = Model(p).cycle(phi_b, p.chi0, stop_H=1e-49)
        p = replace(p, B=p.B * target / (r["M"] / r["R"]**0.75))
    return Model(p), {"x0": x0, "H0": H0, "late": late, "set": d}
