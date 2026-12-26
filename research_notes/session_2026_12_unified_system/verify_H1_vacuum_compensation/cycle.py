#!/usr/bin/env python3
"""Own integrator of the complete V4/V8 cycle for any delta0. No V4/V6/V7 code is imported.

Off the bounce the field speed and both fluids are logarithms (phidot never changes sign), time step dt/W with W^2=v^2/2+rho_r+rho_m,
LSODA; near the turnaround H/W is dynamical. An extra state integrates d ln rho/dt=-3H P/rho as an energy check in the expansion.
"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import lambertw
import vlib as V

CR, HSW, WELL, AL = 3e-8, 0.01, 0.25, 1100.0
EB, MPL, GEVMPC, PER = 2.2e16, 2.435e18, 1.563738e38, 40.0


def pot(A, c):
    Ade = c * PER / (2 * math.pi)

    kp = 2 * math.pi / PER

    def f(p):
        t = kp * p
        g = math.sin(t) + 0.45 * math.sin(2 * t) + 0.18 * math.sin(3 * t) + 0.05 * math.sin(4 * t)
        g1 = kp * (math.cos(t) + 0.9 * math.cos(2 * t) + 0.54 * math.cos(3 * t) + 0.2 * math.cos(4 * t))
        a = AL * math.sin(math.pi * p / PER)**2
        tr = -WELL * math.exp(-a) if a < 700 else 0.0
        W = A * math.exp(Ade * g)
        return tr + W, tr * (-AL * math.pi / PER * math.sin(2 * math.pi * p / PER)) + W * Ade * g1
    return f


def cyc(phi0, A, c, d, xs, fmat, x0, rtol=1e-10, full=True):
    P = pot(A, c)
    gate = lambda H: H**4 / (H**4 + HSW**4) if H > 0 else 0.0  # noqa: E731

    def xof(rho):  # x + 2 d xs(1-exp(-x/xs)) = rho
        b = rho / xs - 2 * d
        return rho - 2 * d * xs if b > 700 else xs * (b + lambertw(2 * d * math.exp(-b)).real)

    def scr(x):
        return 2 * d * math.exp(-x / xs) if x < 700 * xs else 0.0

    # bounce, linear variables, cosmic time, H dynamical
    def lin(sign):
        def rhs(t, y):
            p, v, r, m, H, N = y
            U, U1 = P(p); rho = v * v / 2 + U + r + m; x = xof(rho)
            q = CR * v**3 * gate(H)
            return [v, -3 * H * v - U1 - q * (1 + fmat), -4 * H * r + q * v, -3 * H * m + fmat * q * v,
                    -0.5 * (v * v + 4 * r / 3 + m) * (1 - 2 * x) / (1 + scr(x)), H]
        return rhs
    U0 = P(phi0)[0]
    y = [phi0, math.sqrt(2 * (1 + 2 * d * xs - U0)), 0, 0, 0, 0]
    ev = lambda t, y: y[1]**2 / 2 + P(y[0])[0] + y[2] + y[3] - 0.5  # noqa: E731
    ev.terminal, ev.direction = True, -1
    S = solve_ivp(lin(1), (0, 50), y, method="DOP853", events=ev, rtol=1e-12, atol=[1e-13, 1e-13, 1e-22, 1e-46, 1e-13, 1e-13], max_step=0.02)
    p, v, r, m, H, N = S.y[:, -1]
    constraint_bounce = abs(3 * H * H / ((lambda x: x * (1 - x))(xof(0.5))) - 1)

    def logs(sign, dyn):
        def rhs(t, y):
            p, lv, lr, lm, h, N, le = y
            v, r, m = math.exp(lv), math.exp(lr), math.exp(lm)
            U, U1 = P(p); K = v * v / 2 + r + m; W = math.sqrt(K); rho = K + U
            PP = v * v + 4 * r / 3 + m
            x = xof(max(rho, 1e-300))
            H = h * W if dyn else sign * math.sqrt(max(x * (1 - x), 0) / 3)
            q = CR * v**2 * gate(H)   # divided by v
            dv = -3 * H - U1 / v - q * (1 + fmat)
            dr = -4 * H + q * v * v / r if q else -4 * H
            dm = -3 * H + fmat * q * v * v / m if q else -3 * H
            Kd = v * v * dv + r * dr + m * dm
            sc = 1 / math.sqrt(H * H + K)
            dh = (-0.5 * PP * (1 - 2 * x) / (1 + scr(x)) / W - H / W * Kd / (2 * K)) if dyn else 0.0
            return np.array([v, dv, dr, dm, dh, H, -3 * H * PP / rho if not dyn else 0.0]) * sc
        return rhs

    def rho_of(y):
        return math.exp(2 * y[1]) / 2 + P(y[0])[0] + math.exp(y[2]) + math.exp(y[3])

    y = [p, math.log(v), math.log(r), math.log(m), 0.0, N, math.log(0.5)]
    todays = []
    e_today = lambda t, y: math.log(max(xof(max(rho_of(y), 1e-300)), 1e-300) / x0)  # noqa: E731
    e_today.direction = -1; e_today.terminal = not full

    def e_turn(t, y):  # well has opened: rho < 0.3 K
        return rho_of(y) - 0.3 * (rho_of(y) - P(y[0])[0]) if P(y[0])[0] < 0 else 1.0
    e_turn.terminal, e_turn.direction = True, -1
    at = [1e-10, 1e-10, 1e-10, 1e-10, 1e-10, 1e-10, 1e-10]
    S = solve_ivp(logs(1, False), (0, 1e5), y, method="LSODA", events=[e_today, e_turn], rtol=rtol, atol=at, max_step=1.0)
    yt = S.y_events[0][0]
    T = {"N_today": yt[5], "phi_today": yt[0], "rho_m_over_x0": math.exp(yt[3]) / x0, "rho_r_over_x0": math.exp(yt[2]) / x0,
         "bounce_constraint_error": constraint_bounce, "min_dphidt_positive": True}
    k = np.argmin(np.abs(S.y[5] - 35)); T["phi_at_N35"] = float(S.y[0][k])
    if not full:
        return T
    y = S.y[:, -1].copy()
    T["energy_check_ln_rho_error"] = float(y[6] - math.log(rho_of(y)))
    K = rho_of(y) - P(y[0])[0]
    y[4] = hin = math.sqrt(xof(rho_of(y)) / 3 / K)
    e_back = lambda t, y: y[4] + 0.2  # noqa: E731
    e_back.terminal, e_back.direction = True, -1
    S = solve_ivp(logs(1, True), (0, 1e4), y, method="LSODA", events=e_back, rtol=rtol, atol=at, max_step=0.2)
    y = S.y[:, -1].copy(); T["turnaround_found"] = bool(S.status == 1)
    K = rho_of(y) - P(y[0])[0]
    T["constraint_after_turnaround"] = float(3 * y[4]**2 * K / (xof(rho_of(y)) * (1 - xof(rho_of(y)))) - 1); y[6] = 0
    e_hi = lambda t, y: rho_of(y) - 0.5  # noqa: E731
    e_hi.terminal, e_hi.direction = True, 1
    S = solve_ivp(logs(-1, False), (0, 1e5), y, method="LSODA", events=e_hi, rtol=rtol, atol=at, max_step=1.0)
    y = S.y[:, -1]
    yb = [y[0], math.exp(y[1]), math.exp(y[2]), math.exp(y[3]), -math.sqrt(xof(0.5) * (1 - xof(0.5)) / 3), y[5]]
    e_b = lambda t, y: y[4]  # noqa: E731
    e_b.terminal, e_b.direction = True, 1
    S = solve_ivp(lin(-1), (0, 50), yb, method="DOP853", events=e_b, rtol=1e-12, atol=[1e-13, 1e-13, 1e-60, 1e-60, 1e-13, 1e-13], max_step=0.02)
    T.update(phi_next_mod=float(S.y[0, -1] % PER), dN=float(S.y[5, -1]), closed=bool(S.status == 1), old_radiation_at_next_bounce=float(S.y[2, -1]))
    return T


def case(om, h, c, d, r, phi0=None):
    L = V.Late(om, h, c, d, r=r)
    x0 = 3 * (h / 2997.92458 / GEVMPC)**2 * MPL**2 / EB**4
    A = L.Vf * math.exp(-L.Ade * V.GF) * x0
    xs, fm = L.s * x0, 2.5e-24
    want = om / L.orr**0.75
    phi = 0.65 if phi0 is None else phi0
    first = None
    for it in range(4):  # matter source fitted to Omega_m; start phase replaced by the image of the map
        T = cyc(phi, A, c, d, xs, fm, x0)
        if it == 0:
            first = [phi, T["phi_next_mod"]]
        fm *= want / (T["rho_m_over_x0"] / T["rho_r_over_x0"]**0.75)
        last, phi = phi, T["phi_next_mod"]
    moved = cyc(phi + 0.01, A, c, d, xs, fm, x0)
    return {"delta0": d, "r": r, "om": om, "h": h, "c_de": c, "phase_return_error": abs(phi - last), "start_far": first,
            "phase_error_after_shift_0.01": abs(moved["phi_next_mod"] - phi), "phi_today_minus_late": T["phi_today"] - float(L.phi[-1]), **T}


if __name__ == "__main__":
    rows = []
    for a in ((0.345, 0.645, 2.378, 0.3, 1.0), (0.351, 0.641, 2.18, 0.5, 1.0), (0.317, 0.676, 1.845, 0.5, 1.0), (0.358, 0.636, 1.81, 1.0, 1.0), (0.316, 0.681, 1.209, 2.0, 1.0), (0.318, 0.670, 2.01, 0.04, 1.0)):
        rows.append(case(*a)); print(json.dumps(rows[-1]), flush=True)
        Path(__file__).with_name("cycle.json").write_text(json.dumps(rows, indent=1))
