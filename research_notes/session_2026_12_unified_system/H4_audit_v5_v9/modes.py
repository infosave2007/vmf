"""Tensor and chi modes on the own background (interpolated dense output, phi clock)."""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from pert import *


class Track:
    """Turnaround, contraction and bounce of one cycle followed by the bounce and kination of the next. a=1 at the bounce."""
    def __init__(self, m, phi_b):
        self.m = m
        segs, (_, f_end, y_end) = m.cycle(phi_b)
        self.f_b, self.N_b = f_end, y_end[3]
        shift = f_end - phi_b
        self.parts = [(st, s, 0.0, self.N_b) for st, s in segs[3:]] + [(st, s, shift, 0.0) for st, s in segs[:2]]
        self.segs = segs
    def point(self, i, f):
        st, s, sh, N = self.parts[i]
        b = self.m.point(st, f - sh, s.sol(f - sh))
        b["N"] -= N
        return b
    def ranges(self):
        return [(s.t[0] + sh, s.t[-1] + sh) for _, s, sh, _ in self.parts]


def graviton(tr, k, d0=30.0, d1=60.0, rtol=1e-10):
    """|beta|^2 per polarization; second-order adiabatic vacuum at both ends."""
    def aH(i, f):
        b = tr.point(i, f); return math.exp(b["N"]) * b["H"], b
    def om(i, f):
        b = tr.point(i, f); a = math.exp(b["N"])
        return math.sqrt(k * k - a * a * (2 * b["H"]**2 + b["Hd"])), a, b
    R = tr.ranges()
    # start: last phi in contraction with k > d0 sqrt(|a''/a|+(aH)^2)
    def size(i, f):
        b = tr.point(i, f); a = math.exp(b["N"])
        return a * math.sqrt(b["H"]**2 + abs(2 * b["H"]**2 + b["Hd"]))
    start = None
    for i in (0, 1, 2):
        for f in np.linspace(*R[i], 400):
            if size(i, f) > k / d0: break
            start = (i, f)
        else: continue
        break
    if start is None: raise ValueError(f"no vacuum region for k={k}")
    i0, f0 = start
    w, a, b = om(i0, f0)
    h = 1e-5
    wp = (om(i0, f0 + h)[0] - om(i0, f0 - h)[0]) / (2 * h) * b["v"] * a if R[i0][0] + h < f0 < R[i0][1] - h else 0.0
    mu = 1 / math.sqrt(2 * w)
    y = np.array([mu, 0.0, -wp / (2 * w) * mu / k, -w * mu / k])
    for i in range(i0, len(R)):
        lo, hi = (f0 if i == i0 else R[i][0]), R[i][1]
        def f(c, s):
            b = tr.point(i, c); a = math.exp(b["N"]); j = 1 / (b["v"] * a)
            q = (a * a * (2 * b["H"]**2 + b["Hd"]) - k * k) / k
            return [k * s[2] * j, k * s[3] * j, q * s[0] * j, q * s[1] * j]
        evs = None
        if i >= 3:
            def ev(c, s):
                return size(i, c) - k / d1
            ev.terminal, ev.direction = True, -1; evs = ev
            if size(i, lo) < k / d1 and i > 3: break
        sol = solve_ivp(f, (lo, hi), y, method="DOP853", rtol=rtol, atol=1e-12 * mu, events=evs)
        y = sol.y[:, -1]
        if evs and sol.status == 1:
            i1, f1 = i, sol.t[-1]; break
        i1, f1 = i, hi
    w, a, b = om(i1, f1)
    wron = 2 * k * (y[1] * y[2] - y[0] * y[3])
    n = (k * k * (y[2]**2 + y[3]**2) + w * w * (y[0]**2 + y[1]**2)) / (2 * w) - 0.5
    return n, abs(wron - 1), k / size(i1, f1)


def kin_factor(f, p, WELL=550.0, FLOOR=130.0):
    """b(phi) and b'(phi) before the bounce, b=0 after it: exp(2b)=|V_trough|^p, floor as in V7 (n=16)."""
    g = f % PER
    if g <= 31.0:
        return (0.0, 0.0) if g < 24 else (math.nan, math.nan)
    w = math.pi / PER
    L, L1 = p * WELL * math.sin(w * g)**2, p * WELL * w * math.sin(2 * w * g)
    r = (L / FLOOR)**16; s = (1 + r)**(-1 / 16)
    return -L * s, -L1 * s / (1 + r)


def chi_power(tr, k, p, depth=300.0):
    """hbar k^3|chi|^2/2pi^2 at the bounce; Riccati variable w=chidot/chi."""
    R = tr.ranges(); start = None
    for i in (0, 1, 2):
        for f in np.linspace(*R[i], 1500):
            b = tr.point(i, f); beta, bp = kin_factor(f, p)
            if k * math.exp(-b["N"]) < depth * (abs(bp * b["v"]) + abs(b["H"])): break
            start = (i, f, b, beta, bp)
        else: continue
        break
    if start is None: raise ValueError("vacuum region not found")
    i0, f0, b, beta, bp = start
    s = b["v"]
    y = np.array([-beta - b["N"] - 0.5 * math.log(2 * k), (-b["H"] - bp * b["v"]) / s, -k * math.exp(-b["N"]) / s])
    for i in range(i0, 3):
        def f(c, q):
            b = tr.point(i, c); v = b["v"]; w = complex(q[1], q[2])
            lv = (-3 * b["H"] * v - b["V1"] - b["Fr"] - b["Fm"]) / v**2
            dw = -w * w - (3 * b["H"] / v + 2 * kin_factor(c, p)[1] + lv) * w - (k * math.exp(-b["N"]) / v)**2
            return [w.real, dw.real, dw.imag]
        sol = solve_ivp(f, (f0 if i == i0 else R[i][0], R[i][1]), y, method="DOP853", rtol=1e-9, atol=1e-11)
        y = sol.y[:, -1]
    return HBAR * k**3 / (2 * math.pi**2) * math.exp(2 * y[0])
