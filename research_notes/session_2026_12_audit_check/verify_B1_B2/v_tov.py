#!/usr/bin/env python3
"""Verifier's own TOV code: one or two fluids coupled only by gravity,
l=2 tidal deformability (Riccati form in the logarithmic variable), slow-rotation moment of inertia.
No repo imports, no checker imports.  Units: km, pressures in MeV/fm^3 converted by KAPPA.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator, CubicSpline

G_SI, C_SI = 6.67430e-11, 2.99792458e8
KAPPA = G_SI / C_SI ** 4 * 1.602176634e32 * 1.0e6      # MeV/fm^3 -> km^-2
MSUN_KM = 1.32712440018e20 / C_SI ** 2 / 1.0e3            # GM_sun/c^2 in km = 1.476625
HC = 197.3269804


class TabEOS:
    """eps(P) from a table, monotone log-log interpolation; power-law continuation below the table."""

    def __init__(self, P, E, kind="pchip"):
        P, E = np.asarray(P, float), np.asarray(E, float)
        o = np.argsort(P)
        P, E = P[o], E[o]
        keep = np.concatenate([[True], np.diff(P) > 0])
        P, E = P[keep], E[keep]
        self.lp, self.le = np.log(P), np.log(E)
        self.f = PchipInterpolator(self.lp, self.le) if kind == "pchip" else CubicSpline(self.lp, self.le)
        self.df = self.f.derivative()
        self.pmin, self.pmax = P[0], P[-1]
        self.s0 = float(self.df(self.lp[0]))

    def eps(self, P):
        if P <= 0:
            return 0.0
        l = math.log(P)
        if l < self.lp[0]:
            return math.exp(self.le[0] + self.s0 * (l - self.lp[0]))
        return math.exp(float(self.f(l)))

    def dedp(self, P):
        l = math.log(P)
        if l < self.lp[0]:
            return self.s0 * self.eps(P) / P
        return float(self.df(l)) * self.eps(P) / P


class DarkEOS:
    """Free Fermi gas (spin 1/2, mass m) + vector repulsion G n^2 / 2.  Analytic, parametrised by k_F."""

    def __init__(self, G_GeV2, m=938.5):
        self.G = G_GeV2 * 1e-6 * HC ** 3    # MeV fm^3
        self.m = m
        k = np.concatenate([np.geomspace(1e-2, 1.0, 200, endpoint=False), np.geomspace(1.0, 4000.0, 4000)])
        P, E, D, N = self._of_k(k)
        self.lp = np.log(P)
        self.k_of_lp = CubicSpline(self.lp, np.log(k))
        self.pmax = P[-1]

    def _of_k(self, k):
        m = self.m
        n = k ** 3 / (3 * math.pi ** 2 * HC ** 3)
        ef = np.sqrt(k * k + m * m)
        ek = (k * ef * (2 * k * k + m * m) - m ** 4 * np.arcsinh(k / m)) / (8 * math.pi ** 2 * HC ** 3)
        # pressure: n*ef - ek is numerically poor at small k; use series below k/m < 0.02
        x = k / m
        pk = np.where(x < 0.02, m ** 4 * x ** 5 / (15 * math.pi ** 2 * HC ** 3) * (1 - 5 * x * x / 14 + 5 * x ** 4 / 24),
                      n * ef - ek)
        rep = 0.5 * self.G * n * n
        dedn = ef + self.G * n
        dpdn = k * k / (3 * ef) + self.G * n
        return pk + rep, ek + rep, dedn / dpdn, n

    def _k(self, P):
        return math.exp(float(self.k_of_lp(math.log(P))))

    def eps(self, P):
        if P <= 0:
            return 0.0
        return float(self._of_k(np.array([self._k(P)]))[1][0])

    def dedp(self, P):
        return float(self._of_k(np.array([self._k(P)]))[2][0])

    def mu(self, P):
        k = self._k(P)
        n = k ** 3 / (3 * math.pi ** 2 * HC ** 3)
        return math.sqrt(k * k + self.m ** 2) + self.G * n

    def P_of_mu(self, mu):
        from scipy.optimize import brentq
        if mu <= self.m:
            return 0.0
        f = lambda lk: math.sqrt(math.exp(2 * lk) + self.m ** 2) + self.G * math.exp(3 * lk) / (3 * math.pi ** 2 * HC ** 3) - mu
        lk = brentq(f, math.log(1e-6), math.log(4000.0), xtol=1e-14)
        return float(self._of_k(np.array([math.exp(lk)]))[0][0])


def star(eos_list, pc_list, pstop=1e-11, tidal=True, rotation=False, rtol=1e-10, rmax=400.0, match_extra_km=0.0):
    """Integrate 1 or 2 fluids.  Returns dict with M (Msun), radii per fluid, masses per fluid, Lambda, I."""
    nf = len(eos_list)
    alive = [pc > pstop for pc in pc_list]
    r0 = 1e-4
    e0 = [eos_list[i].eps(pc_list[i]) if alive[i] else 0.0 for i in range(nf)]
    # state: P_i (nf), m_i (nf), y, nu, wbar, kap
    y0 = list(pc_list) + [4 * math.pi / 3 * e * KAPPA * r0 ** 3 for e in e0] + [2.0, 0.0, 1.0, 0.0]
    radii = [0.0] * nf
    state = np.array(y0, float)
    r = r0

    def rhs(r, s):
        P = [max(s[i], 0.0) if alive[i] else 0.0 for i in range(nf)]
        E = [eos_list[i].eps(P[i]) if alive[i] and P[i] > 0 else 0.0 for i in range(nf)]
        m = sum(s[nf:2 * nf])
        et, pt = sum(E) * KAPPA, sum(P) * KAPPA
        fac = (m + 4 * math.pi * r ** 3 * pt) / (r * (r - 2 * m))
        out = []
        for i in range(nf):
            out.append(-(E[i] + P[i]) * fac if alive[i] else 0.0)
        for i in range(nf):
            out.append(4 * math.pi * r * r * E[i] * KAPPA)
        y = s[2 * nf]
        el = 1.0 / (1 - 2 * m / r)
        cs = sum((E[i] + P[i]) * eos_list[i].dedp(P[i]) for i in range(nf) if alive[i] and P[i] > 0) * KAPPA
        F = (1 - 4 * math.pi * r * r * (et - pt)) * el
        Q = (4 * math.pi * (5 * et + 9 * pt + cs) - 6 / (r * r)) * el - 4 * fac * fac
        out.append(-(y * y + y * F + r * r * Q) / r)
        out.append(2 * fac)                                  # d nu / dr
        nu, wb, kap = s[2 * nf + 1], s[2 * nf + 2], s[2 * nf + 3]
        j = math.exp(-nu / 2) * math.sqrt(1 - 2 * m / r)
        out.append(kap / (r ** 4 * j))
        out.append(16 * math.pi * r ** 4 * (et + pt) * j * wb / (1 - 2 * m / r))
        return out

    while any(alive):
        evs = []
        for i in range(nf):
            if alive[i]:
                def ev(r, s, i=i):
                    return s[i] - pstop
                ev.terminal, ev.direction = True, -1
                evs.append((i, ev))
        sol = solve_ivp(rhs, (r, rmax), state, method="DOP853", rtol=rtol, atol=1e-14 * np.maximum(1.0, np.abs(state)) + 1e-18,
                        events=[e for _, e in evs], max_step=0.05 if r < 1 else 0.5)
        r = sol.t[-1]
        state = sol.y[:, -1].copy()
        fired = [evs[k][0] for k in range(len(evs)) if len(sol.t_events[k])]
        if not fired:
            raise RuntimeError("no surface found before rmax")
        for i in fired:
            alive[i] = False
            radii[i] = r
            state[i] = 0.0
    if match_extra_km > 0:
        sol = solve_ivp(rhs, (r, r + match_extra_km), state, method="DOP853", rtol=rtol, atol=1e-16)
        r = sol.t[-1]
        state = sol.y[:, -1].copy()
    masses = state[nf:2 * nf]
    M = float(sum(masses))
    R = r
    C = M / R
    y = state[2 * nf]
    k2 = (8 / 5) * C ** 5 * (1 - 2 * C) ** 2 * (2 + 2 * C * (y - 1) - y) / (
        2 * C * (6 - 3 * y + 3 * C * (5 * y - 8))
        + 4 * C ** 3 * (13 - 11 * y + C * (3 * y - 2) + 2 * C * C * (1 + y))
        + 3 * (1 - 2 * C) ** 2 * (2 - y + 2 * C * (y - 1)) * math.log(1 - 2 * C))
    nu, wb, kap = state[2 * nf + 1:2 * nf + 4]
    j = math.exp(-nu / 2) * math.sqrt(1 - 2 * M / R)
    J = kap / (6 * j)
    Om = wb + 2 * J / R ** 3
    I = J / Om
    return dict(M=M / MSUN_KM, M_km=M, R_out=R, radii=radii, masses=[float(x) / MSUN_KM for x in masses], C=C, yR=float(y), k2=k2,
                Lambda=(2 / 3) * k2 / C ** 5, I_km3=I, Ibar=I / M ** 3)
