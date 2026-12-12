#!/usr/bin/env python3
"""Independent two-fluid TOV + l=2 tidal solver (audit check, block B2).

Two perfect fluids, coupled only by gravity.
  visible: repo EOS table exported by export_visible_eos.py (only the table is reused)
  dark   : free Fermi gas (mass m_chi, g=2) + vector repulsion  eps = eps_kin + G_D n^2/2,
           P = P_kin + G_D n^2/2   (coded here from scratch, analytic)
Differences from the repo solver (f51):
  - tidal part integrates the LINEAR second-order equation for H(r) (Hinderer 2008, eq. 15)
    instead of the Riccati equation for y;
  - DOP853 with rtol 1e-10, staged integration with an event at each fluid surface;
  - dark EOS evaluated analytically through a k_F(P) inversion, cubic interpolation;
  - optional continuation into vacuum to test that Lambda does not depend on the matching radius.
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.optimize import brentq

HBARC = 197.3269804
G_SI, C_SI = 6.67430e-11, 2.99792458e8
K = G_SI / C_SI**4 * 1.602176634e32 * 1.0e6      # MeV/fm^3 -> km^-2
MSUN_KM = 1.32712440018e20 / C_SI**2 / 1.0e3       # GM_sun/c^2 in km

HERE = Path(__file__).resolve().parent


class VisibleEOS:
    def __init__(self, path=HERE / "visible_eos_table.txt", own_derivative=False):
        a = np.loadtxt(path)
        P, E, D, N = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        _, idx = np.unique(P, return_index=True)
        P, E, D, N = P[idx], E[idx], D[idx], N[idx]
        self.pmin, self.pmax = float(P[0]), float(P[-1])
        self.lp = np.log(P)
        self._e = PchipInterpolator(self.lp, np.log(E))
        self._d = PchipInterpolator(self.lp, np.log(D))
        self._de = self._e.derivative()
        self.own = own_derivative
        self.P, self.E, self.N = P, E, N

    def __call__(self, p):
        if p <= self.pmin:
            return 0.0, 0.0
        lp = math.log(min(p, self.pmax))
        e = math.exp(float(self._e(lp)))
        if self.own:
            d = float(self._de(lp)) * e / p
        else:
            d = math.exp(float(self._d(lp)))
        return e, d


class DarkEOS:
    """eps(P), deps/dP for a degenerate Fermi gas with eps_int = G n^2 / 2."""

    def __init__(self, G_gev_inv2=3000.0, m_chi=938.5, n_tab=6000):
        self.m = m_chi
        self.G = G_gev_inv2 * 1.0e-6 * HBARC**3      # MeV fm^3
        kf = np.geomspace(1.0e-3, 4000.0, n_tab)
        p = np.array([self._pe(k)[0] for k in kf])
        self._kf_of_lp = CubicSpline(np.log(p), np.log(kf))
        self.pmin, self.pmax = float(p[0]), float(p[-1])

    def _pe(self, kf):
        m = self.m
        n = kf**3 / (3.0 * math.pi**2 * HBARC**3)
        x = kf / m
        if x < 0.02:   # series to avoid cancellation
            pk = m**4 / (24 * math.pi**2 * HBARC**3) * (8.0 / 5.0 * x**5 - 4.0 / 7.0 * x**7 + 1.0 / 3.0 * x**9)
            ek = m * n + m**4 / (8 * math.pi**2 * HBARC**3) * (4.0 / 5.0 * x**5 - 1.0 / 7.0 * x**7)
        else:
            s = math.sqrt(1 + x * x)
            ek = m**4 / (8 * math.pi**2 * HBARC**3) * (x * s * (1 + 2 * x * x) - math.asinh(x))
            pk = m**4 / (24 * math.pi**2 * HBARC**3) * (x * s * (2 * x * x - 3) + 3 * math.asinh(x))
        rep = 0.5 * self.G * n * n
        return pk + rep, ek + rep, n

    def __call__(self, p):
        if p <= self.pmin:
            return 0.0, 0.0
        kf = math.exp(float(self._kf_of_lp(math.log(min(p, self.pmax)))))
        # one Newton polish on P(kf)=p
        pp, e, n = self._pe(kf)
        ef = math.sqrt(kf * kf + self.m**2)
        dpdn = kf * kf / (3 * ef) + self.G * n
        dndk = kf * kf / (math.pi**2 * HBARC**3)
        kf -= (pp - p) / (dpdn * dndk)
        pp, e, n = self._pe(kf)
        ef = math.sqrt(kf * kf + self.m**2)
        dedn = ef + self.G * n
        dpdn = kf * kf / (3 * ef) + self.G * n
        return e, dedn / dpdn

    def mu(self, p):
        if p <= self.pmin:
            return self.m
        e, _ = self(p)
        kf = math.exp(float(self._kf_of_lp(math.log(min(p, self.pmax)))))
        n = kf**3 / (3.0 * math.pi**2 * HBARC**3)
        return (e + p) / n


def solve_star(vis, dark, pcv, pcd, psurf_v=None, psurf_d=1.0e-12, tidal=True, vacuum_extra_km=0.0,
               rtol=1.0e-10, rmax=400.0):
    """Returns dict with M, Mv, Md, Rv, Rd, Rout, Lambda, k2, y(Rout) and (optionally) Lambda matched at Rout+extra."""
    psurf_v = vis.pmin * 1.0001 if psurf_v is None else psurf_v
    r0 = 1.0e-4
    ev0 = vis(pcv)[0] if pcv > 0 else 0.0
    ed0 = dark(pcd)[0] if pcd > 0 else 0.0
    m0 = 4 * math.pi / 3 * r0**3 * K
    # state: pv, pd, mv, md, H, beta  (pressures in MeV/fm^3, masses in km)
    y0 = [pcv, pcd, m0 * ev0, m0 * ed0, r0 * r0, 2 * r0]
    on = [pcv > psurf_v, pcd > psurf_d]

    def rhs(r, y):
        pv = y[0] if on[0] else 0.0
        pd = y[1] if on[1] else 0.0
        ev, dv = vis(pv) if (on[0] and pv > 0) else (0.0, 0.0)
        ed, dd = dark(pd) if (on[1] and pd > 0) else (0.0, 0.0)
        m = y[2] + y[3]
        e_km, p_km = (ev + ed) * K, (pv + pd) * K
        g = (m + 4 * math.pi * r**3 * p_km) / (r * (r - 2 * m))      # = nu'/2
        dpv = -(ev + pv) * g if on[0] else 0.0
        dpd = -(ed + pd) * g if on[1] else 0.0
        dmv = 4 * math.pi * r * r * ev * K
        dmd = 4 * math.pi * r * r * ed * K
        el = 1.0 / (1.0 - 2.0 * m / r)
        H, b = y[4], y[5]
        cs_term = ((ev + pv) * dv + (ed + pd) * dd) * K
        dH = b
        db = -b * (2.0 / r + el * (2.0 * m / r**2 + 4 * math.pi * r * (p_km - e_km))) \
             - H * (-6.0 * el / r**2 + 4 * math.pi * el * (5 * e_km + 9 * p_km + cs_term) - 4 * g * g)
        return [dpv, dpd, dmv, dmd, dH, db]

    def ev_v(r, y):
        return y[0] - psurf_v
    def ev_d(r, y):
        return y[1] - psurf_d
    for f in (ev_v, ev_d):
        f.terminal, f.direction = True, -1

    r, y = r0, np.array(y0, float)
    Rv = 0.0 if not on[0] else None
    Rd = 0.0 if not on[1] else None
    first_surface_state = None
    while on[0] or on[1]:
        events = [f for f, o in ((ev_v, on[0]), (ev_d, on[1])) if o]
        sol = solve_ivp(rhs, (r, rmax), y, method="DOP853", rtol=rtol, atol=1e-30, events=events, max_step=0.25)
        r, y = float(sol.t[-1]), sol.y[:, -1].copy()
        if sol.status != 1:
            raise RuntimeError("no surface found before rmax")
        if first_surface_state is None:
            first_surface_state = (r, y.copy())
        k = 0
        if on[0]:
            if len(sol.t_events[k]):
                Rv, on[0] = r, False
                y[0] = 0.0
            k += 1
        if on[1]:
            if len(sol.t_events[k]):
                Rd, on[1] = r, False
                y[1] = 0.0

    def lam_from(rm, ym):
        m = ym[2] + ym[3]
        C = m / rm
        yy = rm * ym[5] / ym[4]
        k2 = (8.0 / 5.0) * C**5 * (1 - 2 * C)**2 * (2 + 2 * C * (yy - 1) - yy) / (
            2 * C * (6 - 3 * yy + 3 * C * (5 * yy - 8))
            + 4 * C**3 * (13 - 11 * yy + C * (3 * yy - 2) + 2 * C * C * (1 + yy))
            + 3 * (1 - 2 * C)**2 * (2 - yy + 2 * C * (yy - 1)) * math.log(1 - 2 * C))
        return (2.0 / 3.0) * k2 / C**5, k2, yy, C

    Rout = max(Rv, Rd)
    lam, k2, yR, C = lam_from(Rout, y)
    out = dict(M=(y[2] + y[3]) / MSUN_KM, Mv=y[2] / MSUN_KM, Md=y[3] / MSUN_KM, f=y[3] / (y[2] + y[3]),
               Rv=Rv, Rd=Rd, Rout=Rout, Lambda=lam, k2=k2, yR=yR, C=C)
    if first_surface_state is not None:
        # diagnostic only: formula applied at the INNER fluid's surface with the mass enclosed there (wrong for a halo/core star)
        out["Lambda_if_matched_at_inner_surface"] = lam_from(*first_surface_state)[0]
        out["M_inside_inner_surface"] = (first_surface_state[1][2] + first_surface_state[1][3]) / MSUN_KM
    if vacuum_extra_km > 0:
        sol = solve_ivp(rhs, (r, r + vacuum_extra_km), y, method="DOP853", rtol=rtol, atol=1e-30)
        out["Lambda_matched_further_out"] = lam_from(float(sol.t[-1]), sol.y[:, -1])[0]
    return out


def find_pcd_for_f(vis, dark, pcv, f_target, lo=1e-6, hi=3000.0, **kw):
    if f_target <= 0:
        return 0.0
    fn = lambda lp: solve_star(vis, dark, pcv, math.exp(lp), tidal=False, **kw)["f"] - f_target
    return math.exp(brentq(fn, math.log(lo), math.log(hi), xtol=1e-7))


def star_at(vis, dark, M_target, f_target, pcv_lo=10.0, pcv_hi=400.0, **kw):
    def g(lpcv):
        pcv = math.exp(lpcv)
        pcd = find_pcd_for_f(vis, dark, pcv, f_target, **kw)
        return solve_star(vis, dark, pcv, pcd, **kw)["M"] - M_target
    lpcv = brentq(g, math.log(pcv_lo), math.log(pcv_hi), xtol=1e-7)
    pcv = math.exp(lpcv)
    pcd = find_pcd_for_f(vis, dark, pcv, f_target, **kw)
    s = solve_star(vis, dark, pcv, pcd, vacuum_extra_km=20.0, **kw)
    s.update(pcv=pcv, pcd=pcd)
    return s


def mmax_branch(vis, dark, f_target, pcv_grid=None, **kw):
    pcv_grid = np.geomspace(8.0, 660.0, 26) if pcv_grid is None else pcv_grid
    pts = []
    for pcv in pcv_grid:
        try:
            pcd = find_pcd_for_f(vis, dark, float(pcv), f_target, **kw)
        except ValueError:
            continue
        s = solve_star(vis, dark, float(pcv), pcd, **kw)
        pts.append((s["M"], s["Rv"], s["Rd"], float(pcv)))
    return pts
