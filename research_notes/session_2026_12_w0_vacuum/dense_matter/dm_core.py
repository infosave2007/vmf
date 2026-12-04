#!/usr/bin/env python3
"""Physics core for the dense-matter W = 0 study (session_2026_12_w0_vacuum/dense_matter).

Natural units MeV (hbar = c = 1); densities in MeV^3 unless a name says _fm3.
One-component NVG action:  eps(n, y) = F_F(n, M_N y) + U(y) + V(n, y),  y = W/W0,
V = C_v n^2/(2 y^2) (Stueckelberg: m_A = q_phi W) or C_v n^2/2 (negative control, m_A = q_phi W0).
Bridge8: the two-condensate functional of verification/nvg_two_condensate_unified_audit.py.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

HC = 197.3269804
HC3 = HC ** 3
W0 = 859.0
LAM = 1.05
MN = 939.0
M_OMEGA = 782.6
Q_PHI = M_OMEGA / W0
G_S = MN / W0
G_OMEGA_ORIG = 10.12
N0_FM3 = 0.16
N0 = N0_FM3 * HC3
ME, MMU = 0.511, 105.658
PI2 = math.pi ** 2

B_QUARTIC = LAM * W0 ** 4 / 4.0
EVAC = {"quartic": None, "MS517": 517.0282 ** 4, "MS250": 250.0 ** 4}

# TOV constants of the session's producers (verification/nvg_forward_band_propagation_audit.CONST['author'])
K_CONV = 1.3234e-6      # km^-2 per MeV/fm^3
M_SUN_KM = 1.4766       # G Msun / c^2 in km


def U_of_y(y, pot):
    y = np.asarray(y, float)
    if pot == "quartic":
        return LAM * W0 ** 4 * (y * y - 1.0) ** 2 / 4.0
    E = EVAC[pot]
    ys = np.where(y > 0, y, 1.0)
    t = np.where(y > 0, ys ** 4 * (4.0 * np.log(ys) - 1.0), 0.0)
    return E * (1.0 + t)


def U0_of(pot):
    return float(U_of_y(0.0, pot))


# ----------------------------------------------------------------------------- Fermi gas (vectorised)
def fermi(n, M, g):
    """T = 0 Fermi gas of degeneracy g, density n (MeV^3), mass M >= 0. Returns k, E, eps, p, ns."""
    n = np.asarray(n, float)
    M = np.abs(np.asarray(M, float))
    k = np.cbrt(6.0 * PI2 * np.maximum(n, 0.0) / g)
    E = np.sqrt(k * k + M * M)
    Ms = np.where(M > 0, M, 1.0)
    L2 = np.where(M > 0, M * M * np.arcsinh(k / Ms), 0.0)  # M^2 asinh(k/M)
    eps = g / (16.0 * PI2) * (k * E * (2.0 * k * k + M * M) - M * M * L2)
    p = g / (48.0 * PI2) * (k * E * (2.0 * k * k - 3.0 * M * M) + 3.0 * M * M * L2)
    ns = g * M / (4.0 * PI2) * (k * E - L2)
    return k, E, eps, p, ns


def lepton_n(mu):
    mu = np.asarray(mu, float)
    ke = np.sqrt(np.maximum(mu * mu - ME * ME, 0.0))
    km = np.sqrt(np.maximum(mu * mu - MMU * MMU, 0.0))
    return (ke ** 3 + km ** 3) / (3.0 * PI2)


def lepton_eps_p(mu):
    mu = np.asarray(mu, float)
    eps = np.zeros_like(mu)
    p = np.zeros_like(mu)
    for m in (ME, MMU):
        k = np.sqrt(np.maximum(mu * mu - m * m, 0.0))
        L = m ** 4 * np.arcsinh(k / m)
        eps = eps + (k * mu * (2 * k * k + m * m) - L) / (8.0 * PI2)
        p = p + (k * mu * (2 * k * k - 3 * m * m) + 3 * L) / (24.0 * PI2)
    return eps, p


# ----------------------------------------------------------------------------- one-component action
class OneComp:
    """eps(n, y) of the one-component action; vec = 'stk' (m_A = q W) or 'nc' (m_A = q W0)."""

    def __init__(self, g_omega=G_OMEGA_ORIG, q_phi=Q_PHI, pot="quartic", vec="stk", M_N=MN):
        self.g_omega, self.q_phi, self.pot, self.vec, self.M_N = g_omega, q_phi, pot, vec, M_N
        self.Cv = g_omega ** 2 / (q_phi * W0) ** 2
        self.label = f"g{g_omega:.4g}_{pot}_{vec}"

    def vfac(self, y):
        y = np.asarray(y, float)
        if self.vec == "stk":
            with np.errstate(divide="ignore"):
                return np.where(y > 0, 1.0 / np.where(y > 0, y * y, 1.0), np.inf)
        return np.ones_like(y)

    # --- symmetric matter
    def snm(self, n, y):
        y = np.asarray(y, float)
        M = self.M_N * y
        k, E, ek, pk, ns = fermi(n, M, 4)
        f = self.vfac(y)
        with np.errstate(invalid="ignore"):
            V = 0.5 * self.Cv * n * n * f
            mu = E + self.Cv * n * f
        U = U_of_y(y, self.pot)
        eps = ek + U + V
        p = pk - U + V
        return {"eps": eps, "p": p, "mu": mu, "M": M, "ns": ns}

    # --- beta equilibrium (n p e mu; omega isoscalar so it does not enter mu_n - mu_p)
    def beta(self, n, y, iters=58):
        y = np.atleast_1d(np.asarray(y, float))
        M = self.M_N * y
        lo = np.zeros_like(y)
        hi = np.full_like(y, (3.0 * PI2 * n) ** (1.0 / 3.0) + MMU + 1.0)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            npp = np.minimum(lepton_n(mid), n)
            nn = n - npp
            _, Ep, _, _, _ = fermi(npp, M, 2)
            _, En, _, _, _ = fermi(nn, M, 2)
            f = En - Ep - mid
            lo = np.where(f > 0, mid, lo)
            hi = np.where(f > 0, hi, mid)
        mue = 0.5 * (lo + hi)
        npp = np.minimum(lepton_n(mue), n)
        nn = n - npp
        _, Ep, ep, pp, nsp = fermi(npp, M, 2)
        _, En, en, pn, nsn = fermi(nn, M, 2)
        le, lp = lepton_eps_p(mue)
        f = self.vfac(y)
        with np.errstate(invalid="ignore"):
            V = 0.5 * self.Cv * n * n * f
            mu_n = En + self.Cv * n * f
        U = U_of_y(y, self.pot)
        eps = ep + en + le + U + V
        p = pp + pn + lp - U + V
        return {"eps": eps, "p": p, "mu": mu_n, "M": M, "x_p": npp / n, "mu_e": mue}

    def eval(self, matter, n, y):
        return self.snm(n, y) if matter == "snm" else self.beta(n, y)


Y_GRID = np.unique(np.concatenate([[0.0], np.geomspace(1e-4, 0.02, 60), np.linspace(0.02, 0.98, 700),
                                   np.linspace(0.98, 1.02, 121), np.geomspace(1.02, 15.0, 400)]))


def local_minima(vals):
    """indices of interior local minima of a 1-D array (plus index 0 if it is a left-edge minimum)."""
    v = np.asarray(vals, float)
    idx = []
    if np.isfinite(v[0]) and v[0] <= v[1]:
        idx.append(0)
    inner = np.where((v[1:-1] < v[:-2]) & (v[1:-1] <= v[2:]) & np.isfinite(v[1:-1]))[0] + 1
    idx.extend(inner.tolist())
    return idx


def refine_min(fun, ygrid, i, levels=4, npts=41):
    """vectorised zoom refinement of a grid minimum (fun accepts arrays)."""
    if i == 0:
        a, b = ygrid[0], ygrid[1]
    else:
        a, b = ygrid[i - 1], ygrid[min(i + 1, len(ygrid) - 1)]
    best_y, best_f = float(ygrid[i]), float(fun(np.array([ygrid[i]]))[0])
    for _ in range(levels):
        yy = np.linspace(a, b, npts)
        ff = fun(yy)
        j = int(np.nanargmin(ff))
        if ff[j] <= best_f:
            best_y, best_f = float(yy[j]), float(ff[j])
        h = (b - a) / (npts - 1)
        a, b = max(ygrid[0], best_y - h), best_y + h
    return best_y, best_f


def scan_fixed_n(model, matter, n, ygrid=Y_GRID):
    """global minimum and all local minima of eps(n, y) over y."""
    fun = (lambda yy: model.eval(matter, n, yy)["eps"])
    e = fun(ygrid)
    mins = []
    for i in local_minima(e):
        yi, ei = refine_min(fun, ygrid, i)
        mins.append((yi, ei))
    if not mins:
        i = int(np.nanargmin(e))
        mins = [(float(ygrid[i]), float(e[i]))]
    g = min(mins, key=lambda t: t[1])
    return {"y_glob": g[0], "eps_glob": g[1], "local_minima_y": [m[0] for m in mins],
            "eps_at_y0": float(e[0]), "eps_at_y1e-4": float(e[1])}


# --- grand canonical at fixed mu (SNM): p(mu, y) = max_n [mu n - eps(n, y)]; solve mu = E_F + Cv n f(y)
def snm_gc(model, mu, ygrid, iters=90):
    y = np.asarray(ygrid, float)
    M = model.M_N * y
    f = model.vfac(y)
    nmax = np.full_like(y, 2.0 * mu ** 3 / (3.0 * PI2) + 1.0)
    lo = np.zeros_like(y)
    hi = nmax
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        k = np.cbrt(1.5 * PI2 * mid)
        with np.errstate(invalid="ignore"):
            g = np.sqrt(k * k + M * M) + model.Cv * mid * np.where(np.isfinite(f), f, 0.0) - mu
        g = np.where(np.isfinite(f), g, 1.0)
        lo = np.where(g < 0, mid, lo)
        hi = np.where(g < 0, hi, mid)
    n = 0.5 * (lo + hi)
    # matter absent if mu below the bottom of the band
    n = np.where(M >= mu, 0.0, n)
    n = np.where(np.isfinite(f), n, 0.0)
    _, _, ek, pk, _ = fermi(n, M, 4)
    with np.errstate(invalid="ignore"):
        V = np.where(n > 0, 0.5 * model.Cv * n * n * np.where(np.isfinite(f), f, 0.0), 0.0)
    U = U_of_y(y, model.pot)
    p = pk + V - U
    eps = ek + V + U
    return p, n, eps


def beta_gc(model, mu, ygrid, iters=70):
    """beta-equilibrated, charge-neutral p(mu_n, y) at fixed y (nested bisection: outer n, inner mu_e)."""
    y = np.asarray(ygrid, float)
    M = model.M_N * y
    f = model.vfac(y)
    ff = np.where(np.isfinite(f), f, 0.0)
    lo = np.zeros_like(y)
    hi = np.full_like(y, 3.0 * mu ** 3 / (3.0 * PI2) + 1.0)
    for _ in range(iters):
        nmid = 0.5 * (lo + hi)
        # beta composition at density nmid (element-wise canonical solver)
        st = _beta_comp(model, nmid, M, iters=60)
        g = st["En"] + model.Cv * nmid * ff - mu
        g = np.where(np.isfinite(f), g, 1.0)
        lo = np.where(g < 0, nmid, lo)
        hi = np.where(g < 0, hi, nmid)
    n = 0.5 * (lo + hi)
    n = np.where(np.isfinite(f), n, 0.0)
    st = _beta_comp(model, n, M, iters=70)
    V = 0.5 * model.Cv * n * n * ff
    U = U_of_y(y, model.pot)
    p = st["pkin"] + V - U
    eps = st["ekin"] + V + U
    return p, n, eps


def _beta_comp(model, n, M, iters=60):
    n = np.asarray(n, float)
    lo = np.zeros_like(M)
    hi = np.cbrt(3.0 * PI2 * np.maximum(n, 1e-30)) + MMU + 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        npp = np.minimum(lepton_n(mid), n)
        nn = n - npp
        Ep = fermi(npp, M, 2)[1]
        En = fermi(nn, M, 2)[1]
        f = En - Ep - mid
        lo = np.where(f > 0, mid, lo)
        hi = np.where(f > 0, hi, mid)
    mue = 0.5 * (lo + hi)
    npp = np.minimum(lepton_n(mue), n)
    nn = n - npp
    _, Ep, ep, pp, _ = fermi(npp, M, 2)
    _, En, en, pn, _ = fermi(nn, M, 2)
    le, lp = lepton_eps_p(mue)
    return {"En": En, "ekin": ep + en + le, "pkin": pp + pn + lp, "x_p": np.where(n > 0, npp / np.maximum(n, 1e-300), 0.0)}


# ----------------------------------------------------------------------------- bag phase (massless nucleons)
def bag_snm_of_mu(mu, B):
    n = 2.0 * mu ** 3 / (3.0 * PI2)
    p = mu ** 4 / (6.0 * PI2) - B
    return p, n, mu * n - p


def bag_beta_of_mu(mu_n, B, with_leptons=True):
    """massless n, p (g = 2 each) + e, mu; charge neutral; mu_p = mu_n - mu_e."""
    mu_n = float(mu_n)
    if with_leptons:
        def f(mue):
            return max(mu_n - mue, 0.0) ** 3 / (3.0 * PI2) - float(lepton_n(mue))
        mue = brentq(f, 0.0, mu_n, xtol=1e-13, rtol=1e-14)
    else:
        mue = 0.0
    mup = mu_n - mue
    nn, np_ = mu_n ** 3 / (3 * PI2), mup ** 3 / (3 * PI2)
    le, lp = lepton_eps_p(mue)
    p = (mu_n ** 4 + mup ** 4) / (12 * PI2) + float(lp) - B
    n = nn + np_
    eps = mu_n * n - p
    return {"p": p, "n": n, "eps": eps, "mu": mu_n, "x_p": np_ / n, "mu_e": mue}


# ----------------------------------------------------------------------------- Bridge8 functional
def bridge8_params():
    import nvg_unified_calibration_envelope_probe as b6
    return b6.calibrate_envelope_point(0.16, 0.62, 60.0, zeta_rmf=0.0165)


def U_ch(Phi, p):
    return 0.5 * p.c2 * Phi ** 2 + p.b3 * p.M_N * Phi ** 3 / 3.0 + 0.25 * p.b4 * Phi ** 4 + p.b6 * Phi ** 6 / 6.0


def U_W_b8(W, p, pot):
    return U_of_y(np.asarray(W, float) / p.W0, pot)


def b8_vector(p, Wv, n, n3):
    """stationary vector-sector energy F*(Wv) at fixed n, n3 (copied from inventory/c1_bridge8_heldout._vector_value,
    with A0 started from the quartic-only root so that Wv = 0 is allowed)."""
    Wv = np.asarray(Wv, float)
    c = 2.0 * p.Lambda_v * p.g_omega ** 2 * p.g_rho ** 2
    a2 = p.q_phi ** 2 * Wv ** 2
    a4 = p.zeta_g * p.q_phi ** 4
    A0 = np.minimum((p.g_omega * n / a4) ** (1.0 / 3.0), np.where(a2 > 0, p.g_omega * n / np.where(a2 > 0, a2, 1.0), np.inf))
    A0 = np.maximum(A0, 1e-30)
    for _ in range(200):
        rho0 = 0.5 * p.g_rho * n3 / (p.m_rho ** 2 + c * A0 ** 2)
        G = (a2 + a4 * A0 ** 2 + c * rho0 ** 2) * A0 - p.g_omega * n
        dG = a2 + 3 * a4 * A0 ** 2 + c * rho0 ** 2
        A0n = np.maximum(A0 - G / dG, 0.3 * A0)
        if np.max(np.abs(A0n - A0) / np.maximum(A0, 1e-12)) < 1e-14:
            A0 = A0n
            break
        A0 = A0n
    rho0 = 0.5 * p.g_rho * n3 / (p.m_rho ** 2 + c * A0 ** 2)
    F = 0.5 * a2 * A0 ** 2 + 0.75 * a4 * A0 ** 4 + 0.5 * p.m_rho ** 2 * rho0 ** 2 + 1.5 * c * A0 ** 2 * rho0 ** 2
    Pv = 0.5 * a2 * A0 ** 2 + 0.25 * a4 * A0 ** 4 + 0.5 * p.m_rho ** 2 * rho0 ** 2 + 0.5 * c * A0 ** 2 * rho0 ** 2
    return F, A0, rho0, Pv


def b8_energy_WM(p, n_p, n_n, W, M, pot="quartic", stk=True):
    """energy density on a (W, M) grid: W shape (a,), M shape (b,) -> (a, b)."""
    W = np.asarray(W, float)
    M = np.asarray(M, float)
    n, n3 = n_p + n_n, n_p - n_n
    F, _, _, _ = b8_vector(p, W if stk else np.full_like(W, p.W0), n, n3)
    WW, MM = np.meshgrid(W, M, indexing="ij")
    Phi = p.g_W * WW - MM
    kin = fermi(n_p, MM, 2)[2] + fermi(n_n, MM, 2)[2]
    return kin + U_W_b8(WW, p, pot) + U_ch(Phi, p) + F[:, None]


# ----------------------------------------------------------------------------- TOV
class TabEOS:
    """eps(P) from a table (P strictly increasing); linear interpolation in (P, eps) on a dense grid."""

    def __init__(self, P, eps, n=None, name=""):
        P = np.asarray(P, float); eps = np.asarray(eps, float)
        o = np.argsort(P)
        P, eps = P[o], eps[o]
        keep = np.concatenate([[True], np.diff(P) > 0])
        self.P, self.eps = P[keep], eps[keep]
        self.n = None if n is None else np.asarray(n, float)[o][keep]
        self.p_max = float(self.P[-1])
        self.p_min = float(self.P[0])
        self.name = name

    def eps_of(self, P):
        return float(np.interp(P, self.P, self.eps))

    def n_of(self, P):
        return None if self.n is None else float(np.interp(P, self.P, self.n))


class PiecewiseEOS:
    """list of (P_lo, P_hi, eps_fn) pieces; jumps allowed at piece boundaries."""

    def __init__(self, pieces, jumps=()):
        self.pieces = pieces
        self.jumps = sorted(jumps)
        self.p_max = pieces[-1][1]

    def eps_of(self, P):
        for lo, hi, fn in self.pieces:
            if P <= hi:
                return fn(P)
        raise ValueError(f"P={P} above EOS range {self.p_max}")


def tov(eos_fn, Pc, jumps=(), p_surf=1e-10, max_step=0.05, rtol=1e-10, atol=1e-14, r_max=200.0, record=False):
    """TOV in r [km], m [Msun], P [MeV/fm^3]; eos_fn(P) -> eps [MeV/fm^3]. Integrates piecewise across the
    pressures in `jumps` (eps discontinuities). Returns M, R and optionally the profile."""
    fourpi = 4.0 * math.pi

    def rhs(r, v):
        m, P = v
        e = eos_fn(max(P, p_floor))  # smooth continuation below the surface pressure (event stops there)
        ek, pk, mk = e * K_CONV, P * K_CONV, m * M_SUN_KM
        fac = r * (r - 2.0 * mk)
        if fac <= 0:
            return [0.0, 0.0]
        return [fourpi * r * r * ek / M_SUN_KM, -(ek + pk) * (mk + fourpi * r ** 3 * pk) / fac / K_CONV]

    e_c = eos_fn(Pc)
    p_floor = 0.5 * p_surf
    r0 = 1e-7
    v = [fourpi / 3.0 * r0 ** 3 * e_c * K_CONV / M_SUN_KM, Pc]
    r = r0
    prof_r, prof_m, prof_P = [], [], []
    bounds = [pj for pj in sorted(jumps, reverse=True) if p_surf < pj < Pc] + [p_surf]
    for target in bounds:
        def ev(rr, vv, t=target):
            return vv[1] - t
        ev.terminal = True
        ev.direction = -1
        sol = solve_ivp(rhs, (r, r_max), v, method="DOP853", rtol=rtol, atol=atol, max_step=max_step, events=[ev],
                        dense_output=False)
        if record:
            prof_r.extend(sol.t.tolist()); prof_m.extend(sol.y[0].tolist()); prof_P.extend(sol.y[1].tolist())
        if sol.t_events[0].size == 0:
            raise RuntimeError(f"pressure {target} not reached (r_end={sol.t[-1]})")
        r = float(sol.t_events[0][0])
        v = [float(sol.y_events[0][0][0]), float(target) * (1.0 - 1e-15)]
    out = {"M": float(v[0]), "R": float(r), "eps_c": float(e_c), "P_c": float(Pc)}
    if record:
        out["profile"] = {"r": prof_r, "m": prof_m, "P": prof_P}
    return out
