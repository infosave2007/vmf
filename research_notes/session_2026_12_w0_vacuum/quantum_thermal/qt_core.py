#!/usr/bin/env python3
"""Core physics for direction 1 (quantum and thermal corrections at W = 0).

Units: MeV, hbar = c = k_B = 1.  Field W >= 0, Phi = W e^{i theta}/sqrt2.
One-loop CW term per species: s * n * m^4 [ln(|m^2|/mu^2) - c] / (64 pi^2).
Thermal term per species: T^4/(2 pi^2) * (n J_B(m^2/T^2)  or  -n J_F(m^2/T^2)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import mpmath as mp
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

mp.mp.dps = 40

# ----------------------------------------------------------------------------- constants (author's code)
W0 = 859.0
LAM = 1.05
M_N = 939.0
M_OM = 782.6
G_OM = 10.12
G_S = M_N / W0
Q_PHI = M_OM / W0
HBARC = 197.3269804           # MeV fm
G_N_MEV = 6.70883e-45         # MeV^-2 (author's f4.G_N_MEV_M2)
M_SUN_KM = 1.476625038
M_PL = 1.0 / math.sqrt(G_N_MEV)   # 1.2209e22 MeV
PI = math.pi
K64 = 1.0 / (64.0 * PI * PI)
EULER_G = 0.5772156649015329
LN_AB = math.log(16.0 * PI * PI) + 1.5 - 2.0 * EULER_G   # 5.4076
LN_AF = math.log(PI * PI) + 1.5 - 2.0 * EULER_G          # 2.6351
ZETA3 = 1.2020569031595942
MEV4_PER_MEVFM3 = HBARC ** 3                              # 1 MeV/fm^3 = 7.6835e6 MeV^4
HBAR_MEV_S = 6.582119569e-22
GYR_S = 3.15576e16
T_UNIVERSE_INV_MEV = 13.8 * GYR_S / HBAR_MEV_S            # 13.8 Gyr in MeV^-1


# ----------------------------------------------------------------------------- tree potentials
@dataclass(frozen=True)
class TreePot:
    name: str
    U: Callable        # mp-capable U(W)
    U1: Callable       # dU/dW
    U2: Callable       # d2U/dW2
    U0: float          # U(0)

    def mG2(self, W):  # Goldstone mass^2 in Landau gauge = U'(W)/W
        if W == 0:
            return self.U2(W)
        return self.U1(W) / W


def quartic(lam: float = LAM, w0: float = W0) -> TreePot:
    return TreePot(
        name=f"quartic(lambda={lam})",
        U=lambda W: lam / 4 * (W * W - w0 * w0) ** 2,
        U1=lambda W: lam * W * (W * W - w0 * w0),
        U2=lambda W: lam * (3 * W * W - w0 * w0),
        U0=lam / 4 * w0 ** 4,
    )


def _mlog(y):
    return mp.log(y) if isinstance(y, mp.mpf) else (math.log(y) if y > 0 else -math.inf)


def migdal_shifman(E: float, w0: float = W0) -> TreePot:
    """U_MS = E [y^4 (4 ln y - 1) + 1] (Paper 2); U'(W0) = 0, U''(W0) = 16 E / W0^2."""
    def U(W):
        if W == 0:
            return mp.mpf(E) if isinstance(W, mp.mpf) else E
        y = W / w0
        return E * (y ** 4 * (4 * _mlog(y) - 1) + 1)

    def U1(W):
        if W == 0:
            return 0 * W
        y = W / w0
        return 16 * E * y ** 3 * _mlog(y) / w0

    def U2(W):
        if W == 0:
            return 0 * W
        y = W / w0
        return 16 * E * y ** 2 * (3 * _mlog(y) + 1) / w0 ** 2

    return TreePot(name=f"MS(E^1/4={E ** 0.25:.2f})", U=U, U1=U1, U2=U2, U0=E)


# ----------------------------------------------------------------------------- species
@dataclass(frozen=True)
class Species:
    name: str
    n: float           # degrees of freedom
    sign: int          # +1 boson, -1 fermion
    c: float           # MS-bar constant (3/2 scalars and fermions, 5/6 gauge bosons)
    m2: Callable       # field-dependent mass^2 (mp-capable)
    in_conditions: bool = True


def species_list(tree: TreePot, g_s: float = G_S, q: float = Q_PHI, scalars: bool = True,
                 goldstone: str = "drop", fermion: bool = True, vector: bool = True) -> list[Species]:
    out: list[Species] = []
    if fermion:
        out.append(Species("nucleon", 8.0, -1, 1.5, lambda W: (g_s * W) ** 2))
    if vector:
        out.append(Species("vector", 3.0, +1, 5.0 / 6.0, lambda W: (q * W) ** 2))
    if scalars:
        out.append(Species("radial", 1.0, +1, 1.5, tree.U2))
        if goldstone == "ms":
            out.append(Species("goldstone", 1.0, +1, 1.5, tree.mG2, in_conditions=False))
    return out


def cw_term(sp: Species, W, mu2):
    m2 = sp.m2(W)
    if m2 == 0:
        return 0 * W
    a = abs(m2)
    lg = mp.log(a / mu2) if isinstance(a, mp.mpf) else math.log(a / mu2)
    return sp.sign * sp.n * K64 * m2 * m2 * (lg - sp.c)


def cw_imag(sp: Species, W):
    """|Im V| from tachyonic masses: n pi m^4/(64 pi^2) (Weinberg-Wu)."""
    m2 = float(sp.m2(W))
    return sp.n * PI * K64 * m2 * m2 if m2 < 0 else 0.0


# ----------------------------------------------------------------------------- one-loop effective potential with schemes
class OneLoop:
    """U_eff(W) = U(W) + sum_i CW_i(W) + counterterms.

    scheme 'S3': a0 + a2 W^2 + a4 W^4;  'D3': a0 + a4 W^4 + b4 W^4 ln(W/W0);
    'T4': minus the Taylor polynomial of each loop through (W-W0)^4 at W0 (diagnostic);
    'MS': no counterterm (pure MS-bar at mu).
    Conditions (S3, D3): U_eff(W0) = 0, U_eff'(W0) = 0, U_eff''(W0) = U''(W0)."""

    def __init__(self, tree: TreePot, species: list[Species], scheme: str, mu: float, w0: float = W0):
        self.tree, self.species, self.scheme, self.mu2, self.w0 = tree, species, scheme, mu * mu, w0
        self.coef: dict[str, float] = {}
        self._build()

    def loops(self, W, cond_only=False):
        s = 0 * W
        for sp in self.species:
            if cond_only and not sp.in_conditions:
                continue
            s += cw_term(sp, W, self.mu2)
        return s

    def _derivs_at_w0(self, cond_only=True, order=2):
        f = lambda W: self.loops(W, cond_only=cond_only)
        w0 = mp.mpf(self.w0)
        return [mp.diff(f, w0, k) for k in range(order + 1)]

    def _build(self):
        w0 = mp.mpf(self.w0)
        if self.scheme in ("S3", "D3"):
            L0, L1, L2 = self._derivs_at_w0(order=2)
            if self.scheme == "S3":
                basis = [lambda W: 1, lambda W: W ** 2, lambda W: W ** 4]
            else:
                basis = [lambda W: 1, lambda W: W ** 4,
                         lambda W: (W ** 4 * mp.log(W / w0)) if W != 0 else 0 * W]
            A = mp.matrix(3, 3)
            for j, b in enumerate(basis):
                A[0, j] = b(w0)
                A[1, j] = mp.diff(b, w0, 1)
                A[2, j] = mp.diff(b, w0, 2)
            rhs = mp.matrix([-L0, -L1, -L2])
            sol = mp.lu_solve(A, rhs)
            self._basis = basis
            self._ct = [sol[0], sol[1], sol[2]]
            names = ["a0", "a2", "a4"] if self.scheme == "S3" else ["a0", "a4", "b4"]
            self.coef = {k: float(v) for k, v in zip(names, self._ct)}
        elif self.scheme == "T4":
            ders = self._derivs_at_w0(cond_only=False, order=4)
            self._taylor = [d / mp.factorial(k) for k, d in enumerate(ders)]
            self.coef = {f"t{k}": float(v) for k, v in enumerate(self._taylor)}
        elif self.scheme == "MS":
            self.coef = {}
        else:
            raise ValueError(self.scheme)

    def counter(self, W):
        if self.scheme in ("S3", "D3"):
            return sum(c * b(W) for c, b in zip(self._ct, self._basis))
        if self.scheme == "T4":
            d = W - self.w0
            return -sum(t * d ** k for k, t in enumerate(self._taylor))
        return 0 * W

    def V(self, W):
        """mp precision when W is mp.mpf."""
        return self.tree.U(W) + self.loops(W) + self.counter(W)

    def Vf(self, W: float) -> float:
        return float(self.V(mp.mpf(W)))

    def dV(self, W, k=1):
        return float(mp.diff(lambda x: self.V(x), mp.mpf(W), k))

    def curvature_at_zero(self, h=1e-6):
        """U_eff''(0) from an even-function finite difference (U_eff is even in W except T4)."""
        if self.scheme == "T4":
            return None
        hh = mp.mpf(h)
        return float(2 * (self.V(hh) - self.V(mp.mpf(0))) / hh ** 2)

    def slope_at_zero_plus(self, h=1e-6):
        hh = mp.mpf(h)
        return float((self.V(hh) - self.V(mp.mpf(0))) / hh)

    def imag_at(self, W):
        return sum(cw_imag(sp, W) for sp in self.species)


def stationary_points(f: Callable[[float], float], wmax: float, n: int = 6000, wmin: float = 1e-3):
    """Stationary points of f on (0, wmax] from sign changes of a finite-difference derivative."""
    grid = np.unique(np.concatenate([np.geomspace(wmin, wmax, n // 2), np.linspace(wmin, wmax, n // 2)]))
    vals = np.array([f(w) for w in grid])
    der = np.gradient(vals, grid)
    pts = []
    for i in range(len(grid) - 1):
        if der[i] == 0 or der[i] * der[i + 1] < 0:
            def dfun(w):
                h = max(1e-6 * w, 1e-9)
                return (f(w + h) - f(w - h)) / (2 * h)
            try:
                w = brentq(dfun, grid[i], grid[i + 1], xtol=1e-10 * max(1.0, grid[i]))
            except ValueError:
                w = 0.5 * (grid[i] + grid[i + 1])
            h = max(1e-4 * w, 1e-6)
            curv = (f(w + h) - 2 * f(w) + f(w - h)) / h ** 2
            pts.append({"W_MeV": float(w), "W_over_W0": float(w / W0), "U_MeV4": float(f(w)),
                        "type": "min" if curv > 0 else "max", "curvature_MeV2": float(curv)})
    return pts, grid, vals


# ----------------------------------------------------------------------------- thermal functions
def _jb_integrand(x, y):
    a = x * x + y
    if a >= 0:
        e = math.sqrt(a)
        if e > 700:
            return 0.0
        return x * x * math.log(-math.expm1(-e)) if e > 0 else -math.inf
    s = math.sqrt(-a)                     # Re ln(1 - e^{-i s}) = ln|2 sin(s/2)|
    return x * x * math.log(abs(2.0 * math.sin(0.5 * s)) + 1e-300)


def J_B_quad(y: float) -> float:
    if y >= 0:
        e0 = math.sqrt(y)
        up = max(60.0, e0 + 60.0)
        val, _ = quad(_jb_integrand, 0.0, up, args=(y,), epsabs=1e-14, epsrel=1e-12, limit=400)
        return val
    xs = math.sqrt(-y)
    v1, _ = quad(_jb_integrand, 0.0, xs, args=(y,), epsabs=1e-13, epsrel=1e-11, limit=2000)
    v2, _ = quad(_jb_integrand, xs, xs + 60.0, args=(y,), epsabs=1e-13, epsrel=1e-11, limit=400)
    return v1 + v2


def J_F_quad(y: float) -> float:
    def f(x):
        e = math.sqrt(x * x + y)
        return x * x * math.log1p(math.exp(-e)) if e < 700 else 0.0
    up = max(60.0, math.sqrt(max(y, 0.0)) + 60.0)
    val, _ = quad(f, 0.0, up, epsabs=1e-14, epsrel=1e-12, limit=400)
    return val


_ZETA_ODD = {l: float(mp.zeta(2 * l + 1)) for l in range(1, 8)}


def J_B_highT(y: float, nterms: int = 3) -> float:
    """-pi^4/45 + pi^2 y/12 - pi y^{3/2}/6 - y^2/32 ln(y/a_b) + sum_l (Dolan-Jackiw), y > 0."""
    s = -PI ** 4 / 45 + PI ** 2 * y / 12 - PI * y ** 1.5 / 6 - y * y / 32 * (math.log(y) - LN_AB)
    for l in range(1, nterms + 1):
        zeta = _ZETA_ODD[l]
        s += -2 * PI ** 3.5 * (-1) ** l * zeta / math.factorial(l + 2) * math.gamma(l + 0.5) * (y / (4 * PI * PI)) ** (l + 2)
    return s


def J_F_highT(y: float, nterms: int = 3) -> float:
    """7 pi^4/360 - pi^2 y/24 - y^2/32 ln(y/a_f) + sum_l, y > 0 (J_F = int x^2 ln(1 + e^-E))."""
    s = 7 * PI ** 4 / 360 - PI ** 2 * y / 24 - y * y / 32 * (math.log(y) - LN_AF)
    for l in range(1, nterms + 1):
        zeta = _ZETA_ODD[l]
        s += -(PI ** 3.5 / 4) * (-1) ** l * zeta / math.factorial(l + 2) * (1 - 2.0 ** (-2 * l - 1)) \
            * math.gamma(l + 0.5) * (y / (PI * PI)) ** (l + 2)
    return s


class JTables:
    """Cubic splines of J_B (y in [-Yneg, Ymax]) and J_F (y in [0, Ymax]) in u = sign(y) sqrt|y|."""

    def __init__(self, umax: float = 70.0, n_pos: int = 3001, uneg: float = 0.0, n_neg: int = 0):
        u = np.concatenate([np.linspace(0.0, 2.0, 801), np.linspace(2.0, umax, n_pos)[1:]])
        self.umax = umax
        self.jb = CubicSpline(u, [J_B_quad(x * x) for x in u])
        self.jf = CubicSpline(u, [J_F_quad(x * x) for x in u])
        self.uneg = uneg
        if n_neg > 0:
            un = np.linspace(-uneg, 0.0, n_neg)
            self.jbn = CubicSpline(un, [J_B_quad(-(x * x)) for x in un])

    def JB(self, y):
        y = np.asarray(y, dtype=float)
        u = np.sign(y) * np.sqrt(np.abs(y))
        out = np.where(u > self.umax, 0.0, self.jb(np.clip(u, 0.0, self.umax)))
        if self.uneg > 0:
            out = np.where(u < 0, self.jbn(np.clip(u, -self.uneg, 0.0)), out)
        return out

    def JF(self, y):
        y = np.asarray(y, dtype=float)
        u = np.sqrt(np.clip(y, 0.0, None))
        return np.where(u > self.umax, 0.0, self.jf(np.clip(u, 0.0, self.umax)))


# ----------------------------------------------------------------------------- bounce solver
def bounce(Vfun: Callable[[float], float], dVfun: Callable[[float], float], phi_esc: float, phi_true: float,
           d: int, phi_scale: float, r_scale: float, tol: float = 1e-10, max_iter: int = 200,
           m2_true: float | None = None, rtol: float = 1e-11, r_max_factor: float = 1e4):
    """O(d) bounce for a false vacuum at phi = 0 (V(0) = 0 assumed by the caller) decaying to phi > 0.

    Shooting on phi(0) in (phi_esc, phi_true); bisection variable s = ln(phi_true - phi(0)).
    Returns dict with S (direct), S_virial, phi0, R (radius where phi = phi0/2)."""
    omega = 4 * PI if d == 3 else 2 * PI * PI

    def rhs(r, z):
        phi, dphi = z
        return [dphi, dVfun(phi) - (d - 1) / r * dphi]

    def ev_cross(r, z):
        return z[0]
    ev_cross.terminal = True
    ev_cross.direction = -1

    def ev_turn(r, z):
        return z[1]
    ev_turn.terminal = True
    ev_turn.direction = 1

    def shoot(dpos, full=False):
        """dpos = phi_true - phi(0) > 0, kept separately so that thin walls (dpos << ulp(phi_true)) are resolved."""
        phi0 = phi_true - dpos
        r0 = 1e-6 * r_scale
        if m2_true is not None and m2_true > 0 and dpos < 1e-4 * phi_scale:
            m = math.sqrt(m2_true)
            # linear solution phi - phi_t = -dpos * f(m r), f = Gamma(d/2) (2/(m r))^{d/2-1} I_{d/2-1}(m r)
            from scipy.special import ive, gamma as G
            nu = d / 2 - 1
            x_target = max(math.log(1e-4 * phi_scale / dpos) + 2.0, 1e-3)
            x = x_target
            r0 = x / m
            fac = G(d / 2) * (2 / x) ** nu * math.exp(x)
            p, dp = -dpos * fac * ive(nu, x), -dpos * fac * ive(nu + 1, x) * m
            z0 = [phi_true + p, dp]
        else:
            a = dVfun(phi0) / d
            z0 = [phi0 + 0.5 * a * r0 * r0, a * r0]
        sol = solve_ivp(rhs, (r0, r_max_factor * r_scale), z0, method="DOP853", rtol=rtol, atol=rtol * 1e-2 * phi_scale,
                        events=[ev_cross, ev_turn], dense_output=full, max_step=r_scale)
        if sol.t_events[0].size > 0:
            return +1, sol      # overshoot
        if sol.t_events[1].size > 0:
            return -1, sol      # undershoot
        return 0, sol

    s_hi = math.log(phi_true - phi_esc)          # phi0 = phi_esc  -> undershoot
    s_lo = math.log(1e-14 * phi_scale)           # phi0 near phi_true -> overshoot
    if shoot(math.exp(s_lo))[0] != +1:
        s_lo = math.log(1e-60 * phi_scale)
    it = 0
    while it < max_iter and s_hi - s_lo > tol:
        mid = 0.5 * (s_hi + s_lo)
        k, _ = shoot(math.exp(mid))
        if k == +1:
            s_lo = mid
        else:
            s_hi = mid
        it += 1
    dbest = math.exp(0.5 * (s_lo + s_hi))
    phi0 = phi_true - dbest
    k, sol = shoot(dbest, full=True)
    r = sol.t
    # integrate up to the crossing/turn; tail beyond is negligible when converged
    rr = np.linspace(r[0], r[-1], 20001)
    zz = sol.sol(rr)
    phi, dphi = zz[0], zz[1]
    Vv = np.array([Vfun(p) for p in phi])
    S_dir = omega * np.trapz(rr ** (d - 1) * (0.5 * dphi ** 2 + Vv), rr)
    S_vir = omega / d * np.trapz(rr ** (d - 1) * dphi ** 2, rr)
    # interior (r < r0) contributes ~ r0^d V(phi0): add it
    S_dir += omega / d * r[0] ** d * Vfun(phi0)
    half = np.argmin(np.abs(phi - 0.5 * phi0))
    return {"S": float(S_dir), "S_virial": float(S_vir), "phi0": float(phi0), "R_half": float(rr[half]),
            "ln_phi_true_minus_phi0": float(math.log(dbest)), "r_start": float(r[0]),
            "converged_bracket": float(s_hi - s_lo), "last_shot": int(k), "iterations": it}


# ----------------------------------------------------------------------------- gravity scales
def hayward_scales(rho_c_mev4: float) -> dict:
    ell_inv = math.sqrt((8 * PI / 3) * G_N_MEV * rho_c_mev4)
    ell_km = HBARC / ell_inv * 1e-18
    l_ext = 4.0 / (3.0 * math.sqrt(3.0))
    return {"rho_c_MeV4": rho_c_mev4, "ell_km": ell_km,
            "M_crit_Msun": ell_km / l_ext / M_SUN_KM,
            "M_baby_Msun": ell_km / (2 * M_SUN_KM),
            "T_GH_MeV": ell_inv / (2 * PI)}
