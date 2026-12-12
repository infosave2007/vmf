#!/usr/bin/env python3
"""Verifier library (task H check). M_Pl = 1.

Background (own choice, different from the builder's):
  3H^2 = f(rho),  f = rho - rho^2/rho_c - C - D rho_w [1 - 1/(1+u)],  u = (rho - rho_t)/rho_w,
  D = 1 - s - 2 rho_t/rho_c, C = rho_t - rho_t^2/rho_c.  f(rho_t) = 0, f'(rho_t) = s, power-law recovery of GR.
  rho = phidot^2/2 + V(phi) + rho_r (radiation optional, uncoupled).
  Hdot = -f'(rho) (P + (2/3) rho_r),  cuscuton velocity: mu^2 chidot/2 = (1 - f')(P + (2/3) rho_r) > 0.
Potential (own shape): V = V_DE - (V_DE + V_ek) sum_images exp(-c (sqrt(x^2 + b^2) - b)), period L.
Perturbations (scalar + cuscuton only, rho_r = 0): Newtonian gauge, state (Psi, F = delta phi), from v1_covariant.py:
  Psidot = [p F - 2 H Psi - mu^2 Y]/2,  mu^2 Y = 3 p (2 Hdot + p^2) F/(3 p^2 + 2 kappa^2)
  Fdot   = [(p^2 - 2 kappa^2) Psi + p1 F]/p
  zeta   = -Psi - H F/p   (curvature perturbation on phi = const slices)
"""
import numpy as np
from scipy.integrate import solve_ivp


class Law:
    def __init__(self, rho_c=1.0, rho_t=3e-7, rho_w=3e-7, s=1/3):
        self.rho_c, self.rho_t, self.rho_w, self.s = rho_c, rho_t, rho_w, s
        self.D = 1 - s - 2*rho_t/rho_c
        self.C = rho_t - rho_t**2/rho_c

    def f(self, r):
        u = (r - self.rho_t)/self.rho_w
        return r - r*r/self.rho_c - self.C - self.D*self.rho_w*u/(1 + u)

    def fp(self, r):
        u = (r - self.rho_t)/self.rho_w
        return 1 - 2*r/self.rho_c - self.D/(1 + u)**2

    def fpp(self, r):
        u = (r - self.rho_t)/self.rho_w
        return -2/self.rho_c + 2*self.D/(self.rho_w*(1 + u)**3)


class GRLaw:
    """control: GR with a negative constant, 3H^2 = rho - rho_t (turnaround at rho_t, f' = 1), no bounce"""
    def __init__(self, rho_t=3e-7):
        self.rho_t = rho_t; self.rho_c = np.inf; self.s = 1.0

    def f(self, r): return r - self.rho_t
    def fp(self, r): return 1.0 + 0*r
    def fpp(self, r): return 0.0*r


class Pot:
    def __init__(self, V_DE=3e-6, V_ek=3e-2, c=4.0, b=0.3, L=10.0):
        self.V_DE, self.V_ek, self.c, self.b, self.L = V_DE, V_ek, c, b, L

    def _x(self, ph):
        return np.mod(ph + self.L/2, self.L) - self.L/2

    def _w(self, x, order=0):
        c, b = self.c, self.b
        r = np.sqrt(x*x + b*b)
        e = np.exp(-c*(r - b))
        if order == 0:
            return e
        if order == 1:
            return -c*x/r*e
        return e*(c*c*x*x/(r*r) - c*b*b/r**3)

    def _sum(self, ph, order):
        x = self._x(ph)
        return sum(self._w(x + n*self.L, order) for n in (-1, 0, 1))

    def V(self, ph): return self.V_DE - (self.V_DE + self.V_ek)*self._sum(ph, 0)
    def Vp(self, ph): return -(self.V_DE + self.V_ek)*self._sum(ph, 1)
    def Vpp(self, ph): return -(self.V_DE + self.V_ek)*self._sum(ph, 2)


def rhs(t, y, law, pot):
    ph, pd, H, N, rr = y
    P = 0.5*pd*pd
    rho = P + pot.V(ph) + rr
    return [pd, -3*H*pd - pot.Vp(ph), -law.fp(rho)*(P + 2*rr/3), H, -4*H*rr]


def derived(law, pot, y):
    ph, pd, H, N, rr = y
    P = 0.5*pd*pd
    V = pot.V(ph)
    rho = P + V + rr
    pdd = -3*H*pd - pot.Vp(ph)
    fp = law.fp(rho)
    Hd = -fp*(P + 2*rr/3)
    return dict(phi=ph, phidot=pd, H=H, N=N, a=np.exp(N), P=P, V=V, rho=rho, rho_r=rr, phiddot=pdd, Hdot=Hd, fp=fp,
                constraint=3*H*H - law.f(rho), delta=(1 - fp)*(P + 2*rr/3))


def start_on_plateau(law, pot, x0, rr0=0.0):
    """slow-roll start: phidot = -V'/(3H), 3H^2 = f(rho). Solved with brentq.
    (The first version used a plain fixed-point iteration; it does not converge for s = 0.01, rho_w = 1000 rho_t and left a
    constraint violation of order 1e-6, found in the check of that case. For the other cases the audit v1d shows |C| < 1e-12.)"""
    from scipy.optimize import brentq
    Vp = pot.Vp(x0); V = pot.V(x0)

    def g(pd):
        fr = law.f(0.5*pd*pd + V + rr0)
        return pd + Vp/(3*np.sqrt(max(fr, 1e-300)/3))
    hi = 1e-8
    while g(hi) < 0:
        hi *= 2
    pd = brentq(g, 0.0 if g(0.0) < 0 else -hi, hi, xtol=1e-22, rtol=1e-15)
    H = np.sqrt(law.f(0.5*pd*pd + V + rr0)/3)
    return [x0, pd, H, 0.0, rr0]


def run_bg(law, pot, y0, t_max, rtol=1e-12, atol=None, method='DOP853', max_step=np.inf, dense=True):
    if atol is None:
        atol = [1e-13, 1e-18, 1e-18, 1e-12, 1e-30]
    evH = lambda t, y, *a: y[2]
    return solve_ivp(rhs, (0, t_max), y0, args=(law, pot), method=method, rtol=rtol, atol=atol, events=evH, dense_output=dense, max_step=max_step)


def events(law, pot, sol):
    ev = []
    for t, y in zip(sol.t_events[0], sol.y_events[0]):
        d = derived(law, pot, np.array(y))
        d = {k: float(v) for k, v in d.items()}
        d['t'] = float(t)
        d['kind'] = 'turnaround' if d['Hdot'] < 0 else 'bounce'
        ev.append(d)
    return ev


# ---------- perturbations in Newtonian gauge
def pert_rhs(t, Y, law, pot, ks, nbg=5):
    """Y = background (5) + [Psi_j, F_j] for 2 independent solutions per k (flattened: k index, solution index)"""
    y = Y[:nbg]
    d = derived(law, pot, y)
    out = np.empty_like(Y)
    out[:nbg] = rhs(t, y, law, pot)
    n = len(ks)
    Ps = Y[nbg:nbg + 2*n]; F = Y[nbg + 2*n:nbg + 4*n]
    kap2 = np.repeat(ks, 2)**2/d['a']**2
    p, p1, H, H1 = d['phidot'], d['phiddot'], d['H'], d['Hdot']
    mu2Y = 3*p*(2*H1 + p*p)*F/(3*p*p + 2*kap2)
    out[nbg:nbg + 2*n] = 0.5*(p*F - 2*H*Ps - mu2Y)
    out[nbg + 2*n:] = ((p*p - 2*kap2)*Ps + p1*F)/p
    return out


def zeta_and_dot(law, pot, y, k, Ps, F):
    d = derived(law, pot, y)
    p, p1, H, H1 = d['phidot'], d['phiddot'], d['H'], d['Hdot']
    kap2 = k*k/d['a']**2
    mu2Y = 3*p*(2*H1 + p*p)*F/(3*p*p + 2*kap2)
    Pd = 0.5*(p*F - 2*H*Ps - mu2Y)
    Fd = ((p*p - 2*kap2)*Ps + p1*F)/p
    z = -Ps - H*F/p
    zd = -Pd - (H1/p - H*p1/p**2)*F - H*Fd/p
    return z, zd


def PsF_from_zeta(law, pot, y, k):
    """2x2 matrix M with (zeta, zetadot)^T = M (Psi, F)^T; returns M"""
    z1, zd1 = zeta_and_dot(law, pot, y, k, 1.0, 0.0)
    z2, zd2 = zeta_and_dot(law, pot, y, k, 0.0, 1.0)
    return np.array([[z1, z2], [zd1, zd2]])


def AB_builder(d, k):
    """builder's closed forms (checked exactly against my derivation in v1_covariant.py): A and omega^2 = B/A are evaluated
    from MY OWN symbolic result where needed; here only A (closed form) is used for normalisation."""
    kap2 = k*k/d['a']**2
    P = d['P']
    return d['a']**3*P*(kap2 + 3*P)/(kap2*d['H']**2 + P*(3*d['H']**2 + P + d['Hdot']))
