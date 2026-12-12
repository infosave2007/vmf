#!/usr/bin/env python3
"""Shared model code for task D. M_Pl = 1, c = 1. No file output.

Cuscuton + canonical scalar (+ optional Bianchi I shear energy rho_sigma = S0 exp(-6 N)).
Clock variable u: Gaussian model u = chi; repo (limiting curvature) model u = theta with
  rho_total = rho_c sin^2(theta/2), H = -H_m sin(theta), U = -rho_c sin^4(theta/2), chi = (2 H_m/mu^2)(theta - sin theta).
Equations (derived in d1_background.py):
  3H^2 = phidot^2/2 + V + U + rho_sigma,  U'(chi) = 3 mu^2 H,
  chidot = 3 mu^2 (phidot^2 + 2 rho_sigma)/(3 mu^4 - 2 U''),  phiddot = -3 H phidot - V'.
"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp


class Cusc:
    def __init__(self, kind, **p):
        u = sp.symbols('u', real=True)
        self.kind = kind
        self.p = dict(p)
        mu = sp.Float(p.get('mu', 1.0))
        if kind == 'gauss':
            U0, chi0 = sp.Float(p['U0']), sp.Float(p['chi0'])
            U = -U0*sp.exp(-u**2/(2*chi0**2))
            H = sp.diff(U, u)/(3*mu**2)
            Upp = sp.diff(U, u, 2)
            den = 3*mu**4 - 2*Upp
            g = 3*mu**2/den                    # du/dt = g * (phidot^2 + 2 rho_sigma)
            dchidu = sp.Integer(1) + 0*u
        elif kind == 'repo':
            Hm = sp.Float(p['Hm'])
            rc = 12*Hm**2
            U = -rc*sp.sin(u/2)**4
            H = -Hm*sp.sin(u)
            dchidu = (2*Hm/mu**2)*(1 - sp.cos(u))
            Upp = sp.simplify(3*mu**2*sp.diff(H, u)/dchidu)
            den = 3*mu**4/(1 - sp.cos(u))
            g = 1/(2*Hm) + 0*u
        elif kind == 'cos':
            # periodic potential with negative minima (bounces) and negative maxima (turnarounds); demonstration for D6
            Ubar, Uamp, chi0 = sp.Float(p['Ubar']), sp.Float(p['Uamp']), sp.Float(p['chi0'])
            U = -Ubar + Uamp*(1 - sp.cos(u/chi0))
            H = sp.diff(U, u)/(3*mu**2)
            Upp = sp.diff(U, u, 2)
            den = 3*mu**4 - 2*Upp
            g = 3*mu**2/den
            dchidu = sp.Integer(1) + 0*u
        else:
            raise ValueError(kind)
        h1 = sp.diff(H, u)*g                   # Hdot = h1(u) * S,  S = phidot^2 + 2 rho_sigma
        f = lambda e: sp.lambdify(u, e, 'numpy')
        self.U, self.H, self.Upp, self.den, self.g = f(U), f(H), f(Upp), f(den), f(g)
        self.h1, self.h1p, self.h1pp = f(h1), f(sp.diff(h1, u)), f(sp.diff(h1, u, 2))
        self.dchidu = f(dchidu)
        self.mu = float(mu)


class Well:
    """V(phi) = -V0 / cosh(c phi)"""
    def __init__(self, V0, c):
        self.V0, self.c = V0, c
    def V(self, ph):
        return -self.V0/np.cosh(self.c*ph)
    def Vp(self, ph):
        return self.V0*self.c*np.tanh(self.c*ph)/np.cosh(self.c*ph)
    def Vpp(self, ph):
        c = self.c
        return self.V0*c*c*(1/np.cosh(c*ph)**3 - np.tanh(c*ph)**2/np.cosh(c*ph))


class NegExp:
    """V(phi) = -V0 exp(-c phi) (unbounded below)"""
    def __init__(self, V0, c):
        self.V0, self.c = V0, c
    def V(self, ph):
        return -self.V0*np.exp(-self.c*ph)
    def Vp(self, ph):
        return self.V0*self.c*np.exp(-self.c*ph)
    def Vpp(self, ph):
        return -self.V0*self.c**2*np.exp(-self.c*ph)


class Free:
    def V(self, ph): return 0.0*ph
    def Vp(self, ph): return 0.0*ph
    def Vpp(self, ph): return 0.0*ph


def rhs(t, y, cu, pot, S0):
    ph, pd, u, N = y
    rs = S0*np.exp(-6*N)
    H = cu.H(u)
    return [pd, -3*H*pd - pot.Vp(ph), cu.g(u)*(pd*pd + 2*rs), H]


def anchor_state(cu, pot, u_a, phi_a, f_shear=0.0, sign=+1.0):
    """Initial data at the anchor: a = 1 (N = 0); kinetic + shear energy from the constraint."""
    E = 3*cu.H(u_a)**2 - cu.U(u_a) - pot.V(phi_a)       # phidot^2/2 + rho_sigma
    if E <= 0:
        raise ValueError('no positive kinetic energy at the anchor')
    S0 = f_shear*E
    pd = sign*np.sqrt(2*(1 - f_shear)*E)
    return np.array([phi_a, pd, u_a, 0.0]), S0


def integrate(cu, pot, y0, S0, t_end, rtol=1e-11, atol=1e-13, events=None, method='DOP853', max_step=np.inf):
    return solve_ivp(rhs, (0.0, t_end), y0, args=(cu, pot, S0), method=method, rtol=rtol, atol=atol,
                     dense_output=True, events=events, max_step=max_step)


def derived(cu, pot, y, S0):
    """Background quantities from the state array y (shape (4, n))."""
    ph, pd, u, N = y
    rs = S0*np.exp(-6*N)
    H = cu.H(u)
    S = pd*pd + 2*rs
    ud = cu.g(u)*S
    Hd = cu.h1(u)*S
    pdd = -3*H*pd - pot.Vp(ph)
    Sd = 2*pd*pdd - 12*H*rs
    Hdd = cu.h1p(u)*ud*S + cu.h1(u)*Sd
    pddd = -3*Hd*pd - 3*H*pdd - pot.Vpp(ph)*pd
    Sdd = 2*pdd*pdd + 2*pd*pddd - 12*Hd*rs + 72*H*H*rs
    udd = cu.g(u)*Sd + (cu.h1(u)*0)  # placeholder, g' handled numerically where needed
    Hddd = None
    K = 0.5*pd*pd
    V = pot.V(ph)
    Uc = cu.U(u)
    res = 3*H*H - (K + V + Uc + rs)
    rho_phi = K + V
    w_phi = (K - V)/np.where(np.abs(rho_phi) > 0, rho_phi, np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        w_eff = -1 - 2*Hd/(3*H*H)
    return dict(phi=ph, phidot=pd, u=u, N=N, a=np.exp(N), H=H, Hdot=Hd, Hddot=Hdd, phiddot=pdd, phidddot=pddd,
                rho_sigma=rs, S=S, udot=ud, chidot=ud*cu.dchidu(u), den=cu.den(u), Upp=cu.Upp(u), U=Uc, V=V,
                K=K, rho_phi=rho_phi, w_phi=w_phi, w_eff=w_eff, residual=res)


class Background:
    """Two-sided solution from the anchor (t = 0): callable y(t) for t in [-T_b, T_f]."""
    def __init__(self, cu, pot, u_a, phi_a=0.0, T=80.0, f_shear=0.0, T_fw=None, rtol=1e-11, atol=1e-13, bounce_u=0.0):
        self.cu, self.pot = cu, pot
        y0, S0 = anchor_state(cu, pot, u_a, phi_a, f_shear)
        self.S0 = S0
        ev = lambda t, y, *a: y[2] - bounce_u
        ev.direction = 1
        self.fw = integrate(cu, pot, y0, S0, T if T_fw is None else T_fw, rtol=rtol, atol=atol, events=ev)
        self.bw = integrate(cu, pot, y0, S0, -T, rtol=rtol, atol=atol)
        self.t_min, self.t_max = float(self.bw.t[-1]), float(self.fw.t[-1])
        self.t_b = float(self.fw.t_events[0][0]) if len(self.fw.t_events[0]) else None

    def y(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.empty((4, t.size))
        m = t < 0
        if m.any():
            out[:, m] = self.bw.sol(t[m])
        if (~m).any():
            out[:, ~m] = self.fw.sol(t[~m])
        return out

    def d(self, t):
        return derived(self.cu, self.pot, self.y(t), self.S0)

    def t_of_u(self, target):
        from scipy.optimize import brentq
        return brentq(lambda t: self.y(t)[2, 0] - target, self.t_min, self.t_max, xtol=1e-13, rtol=1e-14)
