#!/usr/bin/env python3
"""Shared code for task H (builder Y). M_Pl = 1. No file output.

Background: cuscuton written through the modified Friedmann law 3H^2 = f(rho), rho = phidot^2/2 + V(phi):
  f = rho - rho^2/rho_c - d0 - d1 (1 - exp(-(rho - rho_t)/rho_w))
  Hdot = -f'(rho) P,  P = phidot^2/2,   mu^2 chidot/2 = P + Hdot = (1 - f') P > 0.
State (phi, phidot, H, N). H is integrated, so it passes through zero smoothly; 3H^2 - f(rho) is the constraint.
Perturbations: L = A zetadot^2 - B zeta^2 per mode (y2_action_hl.py), A, B functions of (a, k, H, Hdot, Hddot, phidot, phiddot).
"""
import os
import pickle
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))


class Law:
    def __init__(self, rho_c=1.0, rho_t=1e-6, rho_w=1e-6, s=1/3):
        self.rho_c, self.rho_t, self.rho_w, self.s = rho_c, rho_t, rho_w, s
        self.d0 = rho_t*(1 - rho_t/rho_c)
        self.d1 = rho_w*(1 - s - 2*rho_t/rho_c)

    def f(self, r):
        return r - r*r/self.rho_c - self.d0 - self.d1*(-np.expm1(-(r - self.rho_t)/self.rho_w))

    def fp(self, r):
        return 1 - 2*r/self.rho_c - (self.d1/self.rho_w)*np.exp(-(r - self.rho_t)/self.rho_w)

    def fpp(self, r):
        return -2/self.rho_c + (self.d1/self.rho_w**2)*np.exp(-(r - self.rho_t)/self.rho_w)


class PeriodicWell:
    """V = V_DE - (V_DE + V_ek)/cosh(c x), x = ((phi + L/2) mod L) - L/2"""
    def __init__(self, V_DE=4e-6, V_ek=1.6e-2, c=5.07, L=10.6):
        self.V_DE, self.V_ek, self.c, self.L = V_DE, V_ek, c, L

    def x(self, ph):
        return np.mod(ph + self.L/2, self.L) - self.L/2

    def V(self, ph):
        x = self.x(ph)
        return self.V_DE - (self.V_DE + self.V_ek)/np.cosh(self.c*x)

    def Vp(self, ph):
        x = self.x(ph); c = self.c
        return (self.V_DE + self.V_ek)*c*np.tanh(c*x)/np.cosh(c*x)

    def Vpp(self, ph):
        x = self.x(ph); c = self.c
        return (self.V_DE + self.V_ek)*c*c*(1/np.cosh(c*x)**3 - np.tanh(c*x)**2/np.cosh(c*x))


def rhs(t, y, law, pot):
    ph, pd, H, N = y
    P = 0.5*pd*pd
    rho = P + pot.V(ph)
    return [pd, -3*H*pd - pot.Vp(ph), -law.fp(rho)*P, H]


def derived(law, pot, y):
    ph, pd, H, N = y
    P = 0.5*pd*pd
    V = pot.V(ph)
    rho = P + V
    pdd = -3*H*pd - pot.Vp(ph)
    Hd = -law.fp(rho)*P
    rhod = -6*H*P
    Hdd = -law.fpp(rho)*rhod*P - law.fp(rho)*pd*pdd
    return dict(phi=ph, phidot=pd, H=H, N=N, a=np.exp(N), P=P, V=V, rho=rho, phiddot=pdd, Hdot=Hd, Hddot=Hdd,
                delta=P + Hd, constraint=3*H*H - law.f(rho), fp=law.fp(rho))


_coef = None


def coeffs():
    """numpy functions A(a,k,H,H1,p), B0(a,k,H,H1,H2,p,p1), Bhl(a,k,c4,c6,Ms)"""
    global _coef
    if _coef is None:
        d = pickle.load(open(os.path.join(HERE, 'y2_coeffs.pkl'), 'rb'))
        a, k = sp.symbols('a k', positive=True)
        H, H1, H2, p, p1 = sp.symbols('H H1 H2 p p1', real=True)
        _coef = dict(A=sp.lambdify((a, k, H, H1, p), d['A'], 'numpy'),
                     B0=sp.lambdify((a, k, H, H1, H2, p, p1), d['B0'], 'numpy'))
    return _coef


def AB(law, pot, y, k):
    d = derived(law, pot, y)
    c = coeffs()
    A = c['A'](d['a'], k, d['H'], d['Hdot'], d['phidot'])
    B = c['B0'](d['a'], k, d['H'], d['Hdot'], d['Hddot'], d['phidot'], d['phiddot'])
    return A, B, d


def rhs_modes(t, Y, law, pot, ks):
    """background (4) + for each k two real solutions (zeta, Pi = A zetadot), scaled: Pi is stored divided by A0 = a^3 (kept raw here)."""
    y = Y[:4]
    out = np.empty_like(Y)
    out[:4] = rhs(t, y, law, pot)
    n = len(ks)
    z = Y[4:4 + 2*n]
    Pi = Y[4 + 2*n:4 + 4*n]
    kk = np.repeat(ks, 2)
    A, B, _ = AB(law, pot, y, kk)
    out[4:4 + 2*n] = Pi/A
    out[4 + 2*n:4 + 4*n] = -B*z
    return out
