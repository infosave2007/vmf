#!/usr/bin/env python3
"""Verifier mode code: Newtonian gauge system (Phi, f = delta phi) from v5a, integrated together with the background in chi.
Works for any 'cu' object with H(c), den(c), Upp(c), Uppp(c), mu and any potential object."""
import pickle
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from vlib import rhs_chi

_S = pickle.load(open(__file__.replace('vmodes.py', 'v5a_system.pkl'), 'rb'))
_a = sp.Symbol('a', positive=True); _k, _mu = sp.symbols('k mu', positive=True)
_H, _H1, _H2, _p, _p1, _Vpp = sp.symbols('H H1 H2 p p1 Vpp', real=True)
_Ph, _f = sp.symbols('Phi f', real=True)
_bgs = (_a, _H, _H1, _H2, _p, _p1, _k)
Phd_f = sp.lambdify((_Ph, _f) + _bgs, _S['Phd'], 'numpy')
fd_f = sp.lambdify((_Ph, _f) + _bgs, _S['fd'], 'numpy')
zd_f = sp.lambdify((_Ph, _f) + _bgs, _S['zd'], 'numpy')
cs2_f = sp.lambdify(_bgs, _S['cs2'], 'numpy')
c1_f = sp.lambdify(_bgs, _S['c1'], 'numpy')
_P = _p**2/2
A_f = sp.lambdify(_bgs, _a**3*_P*(_k**2/_a**2 + 3*_P)/(_k**2*_H**2/_a**2 + _P*(3*_H**2 + _H1 + _P)), 'numpy')   # literature z^2 (QY), a z^2/2


def bgq(cu, pot, c, y):
    """background quantities at clock value c; y = (phi, p, N, t) arrays"""
    ph, p, N, t = y[0], y[1], y[2], y[3]
    S = p*p
    H = cu.H(c)
    p1 = -3*H*p - pot.Vp(ph)
    if hasattr(cu, 'cdot'):
        cd = cu.cdot(c, S); h = cu.h(c); hp = cu.dh(c)
    else:
        den = cu.den(c)
        cd = 3*cu.mu**2*S/den
        h = cu.Upp(c)/den
        hp = cu.Uppp(c)*3*cu.mu**4/den**2
    H1 = h*S
    H2 = hp*cd*S + h*2*p*p1
    return dict(a=np.exp(N), H=H, H1=H1, H2=H2, p=p, p1=p1, cd=cd, t=t)


def rhs_full(c, y, cu, pot, k):
    b = rhs_chi(c, y[:4], cu, pot, 0.0)
    q = bgq(cu, pot, c, y)
    args = (q['a'], q['H'], q['H1'], q['H2'], q['p'], q['p1'], k)
    out = list(b)
    for i in (4, 6):
        out.append(Phd_f(y[i], y[i + 1], *args)/q['cd'])
        out.append(fd_f(y[i], y[i + 1], *args)/q['cd'])
    return out


def zeta_of(cu, pot, c, y, k, i=4):
    q = bgq(cu, pot, c, y)
    args = (q['a'], q['H'], q['H1'], q['H2'], q['p'], q['p1'], k)
    z = -y[i] - q['H']*y[i + 1]/q['p']
    zd = zd_f(y[i], y[i + 1], *args)
    return z, zd


def init_modes(cu, pot, c, ybg, k, zz):
    """(Phi, f) pairs realising the given list of (zeta, zetadot) at clock value c"""
    q = bgq(cu, pot, c, np.asarray(ybg, float))
    args = (q['a'], q['H'], q['H1'], q['H2'], q['p'], q['p1'], k)
    M = np.array([[-1.0, -q['H']/q['p']], [zd_f(1.0, 0.0, *args), zd_f(0.0, 1.0, *args)]])
    res = []
    for z, zd in zz:
        res.extend(np.linalg.solve(M, np.array([z, zd])).tolist())
    return res


def run_modes(cu, pot, c_from, ybg, c_to, k, zz, rtol=1e-10, atol=1e-13, t_stop=None, method='LSODA'):
    y0 = list(ybg) + init_modes(cu, pot, c_from, ybg, k, zz)
    ev = None
    if t_stop is not None:
        ev = lambda c, y, *a: y[3] - t_stop
        ev.terminal = True
    return solve_ivp(rhs_full, (c_from, c_to), y0, args=(cu, pot, k), method=method, rtol=rtol, atol=atol, dense_output=True, events=ev)


def chi_at_time(sol_dense, c_a, c_b, T):
    return brentq(lambda c: sol_dense(c)[3] - T, c_a, c_b, xtol=1e-13)


def cs2_A(cu, pot, c, ybg, k):
    q = bgq(cu, pot, c, ybg)
    args = (q['a'], q['H'], q['H1'], q['H2'], q['p'], q['p1'], k)
    return cs2_f(*args), A_f(*args), c1_f(*args), q
