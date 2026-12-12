#!/usr/bin/env python3
"""Verifier library (own code). Cuscuton + canonical scalar (+ Bianchi I shear). M_Pl = 1.
Gaussian model integrated with chi as the independent variable; state y = (phi, p = phidot, N = ln a, t)."""
import numpy as np
from scipy.integrate import solve_ivp


class Gauss:
    def __init__(self, mu, U0, chi0):
        self.mu, self.U0, self.chi0 = mu, U0, chi0
        self.r = 2*U0/(3*mu**4*chi0**2)
    def U(self, c):
        return -self.U0*np.exp(-c**2/(2*self.chi0**2))
    def Up(self, c):
        return self.U0*c/self.chi0**2*np.exp(-c**2/(2*self.chi0**2))
    def Upp(self, c):
        return self.U0/self.chi0**2*(1 - c**2/self.chi0**2)*np.exp(-c**2/(2*self.chi0**2))
    def Uppp(self, c):
        x = c/self.chi0
        return self.U0/self.chi0**3*(x**3 - 3*x)*np.exp(-x**2/2)
    def H(self, c):
        return self.Up(c)/(3*self.mu**2)
    def den(self, c):
        return 3*self.mu**4 - 2*self.Upp(c)
    def E(self, c):
        """matter energy (phi + shear) allowed by the constraint: 3H^2 - U"""
        return 3*self.H(c)**2 - self.U(c)


class Cos:
    """periodic cuscuton potential, minima and maxima negative (hand made, for D6 only)"""
    def __init__(self, mu, Ubar, Uamp, chi0):
        self.mu, self.Ubar, self.Uamp, self.chi0 = mu, Ubar, Uamp, chi0
    def U(self, c): return -self.Ubar + self.Uamp*(1 - np.cos(c/self.chi0))
    def Up(self, c): return self.Uamp/self.chi0*np.sin(c/self.chi0)
    def Upp(self, c): return self.Uamp/self.chi0**2*np.cos(c/self.chi0)
    def H(self, c): return self.Up(c)/(3*self.mu**2)
    def den(self, c): return 3*self.mu**4 - 2*self.Upp(c)
    def E(self, c): return 3*self.H(c)**2 - self.U(c)


class TwoExp:
    """V = -2 V0/(exp(-c1 phi) + exp(c2 phi))"""
    def __init__(self, V0, c1, c2):
        self.V0, self.c1, self.c2 = V0, c1, c2
    def _e(self, ph):
        # exponent arguments clipped at 150 to avoid overflow; V is below 1e-65 there
        return np.exp(np.clip(-self.c1*ph, -700, 150)), np.exp(np.clip(self.c2*ph, -700, 150))
    def V(self, ph):
        e1, e2 = self._e(ph)
        return -2*self.V0/(e1 + e2)
    def Vp(self, ph):
        e1, e2 = self._e(ph)
        D = e1 + e2; D1 = -self.c1*e1 + self.c2*e2
        return 2*self.V0*D1/D**2
    def Vpp(self, ph):
        e1, e2 = self._e(ph)
        D = e1 + e2; D1 = -self.c1*e1 + self.c2*e2
        D2 = self.c1**2*e1 + self.c2**2*e2
        return 2*self.V0*(D2/D**2 - 2*D1**2/D**3)


class FreeV:
    def V(self, ph): return 0.0*ph
    def Vp(self, ph): return 0.0*ph
    def Vpp(self, ph): return 0.0*ph


def clockdot(cu, c, S):
    """d(clock)/dt. Default clock is chi itself; a model may define its own clock through cu.cdot(c, S)."""
    if hasattr(cu, 'cdot'):
        return cu.cdot(c, S)
    return 3*cu.mu**2*S/cu.den(c)


def rhs_chi(c, y, cu, pot, s0):
    ph, p, N, t = y
    S = p*p + 2*s0*np.exp(-6*N)
    cd = clockdot(cu, c, S)
    H = cu.H(c)
    return [p/cd, (-3*H*p - pot.Vp(ph))/cd, H/cd, 1.0/cd]


def bounce_data(cu, pot, phi_b, f_b=0.0, c_b=0.0):
    Eb = cu.E(c_b) - pot.V(phi_b)
    s0 = f_b*Eb
    p = np.sqrt(2*(1 - f_b)*Eb)
    return np.array([phi_b, p, 0.0, 0.0]), s0


def run_chi(cu, pot, y0, s0, c_from, c_to, rtol=1e-12, atol=1e-14, method='LSODA'):
    return solve_ivp(rhs_chi, (c_from, c_to), y0, args=(cu, pot, s0), method=method, rtol=rtol, atol=atol, dense_output=True)


def rk4(cu, pot, y0, s0, c_from, c_to, n):
    h = (c_to - c_from)/n
    y = np.array(y0, float); c = c_from
    f = lambda c, y: np.array(rhs_chi(c, y, cu, pot, s0))
    for _ in range(n):
        k1 = f(c, y); k2 = f(c + h/2, y + h/2*k1); k3 = f(c + h/2, y + h/2*k2); k4 = f(c + h, y + h*k3)
        y = y + h/6*(k1 + 2*k2 + 2*k3 + k4); c += h
    return y


def diag(cu, pot, c, y, s0):
    ph, p, N, t = y
    rs = s0*np.exp(-6*N)
    S = p*p + 2*rs
    H = cu.H(c)
    den = cu.den(c)
    cd = 3*cu.mu**2*S/den
    Hd = cu.Upp(c)*S/den
    K = 0.5*p*p; V = pot.V(ph)
    res = 3*H*H - (K + V + cu.U(c) + rs)
    with np.errstate(divide='ignore', invalid='ignore'):
        weff = -1 - 2*Hd/(3*H*H)
        Om = rs/(3*H*H)
    return dict(chi=c, phi=ph, p=p, N=N, t=t, H=H, Hdot=Hd, chidot=cd, den=den, K=K, V=V, rho_phi=K + V, rho_sigma=rs,
                w_phi=(K - V)/(K + V), w_eff=weff, res=res, Omega_sigma=Om, S=S)


class TwoSided:
    """solution on chi in [c_lo, c_hi] from data at c_b"""
    def __init__(self, cu, pot, phi_b, c_lo, c_hi, f_b=0.0, c_b=0.0, **kw):
        self.cu, self.pot = cu, pot
        y0, self.s0 = bounce_data(cu, pot, phi_b, f_b, c_b)
        self.c_b = c_b
        self.bw = run_chi(cu, pot, y0, self.s0, c_b, c_lo, **kw)
        self.fw = run_chi(cu, pot, y0, self.s0, c_b, c_hi, **kw)
        self.ok = bool(self.bw.success and self.fw.success)
    def y(self, c):
        c = np.atleast_1d(np.asarray(c, float))
        out = np.empty((4, c.size))
        m = c < self.c_b
        if m.any(): out[:, m] = self.bw.sol(c[m])
        if (~m).any(): out[:, ~m] = self.fw.sol(c[~m])
        return out
    def d(self, c):
        c = np.atleast_1d(np.asarray(c, float))
        return diag(self.cu, self.pot, c, self.y(c), self.s0)


class RepoLQC:
    """Repo cuscuton function U = -rho^2/rho_c (H^2 = rho (1 - rho/rho_c)/3). Clock s: rho = rho_c/(1+s^2), H = sqrt(rho_c/3) s/(1+s^2).
    mu = 1. chidot = 2 (rho/rho_c) S."""
    def __init__(self, rho_c):
        self.rho_c = rho_c; self.mu = 1.0; self.U0 = rho_c
    def H(self, s): return np.sqrt(self.rho_c/3)*s/(1 + s*s)
    def U(self, s): return -self.rho_c/(1 + s*s)**2
    def E(self, s): return self.rho_c/(1 + s*s)
    def cdot(self, s, S): return 0.5*np.sqrt(3/self.rho_c)*(1 + s*s)*S
    def h(self, s): return (1 - s*s)/(2*(1 + s*s))            # Hdot = h S
    def dh(self, s): return -2*s/(1 + s*s)**2
    def Upp(self, s): return 3*(2/(1 + s*s) - 1)/(4/(1 + s*s))  # 3 (2x - 1)/(4x), x = rho/rho_c, mu = 1
    def den(self, s): return 3 - 2*self.Upp(s)
