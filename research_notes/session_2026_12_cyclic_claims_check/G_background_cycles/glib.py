#!/usr/bin/env python3
"""Shared model for task G (background cycles). M_Pl = 1, c = 1. No file output.

Cuscuton clock: periodic extension of the repo function (same parametrisation as dlib.py kind 'repo'
and as arXiv 2609.35222 eq. (theta_hubble), (rho_theta)):
    E = rho_total = rho_c sin^2(theta/2),   H = -H_m sin(theta),   rho_c = 12 H_m^2,
    dtheta/dt = (rho + p)_total / (2 H_m).
Bounce: theta = pi (mod 2 pi). Turnaround: theta = 0 (mod 2 pi), where rho_total = 0.
Matter: canonical scalar phi with periodic V(phi), optional radiation rho_r (state variable, with an
optional reheating source Gamma * phidot^2), optional Bianchi I shear rho_s = S0 exp(-6 N).
State y = [phi, phidot, theta, N, rho_r].
"""
import numpy as np
from scipy.integrate import solve_ivp

TWO_PI = 2*np.pi


class Pot:
    """V = V_DE [1 + sigma f_r(x)] - V0 exp(kappa (cos x - 1)),  x = 2 pi phi / P,
    f_r(x) = atan2(r sin x, 1 - r cos x) = sum_k r^k sin(k x)/k (smooth periodic sawtooth)."""
    def __init__(self, V_DE=0.003, P=12.0, r=0.9, sigma=0.30, V0=0.6, kappa=150.0):
        self.V_DE, self.P, self.r, self.sigma, self.V0, self.kappa = V_DE, P, r, sigma, V0, kappa
        self.w = TWO_PI/P

    def _f(self, x):
        r = self.r
        s, c = np.sin(x), np.cos(x)
        d = 1 - 2*r*c + r*r
        f = np.arctan2(r*s, 1 - r*c)
        fp = r*(c - r)/d
        fpp = -r*s*(1 - r*r)/d**2
        return f, fp, fpp

    def V(self, ph):
        x = self.w*ph
        f, _, _ = self._f(x)
        return self.V_DE*(1 + self.sigma*f) - self.V0*np.exp(self.kappa*(np.cos(x) - 1))

    def Vp(self, ph):
        x = self.w*ph
        _, fp, _ = self._f(x)
        e = np.exp(self.kappa*(np.cos(x) - 1))
        return self.w*(self.V_DE*self.sigma*fp + self.V0*self.kappa*np.sin(x)*e)

    def Vpp(self, ph):
        x = self.w*ph
        _, _, fpp = self._f(x)
        e = np.exp(self.kappa*(np.cos(x) - 1))
        return self.w**2*(self.V_DE*self.sigma*fpp + self.V0*self.kappa*e*(np.cos(x) - self.kappa*np.sin(x)**2))


class Model:
    def __init__(self, pot, Hm=1.0, Gamma0=0.0, Gpow=4, S0=0.0):
        self.pot, self.Hm, self.rc = pot, Hm, 12*Hm*Hm
        self.Gamma0, self.Gpow, self.S0 = Gamma0, Gpow, S0

    def H(self, th):
        return -self.Hm*np.sin(th)

    def E(self, th):
        return self.rc*np.sin(th/2)**2

    def Gamma(self, th):
        if self.Gamma0 == 0.0:
            return 0.0*th
        return self.Gamma0*np.sin(th/2)**(2*self.Gpow)       # = Gamma0 (rho_total/rho_c)^Gpow

    def rhs(self, t, y):
        ph, pd, th, N, rr = y
        H = self.H(th)
        G = self.Gamma(th)
        rs = self.S0*np.exp(-6*N) if self.S0 else 0.0
        S = pd*pd + (4.0/3.0)*rr + 2*rs
        return [pd, -3*H*pd - self.pot.Vp(ph) - G*pd, S/(2*self.Hm), H, -4*H*rr + G*pd*pd]

    def bounce_state(self, phi_b, rr=0.0, theta=np.pi, N=0.0):
        """State at a bounce (or at any theta): phidot > 0 from the constraint."""
        rs = self.S0*np.exp(-6*N) if self.S0 else 0.0
        K = self.E(theta) - self.pot.V(phi_b) - rr - rs
        if K <= 0:
            raise ValueError('no kinetic energy left: K = %g' % K)
        return np.array([phi_b, np.sqrt(2*K), theta, N, rr])

    def residual(self, y):
        ph, pd, th, N, rr = y
        rs = self.S0*np.exp(-6*N) if self.S0 else 0.0
        return 0.5*pd*pd + self.pot.V(ph) + rr + rs - self.E(th)

    def run(self, y0, n_cycles, t_max=1e7, rtol=1e-11, atol=1e-13, dense=False, max_step=np.inf):
        """Integrate until theta has advanced by 2 pi n_cycles. Events: bounces, turnarounds, phidot = 0."""
        th_end = y0[2] + TWO_PI*n_cycles
        e_end = lambda t, y: y[2] - th_end
        e_end.terminal, e_end.direction = True, 1
        e_b = lambda t, y: np.cos(y[2]/2)          # bounce: theta = pi mod 2 pi
        e_t = lambda t, y: np.sin(y[2]/2)          # turnaround: theta = 0 mod 2 pi
        e_p = lambda t, y: y[1]                    # phidot = 0
        s = solve_ivp(self.rhs, (0.0, t_max), y0, method='DOP853', rtol=rtol, atol=atol,
                      events=[e_end, e_b, e_t, e_p], dense_output=dense, max_step=max_step)
        return s


def cycle_table(model, s):
    """Per-cycle numbers from a run that started at a bounce."""
    tb = list(s.t_events[1]); yb = [np.array(v) for v in s.y_events[1]]
    if len(s.t_events[0]):
        tb.append(s.t_events[0][0]); yb.append(np.array(s.y_events[0][0]))
    # drop duplicates of the end event
    T = [0.0]; Y = [s.y[:, 0]]
    for t_, y_ in zip(tb, yb):
        if t_ - T[-1] > 1e-9:
            T.append(t_); Y.append(y_)
    rows = []
    for i in range(1, len(T)):
        rows.append({'cycle': i, 't_bounce': float(T[i]), 'period': float(T[i]-T[i-1]), 'Delta_N': float(Y[i][3]-Y[i-1][3]),
                     'phi_b mod P': float(np.mod(Y[i][0], model.pot.P)), 'Delta_phi/P': float((Y[i][0]-Y[i-1][0])/model.pot.P),
                     'phidot_b': float(Y[i][1]), 'rho_r_b': float(Y[i][4])})
    return rows
