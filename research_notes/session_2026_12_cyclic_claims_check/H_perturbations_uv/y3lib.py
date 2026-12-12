#!/usr/bin/env python3
"""Two-field ekpyrotic contraction in GR with non-minimal entropic field; modes from Bunch-Davies. M_Pl = 1. No file output.

L = -(dphi)^2/2 - W(phi)(dchi)^2/2 - V,  W = exp(-b (phi - phi_c)),
V = -V_m/cosh(c (phi - phi_e)) + V1 chi W(phi) exp(-(phi - phi_c)^2/(2 w^2)),   V_m = p(1-3p)/2, p = 2/c^2
(so that the scaling solution a = (-t)^p, phi - phi_e = (2/c) ln(-t) reaches the bottom of the well near t = -1).
Perturbation equations: Hamiltonian form of the quadratic action derived in y3a_twofield_action.py (flat gauge).
"""
import os
import pickle
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
_c = pickle.load(open(os.path.join(HERE, 'y3_coeffs.pkl'), 'rb'))
_syms = sp.symbols('a k H phidot chidot W W1 W2 Vp Vc Vpp Vpc Vcc', real=True)
_G = sp.lambdify(_syms, _c['G'], 'numpy')
_M = sp.lambdify(_syms, _c['M'], 'numpy')


class Model:
    def __init__(self, c=5.07, Delta=0.0161, V1=0.0, phi_e=0.0, phi_c=-1.5, w=0.5, Vm_factor=1.0):
        self.c, self.b = c, c*(1 + Delta)
        self.p = 2/c**2
        self.Vm = Vm_factor*self.p*(1 - 3*self.p)/2
        self.V1, self.phi_e, self.phi_c, self.w = V1, phi_e, phi_c, w

    def pot(self, ph, ch):
        c, x = self.c, ph - self.phi_e
        sech = 1/np.cosh(c*x); th = np.tanh(c*x)
        xx = ph - self.phi_c
        # bending term V1 chi F(phi), F = W(phi) * Gaussian, so that the force on chi, V_chi/W, is a Gaussian kick centred at phi_c
        g = np.exp(-xx**2/(2*self.w**2) - self.b*xx) if abs(xx) < 40*self.w else 0.0
        g1 = (-xx/self.w**2 - self.b)*g
        g2 = ((-xx/self.w**2 - self.b)**2 - 1/self.w**2)*g
        V = -self.Vm*sech + self.V1*ch*g
        Vp = self.Vm*c*th*sech + self.V1*ch*g1
        Vpp = self.Vm*c*c*(sech**3 - th*th*sech) + self.V1*ch*g2
        return V, Vp, self.V1*g, Vpp, self.V1*g1, 0.0

    def W(self, ph):
        W = np.exp(-self.b*(ph - self.phi_c))
        return W, -self.b*W, self.b**2*W

    def scaling_state(self, t):
        """(phi, phidot, chi, chidot, N) on the scaling attractor of the pure exponential, t < 0"""
        return np.array([self.phi_e + (1/self.c)*np.log(2*self.Vm*t*t/(self.p*(1 - 3*self.p))), 2/(self.c*t), 0.0, 0.0, self.p*np.log(-t)])

    def bg_rhs(self, t, y):
        ph, pd, ch, cd, N = y
        V, Vp, Vc, Vpp, Vpc, Vcc = self.pot(ph, ch)
        W, W1, W2 = self.W(ph)
        H = -np.sqrt(max((0.5*pd*pd + 0.5*W*cd*cd + V)/3, 0.0))
        return [pd, -3*H*pd - Vp + 0.5*W1*cd*cd, cd, -(3*H + W1*pd/W)*cd - Vc/W, H], (H, V, Vp, Vc, Vpp, Vpc, Vcc, W, W1, W2)

    def rhs(self, t, Y, k):
        """Y = bg(5) + for 2 runs: q(2 complex), pi(2 complex) as real pairs + tensor (h, pih) complex"""
        y = Y[:5]
        d, (H, V, Vp, Vc, Vpp, Vpc, Vcc, W, W1, W2) = self.bg_rhs(t, y)
        a = np.exp(y[4])
        Z = Y[5:].view(np.complex128)
        Gm = _G(a, k, H, y[1], y[3], W, W1, W2, Vp, Vc, Vpp, Vpc, Vcc)
        Mm = _M(a, k, H, y[1], y[3], W, W1, W2, Vp, Vc, Vpp, Vpc, Vcc)
        Kinv = np.array([1/a**3, 1/(W*a**3)])
        out = np.empty_like(Y)
        out[:5] = d
        o = out[5:].view(np.complex128)
        for r in range(2):
            q = Z[4*r:4*r + 2]; pi = Z[4*r + 2:4*r + 4]
            qd = Kinv*(pi - Gm @ q)
            o[4*r:4*r + 2] = qd
            o[4*r + 2:4*r + 4] = Gm.T @ qd - Mm @ q
        h, ph_ = Z[8], Z[9]
        o[8] = ph_/a**3
        o[9] = -a*k*k*h
        return out

    def init_modes(self, t, k):
        y = self.scaling_state(t)
        d, (H, V, Vp, Vc, Vpp, Vpc, Vcc, W, W1, W2) = self.bg_rhs(t, y)
        a = np.exp(y[4])
        Gm = _G(a, k, H, y[1], y[3], W, W1, W2, Vp, Vc, Vpp, Vpc, Vcc)
        Z = np.zeros(10, complex)
        Wd = W1*y[1]
        qf = 1/(a*np.sqrt(2*k)); qfd = (-1j*k/a - H)*qf
        qc = 1/(a*np.sqrt(W)*np.sqrt(2*k)); qcd = (-1j*k/a - H - Wd/(2*W))*qc
        K = np.array([a**3, W*a**3])
        q = np.array([qf, 0]); qd = np.array([qfd, 0])
        Z[0:2] = q; Z[2:4] = K*qd + Gm @ q
        q = np.array([0, qc]); qd = np.array([0, qcd])
        Z[4:6] = q; Z[6:8] = K*qd + Gm @ q
        hh = 2/(a*np.sqrt(2*k))
        Z[8] = hh; Z[9] = a**3*(-1j*k/a - H)*hh
        return np.concatenate([y, Z.view(np.float64)])

    def observables(self, Y, k):
        y = Y[:5]
        d, (H, V, Vp, Vc, Vpp, Vpc, Vcc, W, W1, W2) = self.bg_rhs(0.0, y)
        Z = Y[5:].view(np.complex128)
        pd, cd = y[1], y[3]
        sd2 = pd*pd + W*cd*cd
        R2, S2 = [], []
        for r in range(2):
            qf, qc = Z[4*r], Z[4*r + 1]
            R = (H/sd2)*(pd*qf + W*cd*qc)
            S = np.sqrt(W)*(pd*qc - cd*qf)/np.sqrt(sd2)
            R2.append(abs(R)**2); S2.append(abs(S)**2)
        f = k**3/(2*np.pi**2)
        return dict(P_R_from_phi_vacuum=f*R2[0], P_R_from_chi_vacuum=f*R2[1], P_R=f*(R2[0] + R2[1]), P_S=f*(S2[0] + S2[1]),
                    P_T=2*f*abs(Z[8])**2, H=H, phi=y[0], theta=float(np.arctan2(np.sqrt(W)*cd, -pd)), eps=float(0.5*sd2/H**2), N=y[4])

    def run_mode(self, k, phi_marks, kt_start=200.0, rtol=1e-9):
        t0 = -kt_start/k
        Y0 = self.init_modes(t0, k)
        res = {}
        Y, t = Y0, t0
        for name, phm in phi_marks:
            ev = lambda t_, Y_, k_: Y_[0] - phm
            ev.terminal = True; ev.direction = -1
            s = solve_ivp(self.rhs, (t, 1e4), Y, args=(k,), method='DOP853', rtol=rtol, atol=self._atol(Y0), events=ev)
            if s.status != 1:
                raise RuntimeError('mark %s not reached: %s' % (name, s.message))
            Y, t = s.y[:, -1].copy(), s.t[-1]
            o = self.observables(Y, k)
            o['t'] = float(t)
            res[name] = o
        return res

    @staticmethod
    def _atol(Y0):
        """per-component absolute tolerance: each mode variable is compared with the natural size of its own type
        (q_phi, q_chi, pi_phi, pi_chi differ by many orders of magnitude because W = Omega^2 is tiny at early times)"""
        Z = np.abs(Y0[5:].view(np.complex128))
        sc = np.array([Z[0], Z[5], Z[2], Z[7], Z[0], Z[5], Z[2], Z[7], Z[8], Z[9]])
        at = np.empty(len(Y0))
        at[:5] = 1e-13
        at[5:] = np.repeat(1e-11*sc, 2)
        return at

    def background_only(self, phi_stop, t0=-1e4):
        y0 = self.scaling_state(t0)
        ev = lambda t_, y_: y_[0] - phi_stop
        ev.terminal = True; ev.direction = -1
        f = lambda t_, y_: self.bg_rhs(t_, y_)[0]
        s = solve_ivp(f, (t0, 1e4), y0, method='DOP853', rtol=1e-11, atol=1e-13, events=ev, dense_output=True)
        return s


def fit_index(ks, P):
    lk, lp = np.log(ks), np.log(P)
    sl, ic = np.polyfit(lk, lp, 1)
    loc = np.diff(lp)/np.diff(lk)
    return float(sl), float(ic), [float(v) for v in loc]
