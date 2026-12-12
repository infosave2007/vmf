#!/usr/bin/env python3
"""Verifier library (independent of glib.py). 8 pi G = 1.
General cuscuton law: 3H^2 = F(E), Hdot = -(E+P) F'(E)/2 (derived in v0), H integrated as a dynamical variable,
constraint 3H^2 - F(E) only monitored. State y = [phi, phidot, H, N, rho_r].
E = phidot^2/2 + V + rho_r + S0 e^{-6N} - Kc e^{-2N};  E+P = phidot^2 + 4/3 rho_r + 2 S0 e^{-6N} - 2/3 Kc e^{-2N}.
"""
import numpy as np
from scipy.integrate import solve_ivp


class LawLQC:
    def __init__(self, rc=12.0, n=1):
        self.rc, self.n = rc, n
    def F(self, E):
        return E*(1 - (E/self.rc)**self.n)
    def dF(self, E):
        return 1 - (self.n + 1)*(E/self.rc)**self.n
    def E_bounce(self):
        return self.rc


class LawScreened:
    """F = E (1 - (E/rc)^n) (1 - exp(-(E - Et)/(q Et))): simple zero at Et with F'(Et) = (1 - (Et/rc)^n)/q."""
    def __init__(self, rc=12.0, n=4, Et=6e-6, q=4.0):
        self.rc, self.n, self.Et, self.q = rc, n, Et, q
    def F(self, E):
        return E*(1 - (E/self.rc)**self.n)*(-np.expm1(-(E - self.Et)/(self.q*self.Et)))
    def dF(self, E):
        s = -np.expm1(-(E - self.Et)/(self.q*self.Et))
        ds = np.exp(-(E - self.Et)/(self.q*self.Et))/(self.q*self.Et)
        return (1 - (self.n + 1)*(E/self.rc)**self.n)*s + E*(1 - (E/self.rc)**self.n)*ds
    def E_bounce(self):
        return self.rc


class PotA:
    """Periodic: V = V_DE [1 + sigma g(x)] - V0/(1 + beta sin^2(x/2))^m, x = 2 pi phi/P,
    g = (sin x / 2)/sqrt(sin^2(x/2) + delta^2)."""
    def __init__(self, V_DE=0.012, P=10.0, sigma=0.2, delta=0.15, V0=1.0, beta=100.0, m=3):
        self.V_DE, self.P, self.sigma, self.delta, self.V0, self.beta, self.m = V_DE, P, sigma, delta, V0, beta, m
        self.w = 2*np.pi/P
    def V(self, ph):
        x = self.w*ph; s2 = np.sin(x/2)**2
        g = 0.5*np.sin(x)/np.sqrt(s2 + self.delta**2)
        return self.V_DE*(1 + self.sigma*g) - self.V0/(1 + self.beta*s2)**self.m
    def Vp(self, ph):
        x = self.w*ph; s2 = np.sin(x/2)**2; q = s2 + self.delta**2
        # g = sin x/(2 sqrt(q)), dq/dx = sin x / 2
        gp = 0.5*np.cos(x)/np.sqrt(q) - 0.125*np.sin(x)**2/q**1.5
        wp = self.V0*self.m*self.beta*0.5*np.sin(x)/(1 + self.beta*s2)**(self.m + 1)
        return self.w*(self.V_DE*self.sigma*gp + wp)
    def Vpp(self, ph, h=1e-5):
        return (self.Vp(ph + h) - self.Vp(ph - h))/(2*h)


class PotB:
    """Not periodic: V = V_DE [1 + sigma (sqrt(1 + phi^2/w^2) - 1)] - V0/(1 + phi^2/b^2)^m."""
    def __init__(self, V_DE=0.012, sigma=0.2, w=2.0, V0=1.0, b=0.25, m=3):
        self.V_DE, self.sigma, self.w, self.V0, self.b, self.m = V_DE, sigma, w, V0, b, m
        self.P = None
    def V(self, ph):
        return self.V_DE*(1 + self.sigma*(np.sqrt(1 + ph**2/self.w**2) - 1)) - self.V0/(1 + ph**2/self.b**2)**self.m
    def Vp(self, ph):
        return self.V_DE*self.sigma*ph/(self.w**2*np.sqrt(1 + ph**2/self.w**2)) + self.V0*self.m*2*ph/self.b**2/(1 + ph**2/self.b**2)**(self.m + 1)
    def Vpp(self, ph, h=1e-5):
        return (self.Vp(ph + h) - self.Vp(ph - h))/(2*h)


class Model:
    def __init__(self, pot, law=None, Gamma0=0.0, Gpow=2, S0=0.0, Kc=0.0):
        self.pot = pot; self.law = law if law is not None else LawLQC()
        self.Gamma0, self.Gpow, self.S0, self.Kc = Gamma0, Gpow, S0, Kc
    def E_EP(self, y):
        ph, pd, H, N, rr = y
        rs = self.S0*np.exp(-6*N) if self.S0 else 0.0
        kc = self.Kc*np.exp(-2*N) if self.Kc else 0.0
        E = 0.5*pd*pd + self.pot.V(ph) + rr + rs - kc
        EP = pd*pd + (4.0/3.0)*rr + 2*rs - (2.0/3.0)*kc
        return E, EP
    def rhs(self, t, y):
        ph, pd, H, N, rr = y
        E, EP = self.E_EP(y)
        G = self.Gamma0*(max(E, 0.0)/self.law.rc)**self.Gpow if self.Gamma0 else 0.0
        return [pd, -3*H*pd - self.pot.Vp(ph) - G*pd, -0.5*EP*self.law.dF(E), H, -4*H*rr + G*pd*pd]
    def residual(self, y):
        E, _ = self.E_EP(y)
        return 3*y[2]**2 - self.law.F(E)
    def bounce_state(self, phi_b, rr=0.0, N=0.0, sign=1.0):
        rs = self.S0*np.exp(-6*N) if self.S0 else 0.0
        kc = self.Kc*np.exp(-2*N) if self.Kc else 0.0
        K = self.law.E_bounce() - self.pot.V(phi_b) - rr - rs + kc
        return np.array([phi_b, sign*np.sqrt(2*K), 0.0, N, rr])
    def run(self, y0, n_bounces, t_max=1e8, method='LSODA', rtol=1e-11, atol=1e-13, dense=False):
        """Integrate from a bounce through n_bounces cycles. Each cycle = two legs: bounce -> turnaround (H = 0 going down, terminal)
        and turnaround -> bounce (H = 0 going up, terminal). Returns list of (leg_expansion, leg_contraction or None)."""
        e_t = lambda t, y: y[2]; e_t.direction = -1; e_t.terminal = True
        e_b = lambda t, y: y[2]; e_b.direction = 1; e_b.terminal = True
        e_p = lambda t, y: y[1]
        cycles = []; y = np.array(y0, float); t0 = 0.0
        for i in range(n_bounces):
            s1 = solve_ivp(self.rhs, (t0, t0 + t_max), y, method=method, rtol=rtol, atol=atol, events=[e_t, e_p], dense_output=dense)
            if s1.status != 1:
                cycles.append((s1, None)); break
            t1 = s1.t_events[0][0]; y1 = s1.y_events[0][0].copy(); y1[2] = 0.0
            s2 = solve_ivp(self.rhs, (t1, t1 + t_max), y1, method=method, rtol=rtol, atol=atol, events=[e_b, e_p], dense_output=dense)
            cycles.append((s1, s2))
            if s2.status != 1:
                break
            t0 = s2.t_events[0][0]; y = s2.y_events[0][0].copy(); y[2] = 0.0
        return cycles


def table(model, cycles, y0):
    rows = []; yprev = np.array(y0, float); tprev = 0.0
    for i, (s1, s2) in enumerate(cycles):
        if s2 is None or s2.status != 1:
            s = s1 if s2 is None else s2
            rows.append({'cycle': i + 1, 'status': 'no %s by t = %.4g' % ('turnaround' if s2 is None else 'bounce', s.t[-1]), 'N_end': float(s.y[3, -1]),
                         'H_end': float(s.y[2, -1]), 'phi_end': float(s.y[0, -1]), 'phidot_end': float(s.y[1, -1])})
            break
        yt = s1.y_events[0][0]; yb = s2.y_events[0][0]; tb = s2.t_events[0][0]
        Y = np.hstack([s1.y, s2.y])
        res = np.abs(model.residual(Y))
        Et, EPt = model.E_EP(yt)
        r = {'cycle': i + 1, 'period': float(tb - tprev), 'Delta_N': float(yb[3] - yprev[3]), 'N_expansion': float(yt[3] - yprev[3]),
             'N_contraction': float(yb[3] - yt[3]), 'phi_b': float(yb[0]), 'phidot_b': float(yb[1]), 'rho_r_b': float(yb[4]),
             'phi_turn': float(yt[0]), 'E_turn': float(Et), 'EP_turn': float(EPt), 'F1_turn': float(model.law.dF(Et)),
             'max_abs_residual': float(res.max()), 'n_phidot_zero': int(len(s1.t_events[1]) + len(s2.t_events[1])),
             'min_phidot': float(Y[1].min()), 'max_phidot': float(Y[1].max())}
        if model.pot.P:
            r['phi_b mod P'] = float(np.mod(yb[0], model.pot.P)); r['Delta_phi/P'] = float((yb[0] - yprev[0])/model.pot.P)
        rows.append(r); yprev = yb; tprev = tb
    return rows
