#!/usr/bin/env python3
"""v8: long-wavelength scalar modes at the turnaround, without Horava terms (item (ii) of the task, limited scope).
Uses the single-field quadratic action of the cuscuton already established in this repo (D_cuscuton_bounce/d5_quadratic_action.json:
coefficient A and c_s^2(k) in terms of H, Hdot, Hddot, a, k, p = phidot, p1 = phiddot; confirmed by verify_D in Newtonian gauge).
Not rederived here. New here: (a) closed form at H = 0 in terms of g = G_R = F'(E): c_s^2 = [2 q^2 (1 - 2g) - (1 + 2g)]/(3 + 2 q^2),
q = k/(a |phidot|); (b) evaluation along MY cyclic backgrounds for the LQC law and for a screened turnaround with g = 1/4;
(c) WKB growth exponent  int sqrt(max(0, -c_s^2)) (k/a) dt  through the turnaround."""
import json
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from vlib import PotA, Model, LawLQC
out = {}
d5 = json.load(open('../D_cuscuton_bounce/d5_quadratic_action.json'))
H, H1, H2, a, k, p, p1 = sp.symbols('H H1 H2 a k p p1', real=True)
loc = dict(H=H, H1=H1, H2=H2, a=a, k=k, p=p, p1=p1)
cs2 = sp.sympify(d5['cs2_general'], locals=loc); Acoef = sp.sympify(d5['A'], locals=loc)
g, q = sp.symbols('g q', positive=True)
at0 = sp.simplify(cs2.subs(H, 0).subs(H1, -g*p**2/2).subs(k, q*a*p))
target = (2*q**2*(1 - 2*g) - (1 + 2*g))/(3 + 2*q**2)
out['closed form at H = 0'] = {'c_s^2(H=0) from the repo formula': str(sp.factor(at0)), 'minus [2 q^2 (1-2g) - (1+2g)]/(3+2q^2)': str(sp.simplify(at0 - target)),
                               'IR limit': '-(1+2g)/3', 'UV limit': '1-2g', 'unstable band': 'q^2 < (1+2g)/(2(1-2g)) for g < 1/2; all q for g >= 1/2',
                               'g = 1/4 (r = -1/3)': {'IR': -0.5, 'UV': 0.5, 'band edge q': float(np.sqrt(1.5))},
                               'g = 1/3': {'IR': float(-5/9), 'UV': float(1/3), 'band edge q': float(np.sqrt(2.5)), 'in units k/(a sqrt(phidot^2/2))': float(np.sqrt(5.0))},
                               'A at H = 0': str(sp.simplify(Acoef.subs(H, 0).subs(H1, -g*p**2/2)))}
f_cs2 = sp.lambdify((H, H1, H2, a, k, p, p1), cs2, 'numpy'); f_A = sp.lambdify((H, H1, H2, a, k, p, p1), Acoef, 'numpy')

class LawS2:
    def __init__(self, rc=12.0, Et=1.2e-4, g1=0.25):
        self.rc, self.Et, self.g1 = rc, Et, g1
    def F(self, E):
        return E - self.Et*(1 + (1 - self.g1)*(-np.expm1(-(E - self.Et)/self.Et))) - E*(E/self.rc)**4
    def dF(self, E):
        return 1 - (1 - self.g1)*np.exp(np.minimum(-(E - self.Et)/self.Et, 50.0)) - 5*(E/self.rc)**4
    def d2F(self, E):
        return (1 - self.g1)/self.Et*np.exp(np.minimum(-(E - self.Et)/self.Et, 50.0)) - 20*(E/self.rc)**3/self.rc
    def E_bounce(self):
        from scipy.optimize import brentq
        return brentq(self.F, 0.5*self.rc, 1.5*self.rc, xtol=1e-15)
LawLQC.d2F = lambda self, E: -2.0/self.rc + 0*E

def analyse(m, label, window=3.0):
    y0 = m.bounce_state(2.5)
    # settle 3 cycles, then a dense pass through the next turnaround with a limited step
    cyc = m.run(y0, 3, method='DOP853', rtol=1e-12, atol=1e-15, t_max=3e5)
    yb = cyc[-1][1].y_events[0][0].copy(); yb[2] = 0.0
    e_t = lambda t, y: y[2]; e_t.direction = -1; e_t.terminal = True
    s1 = solve_ivp(m.rhs, (0, 3e5), yb, method='DOP853', rtol=1e-12, atol=1e-15, events=[e_t], dense_output=True)
    tt = s1.t[-1]; yt = s1.y_events[0][0]
    s2 = solve_ivp(m.rhs, (tt, tt + window), yt, method='DOP853', rtol=1e-12, atol=1e-15, dense_output=True, max_step=window/4000)
    s0 = solve_ivp(m.rhs, (tt - window, tt), s1.sol(tt - window), method='DOP853', rtol=1e-12, atol=1e-15, dense_output=True, max_step=window/4000)
    T = np.concatenate([s0.t, s2.t[1:]]); Y = np.hstack([s0.y, s2.y[:, 1:]])
    ph, pd, Hh, N, rr = Y
    E, EP = m.E_EP(Y); F1 = m.law.dF(E); F2 = m.law.d2F(E)
    pdd = -3*Hh*pd - m.pot.Vp(ph)
    Hd = -0.5*pd*pd*F1
    Hdd = -pd*pdd*F1 - 0.5*pd*pd*F2*(-3*Hh*pd*pd)
    aa = np.exp(N - yt[3])                                   # a = 1 at the turnaround
    pt = abs(yt[1]); res = {'phidot at turnaround': float(pt), 'G_R at turnaround': float(m.law.dF(m.E_EP(yt)[0])),
                            'chidot/(E+P) at turnaround': float(1 - m.law.dF(m.E_EP(yt)[0])), 'window in time (+-)': window,
                            'e-folds covered by the window': [float(N[0] - yt[3]), float(N[-1] - yt[3])], 'modes': {}}
    i0 = len(s0.t) - 1
    for qv in (0.01, 0.1, 0.5, 1.0, 1.2, 2.0, 10.0):
        kk = qv*pt
        with np.errstate(all='ignore'):
            c2 = f_cs2(Hh, Hd, Hdd, aa, kk, pd, pdd); Ak = f_A(Hh, Hd, Hdd, aa, kk, pd, pdd)
        ok = np.isfinite(c2)
        neg = ok & (c2 < 0)
        integrand = np.where(neg, np.sqrt(np.abs(np.where(ok, c2, 0.0)))*kk/aa, 0.0)
        Ew = float(np.trapezoid(integrand, T))
        res['modes']['q=%g' % qv] = {'c_s^2 at the turnaround (nearest grid point)': float(c2[i0]) if np.isfinite(c2[i0]) else 'not finite (0/0)',
                                     'c_s^2 at turnaround -+ 1e-3 window': [float(np.interp(tt - 1e-3*window, T[ok], c2[ok])), float(np.interp(tt + 1e-3*window, T[ok], c2[ok]))],
                                     'min c_s^2 in the window': float(np.nanmin(c2[ok])), 'max c_s^2 in the window': float(np.nanmax(c2[ok])),
                                     'time with c_s^2 < 0': float(np.sum(np.diff(T)[neg[:-1]])),
                                     'WKB growth exponent through the turnaround': Ew, 'growth factor exp(E)': float(np.exp(Ew)),
                                     'min A/a^3 (ghost-free if > 0)': float(np.nanmin((Ak/aa**3)[np.isfinite(Ak)]))}
    out[label] = res
    print(label, json.dumps(res)[:1800], flush=True)

fit = json.load(open('v2b_scans.json'))['fit_to_73.4161']
potA = lambda: PotA(sigma=fit['A contrast 1e3']['sigma_star'])
analyse(Model(potA(), law=LawLQC()), 'LQC law, potential A fitted (73.4 e-folds)')
analyse(Model(PotA(P=7.0), law=LawLQC()), 'LQC law, potential A, P = 7 (0.87 e-folds)')
for Etf in (1e-5, 1e-4, 3e-4):
    analyse(Model(potA(), law=LawS2(Et=Etf*12.0)), 'screened law g = 1/4, Et = %g rho_c, potential A' % Etf)
for g1 in (0.5, 0.9):
    analyse(Model(potA(), law=LawS2(Et=1e-4*12.0, g1=g1)), 'screened law g = %g, Et = 1e-4 rho_c, potential A' % g1)
out['Horava terms: scaling only (not recomputed)'] = ('builder H gives the extra gradient term B_HL = 16 k^4 (M^2 a^2 c4 + c6 k^2)/(M^4 a^3); relative to the cuscuton gradient term it is of order '
    '(k/(a M))^2 and (k/(a M))^4. The unstable band is at k/a below about |phidot| at the turnaround, so the correction there is (phidot/M)^2: negligible unless M is as low as sqrt(rho) at the turnaround. '
    'Horava terms act on short waves and cannot remove a long-wavelength band.')
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
