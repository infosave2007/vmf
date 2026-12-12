#!/usr/bin/env python3
"""v2d: builder's key background numbers recomputed with my variables and integrator (H dynamical, law form), with the builder's
potential formula re-typed here (not imported):  V = V_DE [1 + sigma atan2(r sin x, 1 - r cos x)] - V0 exp(kappa (cos x - 1)), x = 2 pi phi/P.
Plus one high-precision cross-check of my own low-Delta-N cycle with an mpmath Taylor integrator (30 digits)."""
import json, time
import numpy as np
import mpmath as mp
from vlib import PotA, Model, table

class PotG:
    def __init__(self, V_DE=0.003, P=12.0, r=0.9, sigma=0.30, V0=0.6, kappa=20.0):
        self.V_DE, self.P, self.r, self.sigma, self.V0, self.kappa = V_DE, P, r, sigma, V0, kappa
        self.w = 2*np.pi/P
    def V(self, ph):
        x = self.w*ph
        return self.V_DE*(1 + self.sigma*np.arctan2(self.r*np.sin(x), 1 - self.r*np.cos(x))) - self.V0*np.exp(self.kappa*(np.cos(x) - 1))
    def Vp(self, ph):
        x = self.w*ph; r = self.r; c = np.cos(x); s = np.sin(x)
        fp = r*(c - r)/(1 - 2*r*c + r*r)
        return self.w*(self.V_DE*self.sigma*fp + self.V0*self.kappa*s*np.exp(self.kappa*(c - 1)))
    def Vpp(self, ph, h=1e-5):
        return (self.Vp(ph + h) - self.Vp(ph - h))/(2*h)

out = {}
KW = dict(method='DOP853', rtol=1e-12, atol=1e-14)
def go(pot, phib=1.0, n=5, t_max=3e5):
    m = Model(pot); y0 = m.bounce_state(phib)
    return table(m, m.run(y0, n, t_max=t_max, **KW), y0)

rows = go(PotG(sigma=0.1971359343738837))
out['builder fitted cycle (sigma = 0.1971359343738837, kappa = 20)'] = {'builder': '73.416097...73.416098', 'mine Delta_N per cycle': [r['Delta_N'] for r in rows],
    'N_contraction': rows[-1]['N_contraction'], 'max_abs_residual': max(r['max_abs_residual'] for r in rows), 'min_phidot': min(r['min_phidot'] for r in rows)}
rows = go(PotG(sigma=0.30, kappa=150.0), n=4)
out['builder first attempt (sigma = 0.30, kappa = 150)'] = {'builder': 141.8333, 'mine Delta_N per cycle': [r.get('Delta_N') for r in rows], 'status': rows[-1].get('status', 'ok')}
for s in (0.5, 0.7):
    rows = go(PotG(sigma=s, kappa=150.0), n=2, t_max=3e5)
    out['builder trap (sigma = %g, kappa = 150)' % s] = {'builder': 'field trapped in a side minimum of the plateau, eternal de Sitter', 'mine': rows[-1]}
h = 1e-4
a = go(PotG(sigma=0.1971359343738837*(1 + h)), n=3)[-1]['Delta_N']; b = go(PotG(sigma=0.1971359343738837*(1 - h)), n=3)[-1]['Delta_N']
out['builder dDeltaN/dsigma'] = {'builder': -391.99, 'mine': (a - b)/(2*h*0.1971359343738837)}
for P in (6.0, 6.5):
    rows = go(PotG(P=P), n=30)
    out['builder low-Delta-N background P = %g (sigma = 0.30, kappa = 20)' % P] = {'builder': {6.0: 0.29, 6.5: 0.61}[P], 'mine Delta_N last 3': [r.get('Delta_N') for r in rows[-3:]]}
print(json.dumps(out, indent=1)[:3000])
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)

# mpmath cross-check on my potential A, P = 7 (fixed point from v2c)
fp = json.load(open('v2c_attractor.json'))['A P=7']['fixed point phi_b']
mp.mp.dps = 30
pot = PotA(P=7.0)
V_DE, P_, sig, dl, V0, beta, mm = [mp.mpf(str(float(v))) for v in (pot.V_DE, pot.P, pot.sigma, pot.delta, pot.V0, pot.beta, pot.m)]
w = 2*mp.pi/P_; rc = mp.mpf(12)
def V(ph):
    x = w*ph; s2 = mp.sin(x/2)**2
    return V_DE*(1 + sig*mp.sin(x)/(2*mp.sqrt(s2 + dl**2))) - V0/(1 + beta*s2)**mm
def Vp(ph):
    return mp.diff(V, ph)
def Vp_exact(ph):
    x = w*ph; s2 = mp.sin(x/2)**2; q = s2 + dl**2
    gp = mp.cos(x)/(2*mp.sqrt(q)) - mp.sin(x)**2/(8*q**mp.mpf('1.5'))
    wp = V0*mm*beta*mp.sin(x)/2/(1 + beta*s2)**(mm + 1)
    return w*(V_DE*sig*gp + wp)
def f(t, y):
    ph, pd, H, N = y
    E = pd*pd/2 + V(ph)
    return [pd, -3*H*pd - Vp_exact(ph), -pd*pd*(1 - 2*E/rc)/2, H]
phb = mp.mpf(float(fp))
y0 = [phb, mp.sqrt(2*(rc - V(phb))), mp.mpf(0), mp.mpf(0)]
t0 = time.time()
sol = mp.odefun(f, 0, y0, tol=mp.mpf('1e-22'))
# locate the turnaround and the next bounce from the double-precision run, then refine with a root finder on H(t)
m = Model(pot); yd = m.bounce_state(fp); cyc = m.run(yd, 1, **KW)
t_turn = cyc[0][0].t_events[0][0]; t_b = cyc[0][1].t_events[0][0]
tb = mp.findroot(lambda t: sol(t)[2], mp.mpf(float(t_b)), tol=1e-22)
yb = sol(tb)
E_b = yb[1]**2/2 + V(yb[0])
out['mpmath Taylor cross-check (potential A, P = 7, 30 digits, tol 1e-22)'] = {
    'Delta_N mpmath': mp.nstr(yb[3], 18), 'Delta_N DOP853 (rtol 1e-12)': '%.15g' % float(cyc[0][1].y_events[0][0][3]),
    'period mpmath': mp.nstr(tb, 18), 'period DOP853': '%.15g' % float(t_b),
    'phi_b(next) - P - phi_b(start), mpmath': mp.nstr(yb[0] - P_ - phb, 8),
    'constraint at the next bounce E - rho_c (mpmath)': mp.nstr(E_b - rc, 5), 'wall_s': time.time() - t0}
print(json.dumps(out['mpmath Taylor cross-check (potential A, P = 7, 30 digits, tol 1e-22)'], indent=1))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
