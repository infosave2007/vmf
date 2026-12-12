#!/usr/bin/env python3
"""v4b: fairness test, attempt 2 of a screened turnaround with chidot > 0 everywhere.
F = E - d(E) - E (E/rc)^4,  d(E) = Et [1 + (1 - g1)(1 - exp(-(E - Et)/Et))],  g1 = 1/4:
F(Et) = 0 (turnaround at Et > 0), F'(Et) = 1/4 (r = -1/3), 1 - F' = (1 - g1) exp(-(E - Et)/Et) + 5 x^4 > 0 (chidot > 0 everywhere).
The layer Et < E < 40 Et is integrated with a limited step (the free-step run jumps over it: recorded below)."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from vlib import PotA, PotB, Model
fit = json.load(open('v2b_scans.json'))['fit_to_73.4161']
rc = 12.0

class LawS2:
    def __init__(self, rc=12.0, Et=1.2e-8, g1=0.25):
        self.rc, self.Et, self.g1 = rc, Et, g1
    def F(self, E):
        return E - self.Et*(1 + (1 - self.g1)*(-np.expm1(-(E - self.Et)/self.Et))) - E*(E/self.rc)**4
    def dF(self, E):
        return 1 - (1 - self.g1)*np.exp(np.minimum(-(E - self.Et)/self.Et, 50.0)) - 5*(E/self.rc)**4
    def one_minus_dF(self, E):
        # analytic 1 - F' (no cancellation): strictly positive
        return (1 - self.g1)*np.exp(np.minimum(-(E - self.Et)/self.Et, 50.0)) + 5*(E/self.rc)**4
    def E_bounce(self):
        return brentq(self.F, 0.5*self.rc, 1.5*self.rc, xtol=1e-15)

def run_layer(m, y0, ncyc, LF=40.0, t_max=2e4, rtol=1e-12, atol=1e-15):
    """bounce -> (E = LF Et, falling) -> turnaround -> (E = LF Et, rising) -> bounce; limited step inside the layer."""
    law = m.law; Et = law.Et
    eE = lambda t, y: m.E_EP(y)[0] - LF*Et
    e_in = lambda t, y: eE(t, y); e_in.direction = -1; e_in.terminal = True
    e_out = lambda t, y: eE(t, y); e_out.direction = 1; e_out.terminal = True
    e_t = lambda t, y: y[2]; e_t.direction = -1; e_t.terminal = True
    e_b = lambda t, y: y[2]; e_b.direction = 1; e_b.terminal = True
    rows = []; y = np.array(y0, float); t = 0.0
    for c in range(ncyc):
        N0 = y[3]
        # pre-layer stop at E = 2000 LF Et, then a limited step, so that a free step cannot jump over the whole layer
        # (first version without this stop missed the layer at Et = 1e-9 rho_c and merged two cycles into one: recorded)
        e_pre = lambda tt_, yy: m.E_EP(yy)[0] - 2000*LF*Et; e_pre.direction = -1; e_pre.terminal = True
        s = solve_ivp(m.rhs, (t, t + t_max), y, method='DOP853', rtol=rtol, atol=atol, events=[e_pre])
        if s.status != 1: rows.append({'status': 'no pre-layer stop'}); break
        y = s.y_events[0][0]; t = s.t[-1]; res = [np.abs(m.residual(s.y)).max()]
        EPp = m.E_EP(y)[1]; dt_pre = 0.05*np.sqrt(LF*Et*16/(3*EPp**2))
        s = solve_ivp(m.rhs, (t, t + t_max), y, method='DOP853', rtol=rtol, atol=atol, events=[e_in], max_step=dt_pre)
        if s.status != 1: rows.append({'status': 'no layer entry'}); break
        y = s.y_events[0][0]; t = s.t[-1]; res.append(np.abs(m.residual(s.y)).max())
        E, EP = m.E_EP(y); Hl = abs(y[2]); dt = 0.02*Et/(3*Hl*EP)            # step so that E changes by 2 percent of Et at the layer edge
        s = solve_ivp(m.rhs, (t, t + t_max), y, method='DOP853', rtol=rtol, atol=atol, events=[e_t], max_step=dt)
        if s.status != 1: rows.append({'status': 'no turnaround'}); break
        yt = s.y_events[0][0].copy(); t = s.t[-1]; res.append(np.abs(m.residual(s.y)).max())
        Ein, EPin = m.E_EP(s.y); ch_in = (law.one_minus_dF(Ein)*EPin).min(); n_layer = len(s.t)
        Et_turn, EPt = m.E_EP(yt); yt[2] = 0.0
        s = solve_ivp(m.rhs, (t, t + t_max), yt, method='DOP853', rtol=rtol, atol=atol, events=[e_out], max_step=dt)
        if s.status != 1: rows.append({'status': 'no layer exit'}); break
        y = s.y_events[0][0]; t = s.t[-1]; res.append(np.abs(m.residual(s.y)).max())
        s = solve_ivp(m.rhs, (t, t + t_max), y, method='DOP853', rtol=rtol, atol=atol, events=[e_b])
        if s.status != 1: rows.append({'status': 'no bounce'}); break
        y = s.y_events[0][0].copy(); y[2] = 0.0; t = s.t[-1]; res.append(np.abs(m.residual(s.y)).max())
        rows.append({'Delta_N': float(y[3] - N0), 'E_turn/Et': float(Et_turn/Et), 'G_R at turnaround = F1': float(law.dF(Et_turn)),
                     'chidot/(E+P) at turnaround': float(1 - law.dF(Et_turn)), 'chidot at turnaround': float((1 - law.dF(Et_turn))*EPt),
                     'min chidot inside the layer (analytic 1 - F1)': float(ch_in), 'chidot on the plateau at E = 1e-3 rho_c per unit (E+P)': float(law.one_minus_dF(1e-3*law.rc)), 'Hdot at turnaround / (-(E+P)/2)': float(law.dF(Et_turn)),
                     'V at turnaround': float(m.pot.V(yt[0])), 'steps in the layer': n_layer, 'max_abs_residual': float(max(res)),
                     'residual relative to Et': float(max(res)/Et)})
    return rows

out = {}
for Etf in (1e-7, 1e-9):
    law = LawS2(rc=rc, Et=Etf*rc)
    Eg = law.Et*np.geomspace(1.0, 1e9, 6000); Eg = Eg[Eg < 0.9*rc]
    o = {'F1 at Et': float(law.dF(law.Et)), 'r at Et': float(law.dF(law.Et)/(law.dF(law.Et) - 1)), 'max F1 for Et <= E < 0.9 rho_c': float(law.dF(Eg).max()),
         'min (1 - F1), analytic': float(law.one_minus_dF(Eg).min()), '1 - G_F at 1e-4 rho_c': float(1 - law.F(1e-4*rc)/(1e-4*rc)),
         'G_F at 1e-4 rho_c printed %.12f': '%.12f' % float(law.F(1e-4*rc)/(1e-4*rc)), 'bound Et/E at 1e-4 rho_c': Etf/1e-4}
    for pname, pot in (('A fit contrast 1e3', PotA(sigma=fit['A contrast 1e3']['sigma_star'])), ('B fit', PotB(sigma=fit['B']['sigma_star']))):
        m = Model(pot, law=law); y0 = m.bounce_state(2.5)
        rows = run_layer(m, y0, 4)
        o['cycles on ' + pname] = rows
        print(Etf, pname, json.dumps(rows)[:1200], flush=True)
    out['Et = %g rho_c' % Etf] = o
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
out['scaling to 12 digits'] = {
    'theorem': 'chidot > 0 everywhere  <=>  d(E) = E - F(E) strictly increasing; with a turnaround at Et > 0: d >= Et, so 1 - G_F(E) >= Et/E',
    'Et needed for 1 - G_F < 5e-13 at E = 1e-4 rho_c in this family (d <= 1.75 Et)': 'Et < 2.9e-17 rho_c',
    'meaning': 'with contrast 4000 the plateau is at 2.5e-4 rho_c, 1e13 times above Et: the screening does not end the plateau; the scalar energy K + V must first fall to (almost) zero, which needs V <= 0',
    'not integrated': 'Et = 2.9e-17 rho_c: below the rounding error of E = K + V in double precision'}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
