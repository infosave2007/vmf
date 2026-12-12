#!/usr/bin/env python3
"""v4: GR recovery, cuscuton velocity at the turnaround, energy conditions, and the fairness test of a 'screened turnaround'.
General identities (v0): G_F = F/E, G_R = F'(E) = r/(r-1), mu^2 chidot = (1 - F')(E + P).
Consequence used below: chidot > 0 everywhere  <=>  deficit d(E) = E - F(E) = -U is strictly increasing in E.
If the turnaround is at E_t > 0 (F(E_t) = 0) then d(E) >= E_t for all E >= E_t, hence G_F(E) <= 1 - E_t/E."""
import json
import numpy as np
from vlib import PotA, PotB, Model, table, LawLQC, LawScreened
fit = json.load(open('v2b_scans.json'))['fit_to_73.4161']
out = {}
rc = 12.0

# 1. LQC law on my fitted cycles: accuracy of GR on the plateau, chidot at the turnaround, energy conditions
for name, pot in (('A contrast 1e3', PotA(sigma=fit['A contrast 1e3']['sigma_star'])), ('A contrast 4000', PotA(sigma=fit['A contrast 4000']['sigma_star'], V_DE=0.003)),
                  ('B', PotB(sigma=fit['B']['sigma_star']))):
    m = Model(pot); y0 = m.bounce_state(2.5)
    cyc = m.run(y0, 3, method='DOP853', rtol=1e-13, atol=1e-15, t_max=3e5, dense=True)
    s1, s2 = cyc[-1]
    t1 = np.linspace(s1.t[0], s1.t[-1], 400001); Y1 = s1.sol(t1)
    t2 = np.linspace(s2.t[0], s2.t[-1], 200001); Y2 = s2.sol(t2)
    T = np.concatenate([t1, t2]); Y = np.hstack([Y1, Y2])
    E, EP = m.E_EP(Y); K = 0.5*Y[1]**2; V = pot.V(Y[0])
    GF = m.law.F(E)/np.where(E > 0, E, np.nan); GR = m.law.dF(E)
    chid = (1 - GR)*EP                                         # mu = 1
    plateau = (K < V) & (T < s1.t[-1])
    i_t = len(t1) - 1                                          # turnaround
    Hd = -0.5*EP*GR
    nec_eff = Hd > 0
    dN = np.diff(Y[3]); dt = np.diff(T)
    o = {'Delta_N': float(Y[3, -1] - Y[3, 0]),
         'E/rho_c on the plateau: start, middle, end': [float(E[plateau][0]/rc), float(E[plateau][len(E[plateau])//2]/rc), float(E[plateau][-1]/rc)],
         '1 - G_F on the plateau: start, middle, end': [float(1 - GF[plateau][0]), float(1 - GF[plateau][len(E[plateau])//2]), float(1 - GF[plateau][-1])],
         '1 - G_R on the plateau: start, middle, end': [float(1 - GR[plateau][0]), float(1 - GR[plateau][len(E[plateau])//2]), float(1 - GR[plateau][-1])],
         'digits of GR on the plateau (-log10(1-G_F) in the middle)': float(-np.log10(1 - GF[plateau][len(E[plateau])//2])),
         'turnaround: E, K, V, E+P': [float(E[i_t]), float(K[i_t]), float(V[i_t]), float(EP[i_t])],
         'turnaround: chidot = (1-F1)(E+P)': float(chid[i_t]), 'min chidot on the dense grid': float(chid.min()),
         'turnaround: Hdot, GR value -EP/2': [float(Hd[i_t]), float(-EP[i_t]/2)],
         'turnaround: rho+3p of matter (SEC > 0 means satisfied)': float(4*K[i_t] - 2*V[i_t]),
         'chidot near turnaround / dt^2 (fit on +-0.5 time units)': None,
         'matter NEC: min(E+P)': float(EP.min()),
         'effective NEC violated (Hdot > 0): e-folds (abs), time fraction, E/rho_c threshold': [float(np.sum(np.abs(dN)[nec_eff[:-1]])), float(np.sum(dt[nec_eff[:-1]])/np.sum(dt)), float(E[nec_eff].min()/rc)],
         'min phidot, max phidot': [float(Y[1].min()), float(Y[1].max())]}
    # quadratic behaviour of chidot near the turnaround
    tt = s1.t[-1] + np.linspace(-0.5, 0.0, 2001); Yt = s1.sol(tt); Et, EPt = m.E_EP(Yt)
    ch = (1 - m.law.dF(Et))*EPt
    c2 = np.polyfit(tt - s1.t[-1], ch, 2)
    o['chidot near turnaround / dt^2 (fit on +-0.5 time units)'] = [float(c) for c in c2]
    out['LQC law, ' + name] = o
    print(name, json.dumps(o)[:1500])

# 2. fairness test: screened turnaround
class LawS2:
    """F = E - d(E) - E (E/rc)^4,  d = Et [1 + (1 - g1)(1 - exp(-(E - Et)/Et))]:  F(Et) ~ 0, F'(Et) = g1, 1 - F' > 0 everywhere."""
    def __init__(self, rc=12.0, Et=1.2e-8, g1=0.25):
        self.rc, self.Et, self.g1 = rc, Et, g1
    def F(self, E):
        return E - self.Et*(1 + (1 - self.g1)*(-np.expm1(-(E - self.Et)/self.Et))) - E*(E/self.rc)**4
    def dF(self, E):
        return 1 - (1 - self.g1)*np.exp(np.minimum(-(E - self.Et)/self.Et, 50.0)) - 5*(E/self.rc)**4
    def E_bounce(self):
        from scipy.optimize import brentq
        return brentq(self.F, 0.5*self.rc, 1.5*self.rc, xtol=1e-15)

scr = {}
Egrid = np.geomspace(1.0001e-0, 1e8, 4000)
for label, law in (('declared attempt 1: F = E(1-x^4)(1-exp(-(E-Et)/(4Et))), Et = 5e-7 rho_c', LawScreened(rc=rc, n=4, Et=6e-6, q=4.0)),):
    Eg = law.Et*Egrid; Eg = Eg[Eg < 0.9*rc]
    F1 = law.dF(Eg)
    o = {'F1 at the turnaround (G_R)': float(law.dF(law.Et)), 'r at the turnaround from G_R = r/(r-1)': float(law.dF(law.Et)/(law.dF(law.Et) - 1)),
         'max F1 over Et < E < 0.9 rho_c': float(F1.max()), 'chidot sign: min (1 - F1)': float((1 - F1).min()),
         'E/Et where F1 > 1 (chidot < 0)': [float(Eg[F1 > 1].min()/law.Et), float(Eg[F1 > 1].max()/law.Et)] if (F1 > 1).any() else None,
         'G_F at E = 1e-4 rho_c printed %.12f': '%.12f' % float(law.F(1e-4*rc)/(1e-4*rc)), '1 - G_F at 1e-4 rho_c': float(1 - law.F(1e-4*rc)/(1e-4*rc)),
         'G_R at E = 1e-4 rho_c printed %.12f': '%.12f' % float(law.dF(1e-4*rc))}
    for pname, pot in (('A', PotA(sigma=fit['A contrast 1e3']['sigma_star'])),):
        m = Model(pot, law=law); y0 = m.bounce_state(2.5)
        cyc = m.run(y0, 6, method='DOP853', rtol=1e-13, atol=1e-16, t_max=2e4)
        rows = table(m, cyc, y0)
        o['cycle on potential ' + pname] = {'Delta_N': [r.get('Delta_N') for r in rows], 'E_turn/Et': [r.get('E_turn', np.nan)/law.Et for r in rows],
                                            'chidot/(E+P) at turnaround = 1 - F1': [1 - r.get('F1_turn', np.nan) for r in rows],
                                            'max_abs_residual': max(r.get('max_abs_residual', 0) for r in rows), 'status': rows[-1].get('status', 'ok'),
                                            'V at turnaround': [float(pot.V(r['phi_turn'])) if 'phi_turn' in r else None for r in rows]}
        # min chidot along the last cycle
        good = [c for c in cyc if c[1] is not None and c[1].status == 1]
        if good:
            Y = np.hstack([good[-1][0].y, good[-1][1].y]); E, EP = m.E_EP(Y)
            ch = (1 - law.dF(E))*EP
            o['cycle on potential ' + pname]['min chidot over the last cycle (solver steps)'] = float(ch.min())
            o['cycle on potential ' + pname]['min of 1 - F1 along the last cycle'] = float((1 - law.dF(E)).min())
    scr[label] = o
    print(label, json.dumps(o)[:1500])
scr['note'] = 'attempt 1 violates chidot > 0 in a window (F1 > 1), as the monotonic-deficit argument predicts; attempt 2 is in v4b_screened.py'
out['screened turnaround'] = scr
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
