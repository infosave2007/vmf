#!/usr/bin/env python3
"""V4: Bianchi I shear with back-reaction, rho_sigma = s0 exp(-6N), in my chi-integrator.
(a) declared scan: shear fraction f_b at the bounce. (b) extra (not in the declaration, added to avoid the objection that data
at the bounce presuppose the bounce): data in the contracting phase at chi = -3 chi0 with phi = -1, shear fraction f_i."""
import json
import numpy as np
from vlib import Gauss, TwoExp, FreeV, TwoSided, run_chi, diag

g = Gauss(0.7, 0.25, 1.0)
out = {'criterion': 'fail = solver failure, or non finite state, or |Friedmann residual|/U0 > 1e-8, or denominator <= 0, or H does not cross zero with Hdot > 0'}
fl = [1e-10, 1e-6, 1e-3, 0.1, 0.5, 0.9, 0.999, 1 - 1e-8]
cc = np.linspace(-5, 5, 100001)
for name, pot in (('well', TwoExp(0.1, 3.0, 4.0)), ('free', FreeV())):
    rows = []
    for f in fl:
        ts = TwoSided(g, pot, 0.5, -5.0, 5.0, f_b=f)
        d = ts.d(cc)
        fin = bool(np.all(np.isfinite(ts.y(cc))))
        res = float(np.max(np.abs(d['res']))/g.U0)
        db = ts.d(0.0); d3 = ts.d(np.array([-3.0, 3.0]))
        ok = ts.ok and fin and res < 1e-8 and np.min(d['den']) > 0 and db['Hdot'][0] > 0
        rows.append({'f_b': f, 'bounce': bool(ok), 'residual/U0': res, 'min den': float(np.min(d['den'])), 'min chidot': float(np.min(d['chidot'])),
                     'Hdot_b': float(db['Hdot'][0]), 'rho_sigma_b/U0': float(db['rho_sigma'][0]/g.U0), 'rho_phi_b/U0': float(db['rho_phi'][0]/g.U0),
                     'Omega_sigma at chi=-3,+3': [float(v) for v in d3['Omega_sigma']],
                     'rho_sigma/rho_phi at chi=-3,+3': [float(a/b) for a, b in zip(d3['rho_sigma'], d3['rho_phi'])],
                     'max Omega_sigma for |chi|>0.01': float(np.max(d['Omega_sigma'][np.abs(cc) > 0.01])),
                     '(K+rho_sigma)/E(chi) - 1 max abs (free only)': float(np.max(np.abs((d['K'] + d['rho_sigma'])/g.E(cc) - 1))) if name == 'free' else None,
                     'N min, N(-5), N(5)': [float(np.min(d['N'])), float(d['N'][0]), float(d['N'][-1])]})
        r = rows[-1]
        print('%s f_b=%-12g bounce=%s res=%.1e Hdot_b=%.4f rs_b/U0=%.3e rphi_b/U0=%.3e Om(-3)=%.3e Om(+3)=%.3e ratio(-3)=%.3e ratio(+3)=%.3e' % (
            name, f, r['bounce'], res, r['Hdot_b'], r['rho_sigma_b/U0'], r['rho_phi_b/U0'], *r['Omega_sigma at chi=-3,+3'], *r['rho_sigma/rho_phi at chi=-3,+3']))
    out[name + '_data_at_bounce'] = rows

# (b) data in contraction
rows = []
pot = TwoExp(0.1, 3.0, 4.0)
c_i = -3.0
for phi_i in (-1.0, 0.0):
    for f in [1e-12, 1e-6, 1e-2, 0.5, 0.99, 1 - 1e-10]:
        E = g.E(c_i) - pot.V(phi_i)
        s0 = f*E; p = np.sqrt(2*(1 - f)*E)
        y0 = np.array([phi_i, p, 0.0, 0.0])
        s = run_chi(g, pot, y0, s0, c_i, 5.0)
        cg = np.linspace(c_i, 5.0, 80001)
        Y = s.sol(cg); d = diag(g, pot, cg, Y, s0)
        res = float(np.max(np.abs(d['res']))/g.U0)
        i0 = np.argmin(np.abs(cg))
        ok = s.success and np.all(np.isfinite(Y)) and res < 1e-8 and np.min(d['den']) > 0 and d['Hdot'][i0] > 0
        rows.append({'phi_i': phi_i, 'f_i': f, 'Omega_sigma_i': float(d['Omega_sigma'][0]), 'bounce': bool(ok), 'residual/U0': res,
                     'rho_sigma_b/U0': float(d['rho_sigma'][i0]/g.U0), 'rho_phi_b/U0': float(d['rho_phi'][i0]/g.U0), 'V_b': float(d['V'][i0]),
                     't_bounce': float(d['t'][i0]), 'e-folds of contraction to bounce': float(d['N'][0] - d['N'][i0]),
                     'Omega_sigma at chi=+3': float(d['Omega_sigma'][np.argmin(np.abs(cg - 3.0))])})
        r = rows[-1]
        print('contraction data phi_i=%g f_i=%-10g Om_i=%.3e bounce=%s res=%.1e rs_b/U0=%.3e rphi_b/U0=%.3e Om(+3)=%.3e' % (phi_i, f, r['Omega_sigma_i'], r['bounce'], res, r['rho_sigma_b/U0'], r['rho_phi_b/U0'], r['Omega_sigma at chi=+3']))
out['well_data_in_contraction_at_chi=-3'] = rows
out['analytic'] = ('H = U\'(chi)/(3 mu^2) depends on chi only; chidot = 3 mu^2 (phidot^2 + 2 rho_sigma)/den(chi) > 0 while den > 0 and matter energy is not zero; '
                   'so chi reaches the minimum of U for any shear. phidot^2/2 + rho_sigma = E(chi) - V(phi) with E(chi) = 3H^2 - U bounded by U0: shear energy at the bounce cannot exceed U0 - V_min.')
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
