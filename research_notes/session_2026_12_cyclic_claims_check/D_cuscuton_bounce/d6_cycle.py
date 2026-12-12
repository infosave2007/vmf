#!/usr/bin/env python3
"""D6: is the Gaussian cuscuton bounce a cycle? Long forward run, late-time law, and a periodic-potential demonstration."""
import json
import numpy as np
from dlib import Cusc, Well, Free, Background, anchor_state, integrate, derived

D = json.load(open('declared.json'))['own_parameters']
out = {}
cu = Cusc('gauss', mu=D['mu'], chi0=D['chi0'], U0=D['U0'])
for name, pot in (('well', Well(0.5, 2.0)), ('free', Free())):
    bg = Background(cu, pot, -2.0, T=80.0, T_fw=1.0e4)
    tt = np.geomspace(bg.t_b + 1e-3, bg.t_max, 4001)
    d = bg.d(tt)
    tl = np.log(tt[-400:] - bg.t_b); al = np.log(d['a'][-400:])
    out[name] = {'t_bounce': bg.t_b, 'H_min_after_bounce': float(d['H'].min()), 'H_stays_positive': bool((d['H'] > 0).all()),
                 'H(t=1e4)': float(d['H'][-1]), 'chi(t=1e4)': float(d['u'][-1]), 'a(1e4)/a_bounce': float(d['a'][-1]/bg.d(np.array([bg.t_b]))['a'][0]),
                 'late d ln a/d ln t': float(np.polyfit(tl, al, 1)[0]), 'GR value for w=1': 1/3,
                 '3H^2/rho_phi at t=1e4': float(3*d['H'][-1]**2/d['rho_phi'][-1]), 'w_phi(1e4)': float(d['w_phi'][-1]),
                 'max residual': float(np.max(np.abs(d['residual'])))}
out['analytic'] = ('H = U\'(chi)/(3 mu^2) has the sign of chi for the Gaussian, and chidot > 0 always. After the bounce chi > 0 forever, so H > 0 forever: '
                   'exactly one bounce, no turnaround, no recontraction. H -> 0+ only asymptotically.')
# periodic potential demonstration (added after the declaration; illustration only, parameters round and not tuned):
par = dict(mu=1.0, chi0=1.0, Ubar=0.6, Uamp=0.2)
cc = Cusc('cos', **par)
demo = {'parameters': par, 'note': 'U = -Ubar + Uamp (1 - cos(chi/chi0)); minima U=-Ubar at chi = 2 pi n (bounces), maxima U = -Ubar + 2 Uamp < 0 at chi = pi(2n+1) (turnarounds)'}
for name, pot in (('free', Free()), ('well', Well(0.5, 2.0))):
    y0, S0 = anchor_state(cc, pot, 0.5, 0.0)
    ev = lambda t, y, *a: np.sin(y[2]/par['chi0'])       # H = 0 events
    s = integrate(cc, pot, y0, S0, 400.0, events=ev)
    te = s.t_events[0]
    de = derived(cc, pot, s.sol(te), S0)
    kind = ['bounce' if hd > 0 else 'turnaround' for hd in de['Hdot']]
    tt = np.linspace(0, s.t[-1], 200001); dd = derived(cc, pot, s.sol(tt), S0)
    demo[name] = {'n_events': int(len(te)), 'first_events': [{'t': float(t_), 'type': k_, 'ln a': float(n_), 'rho_phi': float(r_), 'phi': float(p_)}
                                                              for t_, k_, n_, r_, p_ in list(zip(te, kind, de['N'], de['rho_phi'], de['phi']))[:12]],
                  'ln a at successive bounces': [float(n_) for n_, k_ in zip(de['N'], kind) if k_ == 'bounce'][:10],
                  'max residual': float(np.max(np.abs(dd['residual']))), 'min den': float(dd['den'].min()), 'min chidot': float(dd['chidot'].min())}
    lb = demo[name]['ln a at successive bounces']
    demo[name]['Delta N per cycle'] = [float(b - a_) for a_, b in zip(lb[:-1], lb[1:])]
demo['conclusion'] = ('A cycle needs a cuscuton potential with alternating negative minima and negative maxima: this is put in by hand. '
                      'With one barotropic component rho(a) is one to one and rho is slaved to chi, so a(t) is strictly periodic: Delta N = 0 per cycle, gamma = 1.')
out['periodic_potential_demo'] = demo
out['recurrence'] = {'gamma_from_ode': False,
                     'reason': 'the reported ODE has one bounce; gamma = exp(-3 Delta N) and Delta S are separate inputs; no entropy variable, no reheating, no dark-energy phase, no turnaround exist in the ODE system',
                     'free_functions': ['V(phi)', 'U(chi)'],
                     'parameters_reported_model': ['mu (redundant: can be absorbed in chi)', 'U0', 'chi0', 'V parameters (at least 2)', 'initial data (phi, phidot or chi)', 'Delta N', 'Delta S'],
                     'NVG_quantities_in_ODE': 'none (W0, lambda, l, m_A do not enter; l appears only in the 1e60 extrapolation)'}
out['bounce_scale'] = {'H_max = U0 exp(-1/2)/(3 mu^2 chi0)': D['U0']*np.exp(-0.5)/(3*D['mu']**2*D['chi0']), 'rho_at_bounce = U0': D['U0'],
                       'Hdot_b = (r/(1-r)) (phidot_b^2/2)': 'set by r = 2U0/(3 mu^4 chi0^2)',
                       'statement': 'the bounce scale is set by U0 and chi0 (with mu), free numbers in Planck units; identifying H_max with c/(2 l) or c/l is an extra assumption'}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1)[:6000])
