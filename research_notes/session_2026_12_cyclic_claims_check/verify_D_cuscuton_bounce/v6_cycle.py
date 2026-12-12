#!/usr/bin/env python3
"""V6: is there a cycle? (1) Gaussian model continued after the bounce (my parameters). (2) hand-made periodic cuscuton
potential (not part of the reported model): does the scale factor grow from cycle to cycle?"""
import json
import numpy as np
from vlib import Gauss, Cos, TwoExp, FreeV, TwoSided, bounce_data, run_chi, diag

out = {}
g = Gauss(0.7, 0.25, 1.0)
for name, pot in (('well', TwoExp(0.1, 3.0, 4.0)), ('free', FreeV())):
    y0, s0 = bounce_data(g, pot, 0.5)
    fw = run_chi(g, pot, y0, 0.0, 0.0, 6.0)
    cc = np.linspace(1e-6, 6.0, 60001)
    Y = fw.sol(cc); d = diag(g, pot, cc, Y, 0.0)
    tt = d['t']; N = d['N']
    i1, i2 = np.searchsorted(tt, 1e4), np.searchsorted(tt, 1e6)
    out['gaussian_' + name] = {'H > 0 for all chi > 0': bool(np.all(d['H'] > 0)), 'chidot > 0': bool(np.all(d['chidot'] > 0)),
                               't at chi = 6': float(tt[-1]), 'a/a_b at t = 1e4, 1e6': [float(np.exp(N[i1])), float(np.exp(N[i2]))],
                               'H at t = 1e4, 1e6': [float(d['H'][i1]), float(d['H'][i2])],
                               'd ln a/d ln t between t = 1e4 and 1e6': float((N[i2] - N[i1])/np.log(tt[i2]/tt[i1])),
                               '3H^2/rho at t = 1e4, 1e6': [float(3*d['H'][i1]**2/g.E(cc[i1])), float(3*d['H'][i2]**2/g.E(cc[i2]))],
                               'number of sign changes of H for chi > 0': int(np.sum(np.diff(np.sign(d['H'])) != 0))}
out['argument'] = ('H = U\'(chi)/(3 mu^2) = (U0 chi/(3 mu^2 chi0^2)) exp(-chi^2/(2 chi0^2)) has the sign of chi; chidot = 3 mu^2 phidot^2/den > 0. '
                   'So H crosses zero exactly once. No turnaround, no second bounce. Late time: a ~ t^(1/6) up to logs (free scalar, H ~ rho).')

# periodic potential
cp = Cos(1.0, 0.5, 0.1, 1.0)
per = 2*np.pi*cp.chi0
for name, pot in (('free', FreeV()), ('well', TwoExp(0.1, 3.0, 4.0))):
    y0, s0 = bounce_data(cp, pot, 0.5)
    ncyc = 8
    fw = run_chi(cp, pot, y0, 0.0, 0.0, ncyc*per)
    cb = np.arange(0, ncyc + 1)*per
    Yb = fw.sol(cb)
    cg = np.linspace(0, ncyc*per, 80001); dg = diag(cp, pot, cg, fw.sol(cg), 0.0)
    out['periodic_' + name] = {'ln a at successive bounces': [float(v) for v in Yb[2]], 'Delta N per cycle': [float(v) for v in np.diff(Yb[2])],
                               't at successive bounces': [float(v) for v in Yb[3]], 'phi at successive bounces': [float(v) for v in Yb[0]],
                               'min den': float(np.min(dg['den'])), 'max |residual|': float(np.max(np.abs(dg['res']))),
                               'H = 0 events (bounces + turnarounds)': int(np.sum(np.diff(np.sign(dg['H'][1:])) != 0))}
out['periodic_note'] = ('free scalar: phidot^2/2 = E(chi) and rho ~ a^-6, so a = (E(0)/E(chi))^(1/6) is a periodic function of chi: Delta N = 0 exactly, gamma = exp(-3 Delta N) = 1. '
                        'With the well the first cycle differs (field leaves the well), then the field is free and Delta N = 0 again.')
out['recurrence'] = 'S_n = gamma S_(n-1) + Delta S contains no quantity of the ODE system (phi, phidot, chi, a). gamma and Delta S are separate inputs.'
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
