#!/usr/bin/env python3
"""V3: own bounce run in the variable chi (declared parameters), RK4 cross-check, |H| growth test,
plus consistency test of the quoted numbers with the inferred set (mu=0.5, U0=0.05, chi0=1)."""
import json
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from vlib import Gauss, TwoExp, FreeV, TwoSided, bounce_data, rk4, run_chi, diag

out = {}
g = Gauss(0.7, 0.25, 1.0)
well = TwoExp(0.1, 3.0, 4.0)

def summarize(ts, cu, label, clo, chi_hi):
    cc = np.linspace(clo, chi_hi, 200001)
    d = ts.d(cc)
    o = {'label': label, 'solver_ok': ts.ok}
    o['t_range'] = [float(d['t'][0]), float(d['t'][-1])]
    o['max |Friedmann residual|'] = float(np.max(np.abs(d['res'])))
    o['max |residual|/U0'] = float(np.max(np.abs(d['res']))/cu.U0)
    o['min denominator'] = float(np.min(d['den']))
    o['min denominator analytic 3mu^4(1-r)'] = 3*cu.mu**4*(1 - cu.r)
    o['min chidot'] = float(np.min(d['chidot']))
    o['chidot > 0 everywhere'] = bool(np.all(d['chidot'] > 0))
    db = ts.d(0.0)
    o['bounce: H, Hdot, phidot, V'] = [float(db['H'][0]), float(db['Hdot'][0]), float(db['p'][0]), float(db['V'][0])]
    o['Hdot_b analytic Upp(0) p_b^2/den(0)'] = float(cu.Upp(0.0)*db['p'][0]**2/cu.den(0.0))
    tw = ts.d(np.array([-cu.chi0, cu.chi0]))
    o['NEC window duration t(chi0) - t(-chi0)'] = float(tw['t'][1] - tw['t'][0])
    o['e-folds across NEC window ln a(chi0) - ln a(-chi0)'] = float(tw['N'][1] - tw['N'][0])
    m = cc < -cu.chi0
    o['w_phi max (whole run)'] = float(np.max(d['w_phi']))
    o['w_phi min (whole run)'] = float(np.min(d['w_phi']))
    o['w_eff max on contraction side outside NEC window'] = float(np.nanmax(d['w_eff'][m]))
    o['w_eff at chi/chi0 = -5,-4,-3,-2,-1.5'] = [float(v) for v in ts.d(np.array([-5, -4, -3, -2, -1.5])*cu.chi0)['w_eff']]
    o['N at ends, min N'] = [float(d['N'][0]), float(d['N'][-1]), float(np.min(d['N']))]
    o['H sign: negative for chi<0, positive for chi>0'] = bool(np.all(d['H'][cc < 0] < 0) and np.all(d['H'][cc > 0] > 0))
    # |H| growth by 15.6 on the contracting side up to max |H| at chi = -chi0
    Hm = abs(cu.H(-cu.chi0))
    c1 = brentq(lambda c: abs(cu.H(c)) - Hm/15.6, -6*cu.chi0, -cu.chi0)
    if c1 >= clo:
        dd = ts.d(np.array([c1, -cu.chi0]))
        dN = float(dd['N'][0] - dd['N'][1])
        o['|H| grows 15.6 times between chi/chi0'] = [c1/cu.chi0, -1.0]
        o['e-folds of contraction in that interval'] = dN
        o['test-shear Omega_sigma factor exp(6 dN)/15.6^2'] = float(np.exp(6*dN)/15.6**2)
        o['rho_sigma/rho_phi factor'] = float(np.exp(6*dN)*dd['rho_phi'][0]/dd['rho_phi'][1])
    return o

clo, chi = -5.0, 5.0
ts = TwoSided(g, well, 0.5, clo, chi)
out['well'] = summarize(ts, g, 'Gaussian + two-exponential well', clo, chi)
tf = TwoSided(g, FreeV(), 0.5, clo, chi)
out['free'] = summarize(tf, g, 'Gaussian + free scalar', clo, chi)
# analytic free scalar check: a^-6 = E(chi)/E(0)
cc = np.linspace(clo, chi, 2001)
out['free']['max |N + ln(E/E0)/6| (analytic law)'] = float(np.max(np.abs(tf.d(cc)['N'] + np.log(g.E(cc)/g.E(0.0))/6)))

# RK4 cross-check of the well run (chi from 0 to -3 and to +3)
y0, s0 = bounce_data(g, well, 0.5)
chk = {}
for cend in (-3.0, 3.0):
    ya = rk4(g, well, y0, s0, 0.0, cend, 20000)
    yb = rk4(g, well, y0, s0, 0.0, cend, 40000)
    yl = ts.y(cend)[:, 0]
    chk[str(cend)] = {'rk4_20000': ya.tolist(), 'rk4_40000': yb.tolist(), 'lsoda': yl.tolist(),
                      'max |rk4_40000 - lsoda|': float(np.max(np.abs(yb - yl))), 'max |rk4_20000 - rk4_40000|': float(np.max(np.abs(ya - yb)))}
out['rk4_cross_check (phi, phidot, ln a, t)'] = chk
# Radau cross-check
tr = TwoSided(g, well, 0.5, clo, chi, method='Radau', rtol=1e-11, atol=1e-13)
out['radau_vs_lsoda max diff at chi=+-5'] = float(max(np.max(np.abs(tr.y(-5.0) - ts.y(-5.0))), np.max(np.abs(tr.y(5.0) - ts.y(5.0)))))

# inferred set for the reported run
gi = Gauss(0.5, 0.05, 1.0)
ti = TwoSided(gi, FreeV(), 0.0, -5.0, 5.0)
oi = summarize(ti, gi, 'inferred reported set, free scalar', -5.0, 5.0)
oi['ceiling r/e'] = gi.r/np.e
oi['quoted'] = {'Hdot_b': 0.05714, 'min denominator': 0.0875, 'ceiling': 0.1962, 'bounce duration': 3.800, 'e-folds for |H| x15.6': 0.429, 'Omega factor': 0.0537}
# analytic NEC window for a free scalar: dt = den dchi/(3 mu^2 * 2 E)
win = quad(lambda c: gi.den(c)/(6*gi.mu**2*gi.E(c)), -1, 1, epsabs=1e-13, epsrel=1e-13)[0]
oi['NEC window analytic (free scalar)'] = win
# alternative definitions of 'bounce duration' for the same set
cc = np.linspace(-5, 5, 400001); dd = ti.d(cc)
Hm = np.max(np.abs(dd['H']))
for frac in (0.5,):
    msk = np.abs(dd['H']) <= 0
out['inferred_set'] = oi
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
