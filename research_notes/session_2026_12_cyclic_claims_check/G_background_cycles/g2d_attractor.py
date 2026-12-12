#!/usr/bin/env python3
"""X2: is the cycle an attractor? Return map of the bounce section (a circle map phi_b -> phi_b'), perturbation tests,
and the low-Delta-N family where the lock is lost. Model: attempt 2 (kappa = 20). sigma_star was tuned in g2c_scans.py."""
import json, time
import numpy as np
from scipy.optimize import brentq
from glib import Pot, Model, cycle_table, TWO_PI

SIG_STAR = json.load(open('g2c_scans.json'))['tuned_to_73.4161']['sigma_star']
TUNED = dict(V_DE=0.003, P=12.0, r=0.9, sigma=SIG_STAR, V0=0.6, kappa=20.0)
out = {'tuned_model': TUNED}
t0 = time.time()

def seq(par, phi_b, n, rtol=1e-12, atol=1e-14, y0=None, t_max=4e5):
    m = Model(Pot(**par))
    y = m.bounce_state(phi_b) if y0 is None else y0
    s = m.run(y, n, rtol=rtol, atol=atol, t_max=t_max)
    rows = cycle_table(m, s)
    return m, s, rows

# (a) circle map on the full circle
m, s, rows = seq(TUNED, 1.0, 6)
phi_star = rows[-1]['phi_b mod P']; dN_star = rows[-1]['Delta_N']; per_star = rows[-1]['period']
grid = np.linspace(0, TUNED['P'], 121)[:-1]
img, dn1, bad = [], [], []
for pb in grid:
    try:
        m_, s_, r_ = seq(TUNED, pb, 2)
        if len(r_) < 2 or len(s_.t_events[3]):
            bad.append(float(pb)); continue
        img.append(r_[0]['phi_b mod P']); dn1.append(r_[0]['Delta_N'])
    except ValueError:
        bad.append(float(pb))
img = np.array(img); dn1 = np.array(dn1)
out['circle_map_tuned'] = {'n_initial_phi_b': len(grid), 'n_failed_or_reversed': len(bad), 'failed_at': bad,
                           'fixed point phi_b*': phi_star, 'Delta_N*': dN_star, 'period*': per_star,
                           'image after ONE cycle: min, max, spread': [float(img.min()), float(img.max()), float(img.max()-img.min())],
                           'first-cycle Delta_N over all starts: min, max': [float(dn1.min()), float(dn1.max())],
                           'statement': 'after ONE cycle the images still spread over 4.08 in phi (starts late on the plateau skip the dark-energy phase once); the iterated map is studied in g2e_circle_map.py: all 120 starts are within 2.4e-9 of the fixed point after 3 cycles. Near the fixed point the slope is exp(-3 Delta N).'}
# (b) perturbations at the bounce and on the plateau
pert = {}
for eps in (1e-6, 1e-3, 1e-1):
    m_, s_, r_ = seq(TUNED, phi_star + eps, 21)
    dN = np.array([r['Delta_N'] for r in r_]); pb = np.array([r['phi_b mod P'] for r in r_]); per = np.array([r['period'] for r in r_])
    pert['phi_b + %g' % eps] = {'cycles': len(r_), 'Delta_N cycle1 - Delta_N*': float(dN[0]-dN_star), 'max |Delta_N - Delta_N*| cycles 2..21': float(np.max(np.abs(dN[1:]-dN_star))),
                                'max |phi_b - phi_b*| cycles 1..21': float(np.max(np.abs(pb-phi_star))), 'max |period - period*| cycles 2..21': float(np.max(np.abs(per[1:]-per_star)))}
# phidot perturbation: state on the limit cycle where K = V (plateau start); scale phidot, re-solve theta on the expanding branch
m, s, rows = seq(TUNED, phi_star, 1)
sd = Model(Pot(**TUNED)).run(m.bounce_state(phi_star), 1, rtol=1e-12, atol=1e-14, dense=True)
tg = np.linspace(0, 200, 200001); Y = sd.sol(tg)
i = np.where(0.5*Y[1]**2 < m.pot.V(Y[0]))[0][0]
yK = Y[:, i].copy()
for eps in (1e-6, 1e-3, 1e-1, -1e-1, 1.0, 10.0):
    y = yK.copy(); y[1] *= (1 + eps)
    E = 0.5*y[1]**2 + m.pot.V(y[0])
    y[2] = TWO_PI - 2*np.arcsin(np.sqrt(E/m.rc))          # expanding branch theta in (pi, 2 pi)
    mm = Model(Pot(**TUNED)); ss = mm.run(y, 20.5 - (y[2]-np.pi)/TWO_PI + 0.0, rtol=1e-12, atol=1e-14, t_max=4e5)
    tb = ss.t_events[1]; yb = ss.y_events[1]
    dN = np.diff([v[3] for v in yb]); pb = np.array([np.mod(v[0], TUNED['P']) for v in yb])
    pert['phidot*(1+%g) at K=V on the plateau' % eps] = {'bounces': len(tb), 'max |Delta_N - Delta_N*| over later full cycles': float(np.max(np.abs(dN-dN_star))) if len(dN) else None,
                                                    'max |phi_b - phi_b*|': float(np.max(np.abs(pb-phi_star))), 'e-folds of the perturbed first plateau minus unperturbed': float(yb[0][3]-Y[3, i]-(rows[0]['Delta_N']-Y[3, i]))}
out['perturbation_tests_tuned'] = pert
# (c) low Delta N family (sigma = 0.30, kappa = 20): short plateau
low = {}
for P in (4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0):
    par = dict(TUNED); par.update(sigma=0.30, P=P)
    m_, s_, r_ = seq(par, 1.0, 80, t_max=2e5)
    dN = np.array([r['Delta_N'] for r in r_]); pb = np.array([r['phi_b mod P'] for r in r_]); dph = np.array([r['Delta_phi/P'] for r in r_])
    # return-map slope at the last point by finite difference
    try:
        h = 1e-5
        a1 = seq(par, pb[-1]+h, 1)[2][0]; a0 = seq(par, pb[-1]-h, 1)[2][0]
        d = (a1['phi_b mod P']-a0['phi_b mod P'])
        d = (d + P/2) % P - P/2
        slope = d/(2*h)
    except Exception as e:
        slope = None
    low['P=%.1f' % P] = {'cycles': len(r_), 'phidot sign changes': int(len(s_.t_events[3])), 'Delta_N first 6': dN[:6].tolist(), 'Delta_N last 6': dN[-6:].tolist(),
                         'mean Delta_N last 40': float(dN[-40:].mean()), 'std Delta_N last 40': float(dN[-40:].std()), 'phi_b last 6': pb[-6:].tolist(),
                         'std phi_b last 40': float(pb[-40:].std()), 'mean Delta_phi/P last 40 (rotation number)': float(dph[-40:].mean()),
                         'return-map slope at last point': slope, 'total net e-folds over all cycles': float(dN.sum()),
                         'max_abs_residual': float(np.max(np.abs(m_.residual(s_.y))))}
out['low_Delta_N_family_sigma0.30'] = low
out['wall_s'] = time.time()-t0
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
