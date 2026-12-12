#!/usr/bin/env python3
"""X3: what is in this universe? Passive radiation through the cycle, entropy bookkeeping, and a phenomenological
reheating term Gamma * phidot^2 switched on near the bounce: Gamma = Gamma0 (rho_total/rho_c)^4.
State per cycle: [phi, phidot, theta, N, Q] with Q = rho_r exp(4 N) (comoving radiation energy; N reset to 0 at each bounce).
Model: tuned attempt 2 (sigma_star from g2c_scans.json)."""
import json, time
import numpy as np
from scipy.integrate import solve_ivp
from glib import Pot, TWO_PI

SIG_STAR = json.load(open('g2c_scans.json'))['tuned_to_73.4161']['sigma_star']
TUNED = dict(V_DE=0.003, P=12.0, r=0.9, sigma=SIG_STAR, V0=0.6, kappa=20.0)
Hm, rc = 1.0, 12.0

def one_cycle(pot, phi_b, rr_b, Gamma0, Gpow=4, rtol=1e-12, atol=1e-14, t_max=6e4, sample=False):
    """From a bounce (theta = pi) to the next bounce (theta = 3 pi)."""
    K = rc - pot.V(phi_b) - rr_b
    if K <= 0:
        return {'error': 'no kinetic energy at the bounce'}
    y0 = [phi_b, np.sqrt(2*K), np.pi, 0.0, rr_b]
    def rhs(t, y):
        ph, pd, th, N, Q = y
        H = -Hm*np.sin(th)
        G = Gamma0*np.sin(th/2)**(2*Gpow) if Gamma0 else 0.0
        rr = Q*np.exp(-4*N)
        return [pd, -3*H*pd - pot.Vp(ph) - G*pd, (pd*pd + 4*rr/3)/(2*Hm), H, G*pd*pd*np.exp(4*N)]
    e_end = lambda t, y: y[2] - 3*np.pi
    e_end.terminal, e_end.direction = True, 1
    e_p = lambda t, y: y[1]
    e_t = lambda t, y: y[2] - TWO_PI
    s = solve_ivp(rhs, (0, t_max), y0, method='DOP853', rtol=rtol, atol=[atol, atol, atol, atol, 1e-30], events=[e_end, e_p, e_t], dense_output=sample)
    if not len(s.t_events[0]):
        return {'error': 'cycle not completed by t_max', 'phidot sign changes': int(len(s.t_events[1])), 'theta/2pi': float(s.y[2, -1]/TWO_PI), 'N': float(s.y[3, -1]),
                'phi mod P': float(np.mod(s.y[0, -1], pot.P)), 'H': float(-Hm*np.sin(s.y[2, -1]))}
    ph, pd, th, N, Q = s.y
    rr = Q*np.exp(-4*N); Kk = 0.5*pd*pd; V = pot.V(ph); E = rc*np.sin(th/2)**2
    res = Kk + V + rr - E
    ye = s.y_events[0][0]
    # e-folds of radiation domination on the expanding side (rho_r > K and rho_r > |V|), by trapezoid on solver steps
    exp_side = th < TWO_PI
    dom = exp_side & (rr > Kk) & (rr > np.abs(V))
    N_rad = float(np.sum(np.diff(N)[dom[:-1] & dom[1:]]))
    out = {'Delta_N': float(ye[3]), 'period': float(s.t_events[0][0]), 'phi_b_next mod P': float(np.mod(ye[0], pot.P)), 'Delta_phi/P': float((ye[0]-phi_b)/pot.P),
           'rho_r at start bounce': float(rr_b), 'Q at end (comoving radiation energy, a=1 at the start bounce)': float(ye[4]),
           'rho_r at next bounce': float(ye[4]*np.exp(-4*ye[3])), 'log10 rho_r at next bounce': float(np.log10(max(ye[4], 1e-300)) - 4*ye[3]/np.log(10)),
           'max rho_r/rho_total on the expanding side': float(np.max((rr/np.maximum(E, 1e-300))[exp_side & (E > 1e-9)])),
           'max rho_r (reheating density)': float(rr.max()), 'e-folds of radiation domination': N_rad,
           'phidot sign changes': int(len(s.t_events[1])), 'min phidot': float(pd.min()), 'max_abs_residual': float(np.max(np.abs(res))),
           'N at turnaround': float(s.y_events[2][0][3]) if len(s.t_events[2]) else None,
           'Q at turnaround': float(s.y_events[2][0][4]) if len(s.t_events[2]) else None}
    out['_next'] = (float(np.mod(ye[0], pot.P)), out['rho_r at next bounce'])
    return out

def many(pot, phi_b, rr_b, Gamma0, n):
    rows = []
    for i in range(n):
        r = one_cycle(pot, phi_b, rr_b, Gamma0)
        nxt = r.pop('_next', None)
        r['cycle'] = i + 1
        rows.append(r)
        if nxt is None:
            break
        phi_b, rr_b = nxt
    return rows

out = {'tuned_model': TUNED}
pot = Pot(**TUNED)
t0 = time.time()
# 1. passive radiation, no reheating
rows = many(pot, 1.675046268, 1e-3*rc, 0.0, 4)
pas = []
for r in rows:
    pas.append({'cycle': r['cycle'], 'Delta_N': r['Delta_N'], 'rho_r start': r['rho_r at start bounce'], 'log10 rho_r at next bounce': r['log10 rho_r at next bounce'],
                'Q_end/Q_start (comoving energy conserved?)': r['Q at end (comoving radiation energy, a=1 at the start bounce)']/r['rho_r at start bounce'] if r['rho_r at start bounce'] > 0 else None,
                'dilution exp(-4 Delta_N)': '10^%.3f' % (-4*r['Delta_N']/np.log(10)), 'entropy density ratio s_next/s = exp(-3 Delta_N)': '10^%.3f' % (-3*r['Delta_N']/np.log(10)),
                'max rho_r/rho_total (expanding side)': r['max rho_r/rho_total on the expanding side'], 'e-folds of radiation domination': r['e-folds of radiation domination'],
                'max_abs_residual': r['max_abs_residual']})
out['passive_radiation_1e-3_of_rho_c'] = {'cycles': pas,
    'entropy_production': 'none: the equations contain no dissipative term; rho_r a^4 is constant, comoving entropy is constant, Delta S per cycle = 0',
    'recurrence': 'S_n = gamma S_(n-1) + u with u = 0: S_n = gamma^n S_0. gamma = 2.23e-96 multiplies whatever passive radiation was put in by hand; after one cycle nothing is left and nothing is made.'}
# 2. reheating scan
reh = {}
for G0 in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
    rows = many(pot, 1.675046268, 0.0, G0, 8)
    last = rows[-1]
    done = [r for r in rows if 'Delta_N' in r]
    summ = {'cycles completed': len(done), 'failure': None if len(done) == len(rows) else rows[-1]}
    if done:
        dN = [r['Delta_N'] for r in done]
        summ.update({'Delta_N per cycle': dN, 'phi_b sequence': [r['phi_b_next mod P'] for r in done],
                     'Delta_phi/P': [r['Delta_phi/P'] for r in done],
                     'rho_r at start bounce (carried from the previous cycle)': [r['rho_r at start bounce'] for r in done],
                     'max rho_r (reheating density) per cycle': [r['max rho_r (reheating density)'] for r in done],
                     'max rho_r/rho_total on the expanding side': [r['max rho_r/rho_total on the expanding side'] for r in done],
                     'e-folds of radiation domination': [r['e-folds of radiation domination'] for r in done],
                     'comoving radiation energy made per cycle Q': [r['Q at end (comoving radiation energy, a=1 at the start bounce)'] for r in done],
                     'log10 rho_r at next bounce': [r['log10 rho_r at next bounce'] for r in done],
                     'phidot sign changes': [r['phidot sign changes'] for r in done], 'max_abs_residual': max(r['max_abs_residual'] for r in done),
                     'periodic (|Delta_N last - previous| < 1e-6)': bool(len(dN) > 1 and abs(dN[-1]-dN[-2]) < 1e-6)})
    reh['Gamma0=%g' % G0] = summ
out['reheating_scan'] = reh
out['radiation_era_budget'] = {'max e-folds of radiation era for contrast C between reheating density and plateau: ln(C)/4': {('%g' % C): float(np.log(C)/4) for C in (4e3, 1e12, 1e60, 1e104, 1e112)},
                               'needed for 60 e-folds of radiation and matter': 'contrast e^240 = 1e104 (radiation only); real value (1e15 GeV / 2.3 meV)^4 = 1e108 to 1e112',
                               'with contrast 4000': 'at most 2.07 e-folds of radiation era; the 73 e-folds are de Sitter expansion on the plateau, not the 60 + 10 split of Ijjas and Steinhardt'}
out['wall_s'] = time.time()-t0
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
