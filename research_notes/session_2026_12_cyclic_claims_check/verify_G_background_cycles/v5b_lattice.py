#!/usr/bin/env python3
"""v5b: 1+1D test-field lattice in an averaged metric, own code. Nx = 64, box L = 20, second-order finite differences.
phi_i'' + 3 H phi_i' - Lap(phi)_i / a^2 + V'(phi_i) = 0,   Hdot = -<E+P> F'(<E>)/2,
<E> = <phidot^2/2 + V> + <(d_x phi)^2>/(2 a^2),  <E+P> = <phidot^2> + <(d_x phi)^2>/(3 a^2).
No metric perturbation: this is the method described in the summary, not numerical relativity."""
import json, sys, time
import numpy as np
from scipy.integrate import solve_ivp
from vlib import PotA, PotB, Model, LawLQC
NX, L = 64, 20.0
dx = L/NX; x = np.arange(NX)*dx
law = LawLQC(); rc = 12.0

def make_rhs(pot):
    def rhs(t, y):
        ph = y[:NX]; pd = y[NX:2*NX]; H = y[2*NX]; N = y[2*NX+1]
        ia2 = np.exp(-2*N)
        lap = (np.roll(ph, 1) + np.roll(ph, -1) - 2*ph)/dx**2
        g2 = np.mean((np.roll(ph, -1) - ph)**2)/dx**2
        E = np.mean(0.5*pd*pd + pot.V(ph)) + 0.5*g2*ia2
        EP = np.mean(pd*pd) + g2*ia2/3
        out = np.empty_like(y)
        out[:NX] = pd; out[NX:2*NX] = -3*H*pd + lap*ia2 - pot.Vp(ph)
        out[2*NX] = -0.5*EP*law.dF(E); out[2*NX+1] = H
        return out
    return rhs

def diag(pot, y):
    ph = y[:NX]; pd = y[NX:2*NX]; N = y[2*NX+1]
    g2 = np.mean((np.roll(ph, -1) - ph)**2)/dx**2
    E = np.mean(0.5*pd*pd + pot.V(ph)) + 0.5*g2*np.exp(-2*N)
    return {'rho_grad': float(0.5*g2*np.exp(-2*N)), 'std_phi': float(np.std(ph)), 'spread_phi': float(ph.max() - ph.min()), 'N': float(N),
            'mean_phi': float(np.mean(ph)), 'residual': float(3*y[2*NX]**2 - law.F(E)), 'comoving_grad2': float(g2)}

def run(pot, phib, A, ncyc, t_max=5e4, rtol=1e-11, atol=1e-14, wall=240.0):
    rhs = make_rhs(pot)
    ph0 = phib + A*np.sin(2*np.pi*x/L)
    g2 = np.mean((np.roll(ph0, -1) - ph0)**2)/dx**2
    K = rc - np.mean(pot.V(ph0)) - 0.5*g2
    y = np.concatenate([ph0, np.full(NX, np.sqrt(2*K)), [0.0, 0.0]])
    recs = [dict(diag(pot, y), cycle=0)]
    e_t = lambda t, yy: yy[2*NX]; e_t.direction = -1; e_t.terminal = True
    e_b = lambda t, yy: yy[2*NX]; e_b.direction = 1; e_b.terminal = True
    t0 = 0.0; start = time.time(); status = 'ok'
    for c in range(ncyc):
        s1 = solve_ivp(rhs, (t0, t0 + t_max), y, method='DOP853', rtol=rtol, atol=atol, events=[e_t])
        if s1.status != 1:
            status = 'no turnaround in cycle %d (N = %.3f, H = %.3g)' % (c + 1, s1.y[2*NX+1, -1], s1.y[2*NX, -1]); break
        y1 = s1.y_events[0][0].copy(); y1[2*NX] = 0.0
        s2 = solve_ivp(rhs, (s1.t[-1], s1.t[-1] + t_max), y1, method='DOP853', rtol=rtol, atol=atol, events=[e_b])
        if s2.status != 1:
            status = 'no bounce in cycle %d' % (c + 1); break
        y = s2.y_events[0][0].copy(); y[2*NX] = 0.0; t0 = s2.t[-1]
        d = diag(pot, y); d['cycle'] = c + 1
        sp = np.concatenate([np.std(s1.y[:NX], axis=0), np.std(s2.y[:NX], axis=0)])
        d['max std_phi inside the cycle'] = float(sp.max()); d['Delta_N'] = d['N'] - recs[-1]['N']
        recs.append(d)
        if time.time() - start > wall:
            status = 'wall time limit after cycle %d' % (c + 1); break
    return recs, status

if __name__ == '__main__':
    mode = sys.argv[1]
    pick = []
    if mode == 'low':
        fl = json.load(open('v5a_floquet.json'))
        used = sorted([r for r in fl['rows'] if 'abs_max_multiplier' in r and 0.1 < r['Delta_N'] < 1.5],
                      key=lambda r: r['gradient energy factor per cycle |l|^2 exp(-2 Delta N)'])
        # v5a found no background predicted to decay; take the weakest, the median and the strongest predicted growth (3 backgrounds, as declared)
        pick = [dict(r, kind='A') for r in (used[0], used[len(used)//2], used[-1])]
        rule = 'from v5a (0.1 < Delta N < 1.5): weakest, median and strongest predicted growth'
        ncyc = 8
    elif mode == 'mid':
        fl = json.load(open('v5c_floquet_mid.json'))
        used = sorted([r for r in fl['rows'] if 'Delta_N' in r and r['factor per cycle |l|^2 exp(-2 Delta N)'] < 1], key=lambda r: -r['factor per cycle |l|^2 exp(-2 Delta N)'])
        pick = [dict(r, kind='A', **{'gradient energy factor per cycle |l|^2 exp(-2 Delta N)': r['factor per cycle |l|^2 exp(-2 Delta N)'],
                                    'pure a^-2 factor per cycle': float(np.exp(-2*r['Delta_N']))}) for r in used[:2]]
        rule = 'added after v5a/v5c (not in the declared plan): the two backgrounds of v5c with predicted factor closest to 1 from below'
        ncyc = 8
    elif mode == 'big':
        fit = json.load(open('v2b_scans.json'))['fit_to_73.4161']
        att = json.load(open('v2c_attractor.json'))
        par = dict(sigma=fit['A contrast 1e3']['sigma_star'])
        m = Model(PotA(**par)); y0 = m.bounce_state(2.5); cyc = m.run(y0, 3, method='DOP853', rtol=1e-12, atol=1e-14, t_max=3e5)
        phib = float(np.mod(cyc[-1][1].y_events[0][0][0], 10.0))
        pick = [{'kind': 'A', 'par': par, 'phi_b': phib, 'Delta_N': 73.4161, 'abs_max_multiplier': None,
                 'gradient energy factor per cycle |l|^2 exp(-2 Delta N)': None, 'pure a^-2 factor per cycle': float(np.exp(-2*73.4161))}]
        rule = 'fitted 73.4161 e-fold cycle of potential A, started on the settled cycle'
        ncyc = 3
    out = {'selection rule': rule, 'runs': {}}
    for r in pick:
        pot = PotA(**r['par']) if r['kind'] == 'A' else PotB(**r['par'])
        key = '%s %s' % (r['kind'], json.dumps(r['par']))
        out['runs'][key] = {'Delta_N background': r['Delta_N'], 'test-mode multiplier |l_max|': r['abs_max_multiplier'],
                            'predicted factor per cycle (k -> 0)': r['gradient energy factor per cycle |l|^2 exp(-2 Delta N)'],
                            'pure a^-2 factor per cycle': r['pure a^-2 factor per cycle'], 'amplitudes': {}}
        for A in (1e-5, 1e-3, 1e-2, 1e-1):
            recs, status = run(pot, r['phi_b'], A, ncyc, t_max=3e5 if mode == 'big' else 5e4)
            g = [d['rho_grad'] for d in recs]
            out['runs'][key]['amplitudes']['%g' % A] = {'status': status, 'rho_grad at bounces 0..n': g, 'ratio first/last': g[0]/g[-1] if g[-1] > 0 else None,
                'cycles': len(recs) - 1, 'Delta_N per cycle': [d.get('Delta_N') for d in recs[1:]], 'spread_phi at bounces': [d['spread_phi'] for d in recs],
                'comoving <(d_x phi)^2> at bounces': [d['comoving_grad2'] for d in recs],
                'max std_phi inside each cycle': [d.get('max std_phi inside the cycle') for d in recs[1:]],
                'pure a^-2 expectation first/last': float(np.exp(min(2*(recs[-1]['N'] - recs[0]['N']), 700.0))), 'max |residual|': max(abs(d['residual']) for d in recs)}
            print(key[:80], A, status, ['%.3g' % v for v in g], ' spread', '%.3g' % recs[-1]['spread_phi'], 'dN', ['%.3g' % (d.get('Delta_N') or 0) for d in recs[1:]], flush=True)
            json.dump(out, open(__file__.replace('.py', '_%s.json' % mode), 'w'), indent=1)
    json.dump(out, open(__file__.replace('.py', '_%s.json' % mode), 'w'), indent=1)
