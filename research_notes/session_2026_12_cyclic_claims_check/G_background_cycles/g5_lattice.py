#!/usr/bin/env python3
"""X5: 1+1D test-field lattice in an averaged metric. Nx = 64, periodic box L = 20 (comoving, a = 1 at the first bounce).
phi_j'' = -3 H phi_j' + exp(-2N) d_x^2 phi_j - V'(phi_j);  dtheta/dt = <phidot^2 + (d_x phi)^2 exp(-2N)/3>/(2 H_m);  dN/dt = H = -H_m sin(theta).
Constraint: <phidot^2/2 + (d_x phi)^2 exp(-2N)/2 + V> = rho_c sin^2(theta/2). No metric perturbation: no gravitational instability, no zeta.
Backgrounds: low-Delta-N cycles (sigma = 0.30, kappa = 20, P = 6.5 and P = 6.0; fixed points from g2d_attractor.json) and the tuned 73 e-fold cycle."""
import json, sys, time
import numpy as np
from scipy.integrate import solve_ivp
from glib import Pot, TWO_PI

Hm, rc = 1.0, 12.0
NX, L = 64, 20.0
xg = np.arange(NX)*L/NX
kk = 2*np.pi*np.fft.fftfreq(NX, d=L/NX)
kk[NX//2] = 0.0                                   # drop the Nyquist mode in the first derivative
k1 = 2*np.pi/L

def dx(f):
    return np.real(np.fft.ifft(1j*kk*np.fft.fft(f)))

def run(par, phi_b, A, n_cycles, rtol=1e-10, atol=1e-13, t_max=3e4, mode='sin'):
    pot = Pot(**par)
    ph0 = phi_b + A*np.sin(k1*xg)
    g0 = 0.5*np.mean(dx(ph0)**2)
    Kbar = rc - np.mean(pot.V(ph0)) - g0
    y0 = np.concatenate([ph0, np.full(NX, np.sqrt(2*Kbar)), [np.pi, 0.0]])
    def rhs(t, y):
        ph, pd, th, N = y[:NX], y[NX:2*NX], y[-2], y[-1]
        H = -Hm*np.sin(th); e2 = np.exp(-2*N)
        d1 = dx(ph)
        acc = -3*H*pd + e2*dx(d1) - pot.Vp(ph)
        S = np.mean(pd*pd) + e2*np.mean(d1*d1)/3
        return np.concatenate([pd, acc, [S/(2*Hm), H]])
    e_end = lambda t, y: y[-2] - (np.pi + TWO_PI*n_cycles); e_end.terminal = True
    e_b = lambda t, y: np.cos(y[-2]/2)
    e_t = lambda t, y: np.sin(y[-2]/2)
    t0 = time.time()
    s = solve_ivp(rhs, (0, t_max), y0, method='DOP853', rtol=rtol, atol=atol, events=[e_end, e_b, e_t])
    def diag(y):
        ph, pd, th, N = y[:NX], y[NX:2*NX], y[-2], y[-1]
        d1 = dx(ph); g = 0.5*np.exp(-2*N)*np.mean(d1*d1)
        fk = np.abs(np.fft.fft(ph - ph.mean()))**2
        hi = float(fk[4:NX-3].sum()/max(fk[1:].sum(), 1e-300))
        return {'N': float(N), 'rho_grad': float(g), 'phi_spread': float(ph.max()-ph.min()), 'phi_mean mod P': float(np.mod(ph.mean(), pot.P)),
                'mean phidot': float(pd.mean()), 'phidot_spread': float(pd.max()-pd.min()), 'frac power in |n|>=4': hi,
                'residual': float(np.mean(0.5*pd*pd + pot.V(ph)) + g - rc*np.sin(th/2)**2)}
    Yb = [y0] + [y for y in s.y_events[1] if y[-2] > np.pi + 1]
    tb = [0.0] + [t for t, y in zip(s.t_events[1], s.y_events[1]) if y[-2] > np.pi + 1]
    rows = [dict(diag(y), t=float(t)) for t, y in zip(tb, Yb)]
    g_all = np.array([0.5*np.exp(-2*y[-1])*np.mean(dx(y[:NX])**2) for y in s.y.T])
    E_all = rc*np.sin(s.y[-2]/2)**2
    spread_all = s.y[:NX].max(axis=0) - s.y[:NX].min(axis=0)
    res_all = np.array([diag(y)['residual'] for y in s.y.T[::max(1, s.y.shape[1]//400)]])
    g0b = rows[0]['rho_grad']; out_rows = []
    for i, r in enumerate(rows):
        Nn = r['N']
        out_rows.append({'bounce': i, 't': r['t'], 'N': Nn, 'rho_grad': r['rho_grad'], 'ratio rho_grad(0)/rho_grad': g0b/r['rho_grad'] if r['rho_grad'] > 0 else None,
                         'a^-2 prediction exp(2N)': float(np.exp(2*Nn)), 'a^-4 prediction exp(4N)': float(np.exp(4*Nn)),
                         'time-shift mode prediction exp(2N) (phidot_0/phidot)^2': float(np.exp(2*Nn)*(rows[0]['mean phidot']/r['mean phidot'])**2),
                         'phi_spread': r['phi_spread'], 'phidot_spread/mean': r['phidot_spread']/abs(r['mean phidot']), 'frac power in |n|>=4': r['frac power in |n|>=4'],
                         'phi_mean mod P': r['phi_mean mod P'], 'residual': r['residual']})
    return {'A': A, 'cycles_completed': len(rows)-1, 'status': s.message, 'wall_s': time.time()-t0, 'nfev': int(s.nfev), 't_end': float(s.t[-1]),
            'initial rho_grad': g0b, 'k1^2 A^2/4': float(k1*k1*A*A/4), 'bounces': out_rows,
            'Delta_N per cycle': np.diff([r['N'] for r in rows]).tolist(),
            'max rho_grad/rho_total over the run (rho_total > 1e-3)': float(np.max((g_all/np.maximum(E_all, 1e-300))[E_all > 1e-3])),
            'max rho_grad over the run': float(g_all.max()), 'max phi_spread over the run': float(spread_all.max()),
            'max_abs_residual (sampled)': float(np.max(np.abs(res_all))), 'turnarounds': int(len(s.t_events[2]))}

if __name__ == '__main__':
    out = {'grid': {'Nx': NX, 'L': L, 'k1': k1, 'initial data': 'phi = phi_b + A sin(k1 x), uniform phidot from the averaged constraint, start at a bounce'}}
    low = json.load(open('g2d_attractor.json'))['low_Delta_N_family_sigma0.30']
    bgs = {'low_P6.5 (Delta N = 0.607 per cycle)': (dict(V_DE=0.003, P=6.5, r=0.9, sigma=0.30, V0=0.6, kappa=20.0), low['P=6.5']['phi_b last 6'][-1], 8),
           'low_P6.0 (Delta N = 0.286 per cycle)': (dict(V_DE=0.003, P=6.0, r=0.9, sigma=0.30, V0=0.6, kappa=20.0), low['P=6.0']['phi_b last 6'][-1], 8)}
    for name, (par, pb, nc) in bgs.items():
        out[name] = {'parameters': par, 'phi_b': pb}
        for A in (1e-5, 1e-3, 1e-2, 1e-1):
            out[name]['A=%g' % A] = run(par, pb, A, nc)
            r = out[name]['A=%g' % A]
            print(name, A, r['cycles_completed'], r['status'], round(r['wall_s'], 1), 'ratio', r['bounces'][-1]['ratio rho_grad(0)/rho_grad'], 'a^-2', r['bounces'][-1]['a^-2 prediction exp(2N)'], 'a^-4', r['bounces'][-1]['a^-4 prediction exp(4N)'], 'maxfrac', r['max rho_grad/rho_total over the run (rho_total > 1e-3)'], 'spread', r['max phi_spread over the run'], flush=True)
        json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
    SIG_STAR = json.load(open('g2c_scans.json'))['tuned_to_73.4161']['sigma_star']
    par = dict(V_DE=0.003, P=12.0, r=0.9, sigma=SIG_STAR, V0=0.6, kappa=20.0)
    name = 'tuned_73_efolds'
    out[name] = {'parameters': par, 'phi_b': 1.675046268}
    for A in (1e-5, 1e-3, 1e-1):
        out[name]['A=%g' % A] = run(par, 1.675046268, A, 3, t_max=2e4)
        r = out[name]['A=%g' % A]
        print(name, A, r['cycles_completed'], r['status'], round(r['wall_s'], 1), [b['rho_grad'] for b in r['bounces']], [b['N'] for b in r['bounces']], flush=True)
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
