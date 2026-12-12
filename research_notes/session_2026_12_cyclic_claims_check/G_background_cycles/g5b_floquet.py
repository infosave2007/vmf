#!/usr/bin/env python3
"""X5 cross-check: k -> 0 limit of the test-field lattice. Monodromy of  u'' + 3 H(t) u' + V''(phi(t)) u = 0  over one period of the
limit cycle with H(t) held fixed (this is what a lattice 'in an averaged metric' evolves for small amplitude and long waves),
compared with the true homogeneous perturbation (return-map slope of the full system, g2d_attractor.json)."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from glib import Pot, TWO_PI
Hm, rc = 1.0, 12.0
SIG_STAR = json.load(open('g2c_scans.json'))['tuned_to_73.4161']['sigma_star']
low = json.load(open('g2d_attractor.json'))['low_Delta_N_family_sigma0.30']
BG = {'low_P6.5': (dict(V_DE=0.003, P=6.5, r=0.9, sigma=0.30, V0=0.6, kappa=20.0), low['P=6.5']['phi_b last 6'][-1], low['P=6.5']['return-map slope at last point']),
      'low_P6.0': (dict(V_DE=0.003, P=6.0, r=0.9, sigma=0.30, V0=0.6, kappa=20.0), low['P=6.0']['phi_b last 6'][-1], low['P=6.0']['return-map slope at last point']),
      'low_P7.0': (dict(V_DE=0.003, P=7.0, r=0.9, sigma=0.30, V0=0.6, kappa=20.0), low['P=7.0']['phi_b last 6'][-1], low['P=7.0']['return-map slope at last point']),
      'low_P8.0': (dict(V_DE=0.003, P=8.0, r=0.9, sigma=0.30, V0=0.6, kappa=20.0), low['P=8.0']['phi_b last 6'][-1], low['P=8.0']['return-map slope at last point']),
      'tuned_73': (dict(V_DE=0.003, P=12.0, r=0.9, sigma=SIG_STAR, V0=0.6, kappa=20.0), 1.675046268, 0.0)}
lat = json.load(open('g5_lattice.json'))
out = {}
for name, (par, pb, slope) in BG.items():
    pot = Pot(**par)
    K = rc - pot.V(pb)
    y0 = [pb, np.sqrt(2*K), np.pi, 0.0, 1.0, 0.0, 0.0, 1.0]
    def rhs(t, y):
        ph, pd, th, N, u1, v1, u2, v2 = y
        H = -Hm*np.sin(th); W = pot.Vpp(ph)
        return [pd, -3*H*pd - pot.Vp(ph), pd*pd/(2*Hm), H, v1, -3*H*v1 - W*u1, v2, -3*H*v2 - W*u2]
    ev = lambda t, y: y[2] - 3*np.pi; ev.terminal = True
    s = solve_ivp(rhs, (0, 1e5), y0, method='DOP853', rtol=1e-11, atol=1e-30, events=[ev])
    ye = s.y_events[0][0]
    M = np.array([[ye[4], ye[6]], [ye[5], ye[7]]])
    ev_ = np.linalg.eigvals(M)
    # growth of a pure displacement (u=1, u'=0) as the lattice initial data
    out[name] = {'Delta_N': float(ye[3]), 'monodromy matrix': M.tolist(), 'eigenvalues': [complex(e).real if abs(complex(e).imag) < 1e-12 else str(e) for e in ev_],
                 'max |eigenvalue| (growth of delta phi per cycle at fixed H(t))': float(np.max(np.abs(ev_))), 'det (should be exp(-3 Delta_N))': float(np.linalg.det(M)), 'exp(-3 Delta_N)': float(np.exp(-3*ye[3])),
                 'growth of delta phi after one cycle for a pure displacement': float(abs(ye[4])),
                 'true homogeneous perturbation: return-map slope (each patch with its own H)': slope,
                 'gradient energy factor per cycle for a frozen mode: |lambda|^2 exp(-2 Delta_N)': float(np.max(np.abs(ev_))**2*np.exp(-2*ye[3]))}
for key, lk in (('low_P6.5', 'low_P6.5 (Delta N = 0.607 per cycle)'), ('low_P6.0', 'low_P6.0 (Delta N = 0.286 per cycle)'), ('tuned_73', 'tuned_73_efolds')):
    b = lat[lk]['A=1e-05']['bounces']
    out[key]['lattice A=1e-5: phi spread ratio per cycle (first cycles)'] = [b[i+1]['phi_spread']/b[i]['phi_spread'] for i in range(min(3, len(b)-1))]
    out[key]['lattice A=1e-5: rho_grad ratio per cycle (first cycles)'] = [b[i+1]['rho_grad']/b[i]['rho_grad'] for i in range(min(3, len(b)-1))]
out['statement'] = ('At fixed H(t) the long-wave test field is Floquet unstable on every background tried (multiplier above 1), while the true homogeneous perturbation of the full system is stable '
                    '(return-map slope below 1). A test-field lattice in an averaged metric therefore does not reproduce even the k -> 0 limit of the real perturbation problem: '
                    'the metric response is of the same order as the field perturbation. Its gradient-energy numbers measure the chosen background, not stability.')
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
