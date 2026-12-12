#!/usr/bin/env python3
"""X2: baseline cycle, 25 cycles, phase breakdown, tolerance study. Declared baseline parameters, nothing tuned here."""
import json, time
import numpy as np
from glib import Pot, Model, cycle_table, TWO_PI
out = {'parameters': dict(V_DE=0.003, P=12.0, r=0.9, sigma=0.30, V0=0.6, kappa=150.0, Hm=1.0, phi_b=1.0)}
pot = Pot(); m = Model(pot)
y0 = m.bounce_state(1.0)
tol = {}
for rtol, atol in ((1e-11, 1e-13), (1e-13, 1e-15), (3e-14, 1e-16)):
    t0 = time.time()
    s = m.run(y0, 25, rtol=rtol, atol=atol, dense=True)
    rows = cycle_table(m, s)
    dN = np.array([r['Delta_N'] for r in rows]); pb = np.array([r['phi_b mod P'] for r in rows]); per = np.array([r['period'] for r in rows])
    tol['rtol=%g' % rtol] = {'cycles': len(rows), 'wall_s': time.time()-t0, 'nfev': int(s.nfev), 't_end': float(s.t[-1]),
                             'max_abs_residual': float(np.max(np.abs(m.residual(s.y)))),
                             'max_rel_residual (residual/rho_total, away from turnaround rho>1e-6)': float(np.max(np.abs(m.residual(s.y))[m.E(s.y[2]) > 1e-6]/m.E(s.y[2])[m.E(s.y[2]) > 1e-6])),
                             'Delta_N cycles 2..25: mean, max-min': [float(dN[1:].mean()), float(dN[1:].max()-dN[1:].min())],
                             'phi_b mod P cycles 2..25: mean, max-min': [float(pb[1:].mean()), float(pb[1:].max()-pb[1:].min())],
                             'period cycles 2..25: mean, max-min': [float(per[1:].mean()), float(per[1:].max()-per[1:].min())],
                             'min_phidot': float(s.y[1].min()), 'n_phidot_zero': int(len(s.t_events[3])), 'n_turnarounds': int(len(s.t_events[2]))}
    last = (s, rows)
out['tolerance_study'] = tol
s, rows = last
out['cycles_table_tightest'] = rows
# phase breakdown of cycle 3 (between bounce 2 and bounce 3)
tb = [0.0] + [r['t_bounce'] for r in rows]
tt_all = s.t_events[2]
t_a, t_c = tb[2], tb[3]
t_turn = [t for t in tt_all if t_a < t < t_c][0]
yb, yt, yc = s.sol(t_a), s.sol(t_turn), s.sol(t_c)
tt = np.concatenate([np.linspace(t_a, t_c, 400001), t_turn + np.linspace(-5, 5, 20001)])
tt = np.unique(np.clip(tt, t_a, t_c))
Y = s.sol(tt); ph, pd, th, N, rr = Y
H = m.H(th); E = m.E(th); K = 0.5*pd*pd; V = pot.V(ph)
thd = pd*pd/(2*m.Hm)
chid = (2*m.Hm)*(1 - np.cos(th))*thd                   # mu = 1: dchi/dtheta = 2 H_m (1 - cos theta)
Hd = -m.Hm*np.cos(th)*thd
with np.errstate(divide='ignore', invalid='ignore'):
    w_eff = -1 - 2*Hd/(3*H*H)
    wphi = (K - V)/(K + V)
i_de = np.where((tt < t_turn) & (K < V))[0]
t_de_start = tt[i_de[0]] if len(i_de) else None
i_neg = np.where((tt < t_turn) & (V < 0) & (tt > t_a + 1))[0]
t_cliff = tt[i_neg[0]] if len(i_neg) else None
ph_frac = lambda t: float(np.mod(s.sol(t)[0], pot.P))
br = {'phi at bounce (mod P)': ph_frac(t_a), 'phi where K = V (start of plateau domination)': ph_frac(t_de_start),
      'phi where V turns negative': ph_frac(t_cliff), 'phi at turnaround (mod P)': ph_frac(t_turn), 'phi at next bounce minus P': float(yc[0]-yb[0]-pot.P+ph_frac(t_a)),
      'e-folds bounce -> K=V (kinetic expansion)': float(s.sol(t_de_start)[3]-yb[3]),
      'e-folds on the plateau (K<V until V<0)': float(s.sol(t_cliff)[3]-s.sol(t_de_start)[3]),
      'e-folds V<0 -> turnaround': float(yt[3]-s.sol(t_cliff)[3]),
      'e-folds turnaround -> bounce (contraction)': float(yc[3]-yt[3]),
      'net Delta N': float(yc[3]-yb[3]),
      'times: kinetic, plateau, fall, contraction': [float(t_de_start-t_a), float(t_cliff-t_de_start), float(t_turn-t_cliff), float(t_c-t_turn)],
      'V at turnaround': float(pot.V(yt[0])), 'K at turnaround': float(0.5*yt[1]**2), 'rho_total at turnaround': float(m.E(yt[2])),
      'Hdot at turnaround = -phidot^2/2': float(-0.5*yt[1]**2), 'Hdot at bounce = +phidot^2/2': float(0.5*yc[1]**2),
      'thetadot at turnaround': float(yt[1]**2/(2*m.Hm)), 'chidot at turnaround (exact factor 1 - cos theta)': float((2*m.Hm)*(1-np.cos(yt[2]))*yt[1]**2/(2*m.Hm)),
      'min chidot on the dense grid': float(chid.min()), 'min thetadot': float(thd.min()), 'min phidot': float(pd.min()),
      'max |H| in contraction': float(np.max(-H)), 'H on plateau (median)': float(np.median(H[(tt > t_de_start) & (tt < t_cliff)])),
      'sqrt(V_DE/3)': float(np.sqrt(pot.V_DE/3)),
      'max w_phi during contraction (rho>1e-3)': float(np.nanmax(np.where((tt > t_turn) & (E > 1e-3), wphi, np.nan))),
      'rho_total: min over cycle': float(E.min()), 'V_min of the well': float(pot.V(0.0)), 'V_max': float(pot.V(np.linspace(0, pot.P, 200001)).max()),
      'plateau V range seen during K<V phase': [float(V[(tt > t_de_start) & (tt < t_cliff)].max()), float(V[(tt > t_de_start) & (tt < t_cliff)].min())]}
out['phase_breakdown_cycle3'] = br
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'cycles_table_tightest'}, indent=1))
print([ (r['cycle'], round(r['Delta_N'], 9), round(r['phi_b mod P'], 12)) for r in rows][:6])
