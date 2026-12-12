#!/usr/bin/env python3
"""D3: independent bounce run. Gaussian cuscuton + scalar in the well V = -V0/cosh(c phi). Parameters from declared.json."""
import json
import numpy as np
from scipy.optimize import brentq
from dlib import Cusc, Well, NegExp, Free, anchor_state, integrate, derived

D = json.load(open('declared.json'))['own_parameters']
mu, chi0, U0, V0, c = D['mu'], D['chi0'], D['U0'], 0.5, 2.0
cu = Cusc('gauss', mu=mu, chi0=chi0, U0=U0)
out = {'parameters': dict(mu=mu, chi0=chi0, U0=U0, V0=V0, c=c, r=2*U0/(3*mu**4*chi0**2)), 'attempts': []}


def run(pot, u_a, T, label):
    y0, S0 = anchor_state(cu, pot, u_a, 0.0)
    ev = lambda t, y, *a: y[2]
    ev.direction = 1
    fw = integrate(cu, pot, y0, S0, +T, events=ev)
    bw = integrate(cu, pot, y0, S0, -T)
    res = {'label': label, 'anchor_chi': u_a, 'T': T, 'fw_status': fw.status, 'fw_message': fw.message, 'bw_status': bw.status,
           't_reached_fw': float(fw.t[-1]), 't_reached_bw': float(bw.t[-1])}
    tt = np.concatenate([np.linspace(bw.t[-1], 0, 40001)[:-1], np.linspace(0, fw.t[-1], 40001)])
    yy = np.concatenate([bw.sol(tt[tt < 0]), fw.sol(tt[tt >= 0])], axis=1)
    d = derived(cu, pot, yy, S0)
    res['max_friedmann_residual'] = float(np.max(np.abs(d['residual'])))
    res['min_denominator'] = float(np.min(d['den']))
    res['min_chidot'] = float(np.min(d['chidot']))
    res['chi_range'] = [float(d['u'][0]), float(d['u'][-1])]
    res['phi_range'] = [float(d['phi'][0]), float(d['phi'][-1])]
    res['bounce_found'] = bool(len(fw.t_events[0]) > 0)
    if res['bounce_found']:
        tb = float(fw.t_events[0][0])
        db = derived(cu, pot, fw.sol(np.array([tb])), S0)
        res['bounce'] = {k: float(db[k][0]) for k in ('H', 'Hdot', 'phi', 'phidot', 'chidot', 'rho_phi', 'V', 'a', 'den', 'w_phi')}
        res['bounce']['t'] = tb
        res['bounce']['Hdot_formula_Upp*phidot^2/den'] = float(db['Upp'][0]*db['phidot'][0]**2/db['den'][0])
        # NEC-violating window |chi| < chi0
        fch = lambda t, target: (fw.sol(t)[2] if t >= 0 else bw.sol(t)[2]) - target
        t1 = brentq(fch, bw.t[-1], tb, args=(-chi0,)); t2 = brentq(fch, tb, fw.t[-1], args=(chi0,))
        res['bounce_window'] = {'t_start(chi=-chi0)': t1, 't_end(chi=+chi0)': t2, 'duration': t2 - t1,
                                'efolds_contraction_inside': float((fw.sol(tb)[3] if True else 0) - (fw.sol(t1)[3] if t1 >= 0 else bw.sol(t1)[3])),
                                '1/sqrt(Hdot_b)': float(1/np.sqrt(res['bounce']['Hdot']))}
        # width at half maximum of Hdot as another duration measure
        m = d['Hdot'] > 0.5*res['bounce']['Hdot']
        res['bounce_window']['Hdot_FWHM'] = float(tt[m][-1] - tt[m][0])
        # contraction side outside the bounce window
        mc = tt < t1
        res['w_phi_max'] = float(np.nanmax(d['w_phi'])); res['t_at_w_phi_max'] = float(tt[np.nanargmax(d['w_phi'])])
        res['w_phi_max_contraction_before_window'] = float(np.nanmax(d['w_phi'][mc]))
        res['w_eff_max_contraction_before_window'] = float(np.nanmax(d['w_eff'][mc]))
        res['w_eff_min_contraction_before_window'] = float(np.nanmin(d['w_eff'][mc]))
        res['w_eff_at_chi=-2,-1.5,-1.2'] = [float(np.interp(x, d['u'], d['w_eff'])) for x in (-2.0, -1.5, -1.2)]
        # e-folds of contraction while |H| grows by a stated factor F, ending at max |H| (chi = -chi0)
        Hmax = abs(cu.H(-chi0)); Nw = float(np.interp(t1, tt, d['N']))
        rows = []
        for F in (2.0, 5.0, 15.6, 100.0):
            target = Hmax/F
            i = np.where((tt < t1) & (np.abs(d['H']) < target))[0]
            if len(i) == 0:
                rows.append({'F': F, 'note': 'run does not start early enough'}); continue
            i = i[-1]
            dN = float(Nw - d['N'][i])
            rphi1, rphi2 = d['rho_phi'][i], float(np.interp(t1, tt, d['rho_phi']))
            rows.append({'F': F, 't_from': float(tt[i]), 'chi_from': float(d['u'][i]), 'efolds_contraction': -dN,
                         'test_shear: Omega_sigma factor = exp(-6 dN)/F^2': float(np.exp(-6*dN)/F**2),
                         'test_shear: (rho_sigma/rho_phi) factor': float(np.exp(-6*dN)/(rphi2/rphi1)),
                         'rho_phi growth': float(rphi2/rphi1), 'mean eps = ln F/|dN|': float(np.log(F)/abs(dN)),
                         'GR w=1/3 Omega_sigma factor for the same F': F})
        res['H_growth_table'] = rows
        res['samples'] = [{'t': float(t_), 'chi': float(u_), 'H': float(h_), 'Hdot': float(hd_), 'phi': float(p_), 'w_phi': float(w_), 'a': float(a_),
                           '3H^2/|U|': float(3*h_*h_/abs(U_))}
                          for t_, u_, h_, hd_, p_, w_, a_, U_ in zip(*[np.interp(np.array([-3., -2.5, -2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2., 2.5, 3.]), d['u'], d[k_])
                                                                    for k_ in ('t',)] if False else
                                                                    [np.interp(np.array([-3., -2.5, -2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2., 2.5, 3.]), d['u'], q) for q in (tt, d['u'], d['H'], d['Hdot'], d['phi'], d['w_phi'], d['a'], d['U'])])]
        res['max_3H2_over_absU'] = float(np.max(3*d['H']**2/np.abs(d['U'])))
        res['H_end'] = float(d['H'][-1]); res['a_end/a_bounce'] = float(d['a'][-1]/res['bounce']['a'])
    return res


pot = Well(V0, c)
ok = None
for u_a in (-2.0, -1.5, -2.5):
    r = run(pot, u_a*chi0, 80.0, 'well')
    out['attempts'].append({'anchor_chi': u_a, 'bounce_found': r['bounce_found'], 'max_residual': r['max_friedmann_residual']})
    if r['bounce_found'] and r['max_friedmann_residual'] < 1e-8*U0 and r['min_denominator'] > 0:
        ok = r
        break
out['main_run'] = ok
# control 1: free scalar (V = 0), analytic expectation w_phi = 1
out['control_free_scalar'] = run(Free(), -2.0, 80.0, 'free')
# control 2 (declared side run): pure negative exponential, expected finite-time blow-up of phidot
try:
    r2 = run(NegExp(V0, c), -2.0, 80.0, 'negexp')
    out['control_negative_exponential'] = {k: r2[k] for k in ('fw_status', 'fw_message', 't_reached_fw', 't_reached_bw', 'bounce_found', 'max_friedmann_residual', 'chi_range', 'phi_range') if k in r2}
    if r2['bounce_found']:
        out['control_negative_exponential']['bounce'] = r2['bounce']
except Exception as ex:
    out['control_negative_exponential'] = {'error': repr(ex)}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
