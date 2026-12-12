#!/usr/bin/env python3
"""P2: (i) thresholds in c_r by bisection for three exit slopes, and the lower threshold;
(ii) ADJUSTMENT (declared as tuning): fit (c_r, c_m, lam) to the quoted (N_kin, N_mat, N_DE) = (6.43, 8.00, 19.85); report what follows
for N_rad, z_eq, max Omega_m, Delta_N, and the width of the window in each knob; (iii) knob sensitivities (log-derivatives)."""
import json, time, math
import numpy as np
from p2b_scans import last          # scan body of p2b_scans.py is under __main__, only the helper is imported
out = {}; t0 = time.time()

def has_late(v):
    return v.get('N_mat') is not None and v.get('N_DE') is not None and v['N_DE'] > 0.5

# (i) thresholds
thr = {}
for co in (20.0, 40.0, 80.0):
    lo, hi = -5.0, 0.0          # log10 c_r: lo has late eras, hi has not
    assert has_late(last(pot_kw={'c_out': co}, c_r=10**lo)) and not has_late(last(pot_kw={'c_out': co}, c_r=10**hi))
    for _ in range(16):
        mid = 0.5*(lo + hi)
        if has_late(last(pot_kw={'c_out': co}, c_r=10**mid)): lo = mid
        else: hi = mid
    a, b = last(pot_kw={'c_out': co}, c_r=10**lo), last(pot_kw={'c_out': co}, c_r=10**hi)
    thr['c_out=%g' % co] = {'c_r threshold (upper)': 10**lo, 'bracket log10': [lo, hi],
                            'just below': {k: a.get(k) for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'T_reh_GeV(E_b=3.2e16)', 'u_at_mde')},
                            'just above': {k: b.get(k) for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'T_reh_GeV(E_b=3.2e16)', 'u_turn')},
                            'T_reh at threshold / M_* bound 7.7e14': a['T_reh_GeV(E_b=3.2e16)']/7.7e14}
lo, hi = -12.0, -9.0             # lower threshold: lo has no DE era, hi has
for _ in range(14):
    mid = 0.5*(lo + hi)
    if has_late(last(c_r=10**mid)): hi = mid
    else: lo = mid
a = last(c_r=10**hi)
thr['lower threshold, c_out=40'] = {'c_r': 10**hi, 'N_kin': a['N_kin'], 'T_reh': a['T_reh_GeV(E_b=3.2e16)'], 'N_DE': a['N_DE'],
                                    'reason': 'kination is so long that the field lands at the end of the plateau: no dark-energy era'}
out['thresholds'] = thr
out['window_in_c_r_orders (c_out=40)'] = float(np.log10(thr['c_out=40']['c_r threshold (upper)']/thr['lower threshold, c_out=40']['c_r']))
print(json.dumps(out, indent=1, default=float)); json.dump(out, open('p2c_tuning_thresholds.json', 'w'), indent=1, default=float)

# (ii) fit of three knobs to three quoted era lengths (this IS tuning)
target = np.array([6.43, 8.00, 19.85])
x = np.array([math.log(1e-6), math.log(1e-30), 0.75])       # ln c_r, ln c_m, lam
def f(x):
    v = last(pot_kw={'lam': float(x[2])}, c_r=math.exp(x[0]), c_m=math.exp(x[1]), rtol=1e-11)
    return np.array([v['N_kin'], v['N_mat'], v['N_DE']]), v
hist = []
for it in range(6):
    y, v = f(x)
    hist.append({'ln c_r': x[0], 'ln c_m': x[1], 'lam': x[2], 'N_kin': y[0], 'N_mat': y[1], 'N_DE': y[2]})
    if np.max(np.abs(y - target)) < 2e-6: break
    J = np.zeros((3, 3)); h = [1e-3, 1e-3, 1e-4]
    for j in range(3):
        xp = x.copy(); xp[j] += h[j]; xm = x.copy(); xm[j] -= h[j]
        J[:, j] = (f(xp)[0] - f(xm)[0])/(2*h[j])
    x = x - np.linalg.solve(J, y - target)
y, v = f(x)
fit = {'c_r': math.exp(x[0]), 'c_m': math.exp(x[1]), 'c_m/c_r': math.exp(x[1] - x[0]), 'lam': x[2], 'iterations': hist, 'Jacobian d(N_kin,N_mat,N_DE)/d(ln c_r, ln c_m, lam)': J.tolist(),
       'result': {k: v.get(k) for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'z_eq', 'T_reh_GeV(E_b=3.2e16)', 'u_b_next', 'T_today_GeV(g=3.363)', 'bounce_err_next', 'turn_err', 'N_today_to_turn')},
       'max Omega_m': v['peak']['Om_m'], 'Delta_N_all': v['Delta_N_all'],
       'quoted for comparison': {'N_rad': 48.82, 'z_eq': 5729, 'max Omega_m': 0.9953, 'Delta_N': 82.5921, 'T_reh': 1.01e12, 'sum of eras - Delta_N': 0.5079}}
Jd = np.abs(np.diag(J))
fit['window widths for the quoted digits (+-0.005 e-fold on each era)'] = {
    'c_r: relative half-width': float(0.005/Jd[0]), 'c_m: relative half-width': float(0.005/Jd[1]), 'lam: absolute half-width': float(0.005/Jd[2]),
    'for six digits of Delta_N (+-5e-5): lam half-width': float(5e-5/abs(J[2, 2])), 'comment': 'three free numbers reach three quoted numbers; windows of about one percent: knobs, not fine tuning'}
out['fit_to_quoted_eras'] = fit
print(json.dumps(fit, indent=1, default=float)); json.dump(out, open('p2c_tuning_thresholds.json', 'w'), indent=1, default=float)

# (ii-b) a fourth knob: entry slope c_in to reach the quoted total 82.5921 (i.e. contraction of 0.508 e-folds)
ci = {}
for c in (10.0, 20.0, 40.0, 60.0, 100.0):
    vv = last(pot_kw={'lam': float(x[2]), 'c_in': c, 'P': 60.0}, c_r=math.exp(x[0]), c_m=math.exp(x[1]))
    ci['c_in=%g' % c] = {k: vv.get(k) for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction')}
out['contraction_vs_c_in (other knobs at the fit)'] = ci
out['contraction_estimate'] = '(2/c_in^2) ln(H_b/H_turn) + kinetic phase (1/6) ln(rho_c/K_after_well); quoted budget implies 0.508'

# (iii) sensitivities around the declared point: d(quantity)/d(ln knob)
base = last(rtol=1e-11)
sens = {}
def dd(name, kw_p, kw_m, dln):
    a = last(rtol=1e-11, **kw_p); b = last(rtol=1e-11, **kw_m)
    sens[name] = {k: (a[k] - b[k])/dln for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction')}
    sens[name]['dln z_eq'] = (math.log(a['z_eq']) - math.log(b['z_eq']))/dln
    sens[name]['dln T_reh'] = (math.log(a['T_reh_GeV(E_b=3.2e16)']) - math.log(b['T_reh_GeV(E_b=3.2e16)']))/dln
e = 0.02
dd('ln c_r (c_m fixed)', dict(c_r=1e-6*math.exp(e), c_m=1e-30), dict(c_r=1e-6*math.exp(-e), c_m=1e-30), 2*e)
dd('ln c_m', dict(c_m=1e-30*math.exp(e)), dict(c_m=1e-30*math.exp(-e)), 2*e)
for nm, v0 in (('lam', 0.75), ('P', 60.0), ('c_in', 10.0), ('c_out', 40.0), ('V0', 0.1), ('u_ref', 18.0), ('b', 0.05)):
    dd('ln ' + nm, dict(pot_kw={nm: v0*math.exp(e)}), dict(pot_kw={nm: v0*math.exp(-e)}), 2*e)
dd('ln V_DE', dict(pot_kw={'V_DE': 1e-112*math.exp(0.2)}), dict(pot_kw={'V_DE': 1e-112*math.exp(-0.2)}), 0.4)
out['sensitivities d/dln(knob) at the declared point'] = sens
out['knob_test (declared rule)'] = {
 'c_r one order (factor 10)': {k: sens['ln c_r (c_m fixed)'][k]*math.log(10) for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE')},
 'c_m one order': {k: sens['ln c_m'][k]*math.log(10) for k in ('Delta_N', 'N_rad', 'N_mat')},
 'lam +30 percent': {k: sens['ln lam'][k]*math.log(1.3) for k in ('Delta_N', 'N_DE')},
 'P +30 percent': {k: sens['ln P'][k]*math.log(1.3) for k in ('Delta_N', 'N_DE')},
 'c_in +30 percent': {k: sens['ln c_in'][k]*math.log(1.3) for k in ('Delta_N', 'N_DE', 'N_contraction')}}
out['wall_s'] = time.time() - t0
json.dump(out, open('p2c_tuning_thresholds.json', 'w'), indent=1, default=float)
print(json.dumps({k: out[k] for k in ('contraction_vs_c_in (other knobs at the fit)', 'sensitivities d/dln(knob) at the declared point', 'knob_test (declared rule)')}, indent=1, default=float))
