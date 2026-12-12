#!/usr/bin/env python3
"""Y3c: how n_s(R) depends on each model parameter; how wide the Planck window is in parameter space; what fixes the amplitude.
k grid: 9 points, 10^-4.5 .. 10^-2 (all leave the horizon deep in the scaling phase; changed from the first grid 10^-3..10^-1 of y3b
because the upper modes there crossed while the potential was already bottoming out: local slope drifted from -0.035 to +0.02)."""
import json
import numpy as np
from scipy.optimize import brentq
from y3b_spectrum import spectrum

ks = np.logspace(-4.5, -2, 9)
out = {'ks': ks.tolist(), 'Planck_2018_X_ns': [0.9649, 0.0042]}


def row(tag, **kw):
    o = spectrum(ks=ks, **kw)
    r = {'tag': tag, **{k_: kw[k_] for k_ in kw}, 'n_s_curvature': o['n_s_curvature'], 'n_s_entropy': o['n_s_entropy'], 'n_s_analytic': o['n_s_analytic_scaling'],
         'n_s_local_range': o['n_s_curvature_local_range'], 'n_t': o['n_t'], 'n_t_at_ek_end': o['n_t_at_ek_end'], 'n_t_analytic': o['n_t_analytic_scaling'], 'P_R_mid': o['P_R_at_k_mid'],
         'conversion_mid': o['conversion_P_R_final/P_S_ek_end'][4], 'r_first_last': [o['r_of_k'][0], o['r_of_k'][-1]], 'r_slope': o['r_slope'], 'V_m': o['V_m'], 'V1': o['V1'],
         'plateau_worst': float(min(o['R_plateau_check_P(6w)/P(4w)']))}
    print(tag, {k_: (round(v, 6) if isinstance(v, float) else v) for k_, v in r.items() if k_ in ('n_s_curvature', 'n_s_entropy', 'n_s_analytic', 'n_t', 'n_t_at_ek_end', 'P_R_mid', 'conversion_mid', 'plateau_worst')}, flush=True)
    return r


rows = []
for D in (-0.02, 0.0, 0.01, 0.0161, 0.02, 0.04):
    rows.append(row('Delta', c=5.07, Delta=D))
out['scan_Delta'] = rows
D_ = np.array([r['Delta'] for r in rows]); n_ = np.array([r['n_s_curvature'] for r in rows])
out['dns_dDelta_fit'] = float(np.polyfit(D_, n_, 1)[0])
rows = []
for c in (4.0, 5.07, 6.0):
    rows.append(row('c', c=c, Delta=0.0161))
out['scan_c_at_fixed_Delta'] = rows
out['dns_dc_at_c=5.07 (finite difference 4..6)'] = float((rows[2]['n_s_curvature'] - rows[0]['n_s_curvature'])/2.0)
# b varied at fixed c is the Delta scan: dns/db = dns/dDelta / c ; c varied at fixed b:
rows = []
b0 = 5.07*1.0161
for c in (5.02, 5.07, 5.12):
    rows.append(row('c_at_fixed_b', c=c, Delta=b0/c - 1))
out['scan_c_at_fixed_b'] = rows
out['dns_dc_at_fixed_b'] = float((rows[2]['n_s_curvature'] - rows[0]['n_s_curvature'])/0.10)
out['dns_db_at_fixed_c'] = out['dns_dDelta_fit']/5.07
other = []
other.append(row('V1 x0.5', c=5.07, Delta=0.0161, V1_factor=0.5))
other.append(row('V1 x2', c=5.07, Delta=0.0161, V1_factor=2.0))
other.append(row('V_m x0.25', c=5.07, Delta=0.0161, Vm_factor=0.25))
other.append(row('V_m x4', c=5.07, Delta=0.0161, Vm_factor=4.0))
other.append(row('w=0.3', c=5.07, Delta=0.0161, w=0.3))
other.append(row('phi_c=-2.5', c=5.07, Delta=0.0161, phi_c=-2.5))
out['other_parameters'] = other
base = [r for r in out['scan_Delta'] if r['Delta'] == 0.0161][0]
out['baseline'] = base
out['shift_of_ns_from_other_parameters'] = {r['tag']: r['n_s_curvature'] - base['n_s_curvature'] for r in other}
out['amplitude_ratio_from_other_parameters'] = {r['tag']: r['P_R_mid']/base['P_R_mid'] for r in other}

# solve for Delta: THIS IS TUNING TO A TARGET, done on purpose to measure the required fineness
f = lambda D, target: spectrum(ks=ks, c=5.07, Delta=D)['n_s_curvature'] - target
sol = {}
for name, target in (('Planck_central_0.9649', 0.9649), ('Planck_low_0.9607', 0.9607), ('Planck_high_0.9691', 0.9691), ('reported_0.96510', 0.96510),
                     ('reported_plus_half_digit_0.965105', 0.965105), ('reported_minus_half_digit_0.965095', 0.965095)):
    sol[name] = float(brentq(f, 0.0, 0.04, args=(target,), xtol=1e-9))
    print(name, sol[name], flush=True)
out['Delta_solutions'] = sol
out['Planck_1sigma_window_in_Delta'] = [sol['Planck_high_0.9691'], sol['Planck_low_0.9607']]
out['Planck_window_width_in_b_over_c'] = sol['Planck_low_0.9607'] - sol['Planck_high_0.9691']
out['Planck_window_relative_width_in_b'] = (sol['Planck_low_0.9607'] - sol['Planck_high_0.9691'])/(1 + sol['Planck_central_0.9649'])
out['width_in_b_over_c_for_5_digits_0.96510'] = sol['reported_minus_half_digit_0.965095'] - sol['reported_plus_half_digit_0.965105']
out['amplitude'] = {'P_R_mid_at_V_m_run': base['P_R_mid'], 'V_m_run': base['V_m'], 'A_s_target': 2.1e-9,
                    'V_m_needed_if_P_scales_linearly': base['V_m']*2.1e-9/base['P_R_mid'],
                    'scaling_check_P(V_m x4)/P(V_m)': out['amplitude_ratio_from_other_parameters']['V_m x4'],
                    'scaling_check_P(V_m x0.25)/P(V_m)': out['amplitude_ratio_from_other_parameters']['V_m x0.25']}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
for k_ in ('dns_dDelta_fit', 'dns_dc_at_c=5.07 (finite difference 4..6)', 'dns_dc_at_fixed_b', 'dns_db_at_fixed_c', 'shift_of_ns_from_other_parameters', 'amplitude_ratio_from_other_parameters',
           'Delta_solutions', 'Planck_window_width_in_b_over_c', 'Planck_window_relative_width_in_b', 'width_in_b_over_c_for_5_digits_0.96510', 'amplitude'):
    print(k_, out[k_])
