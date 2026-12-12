#!/usr/bin/env python3
"""Q3/Q4 analysis of q3_scan.json: region fractions, zero crossings, final-slice robustness, amplitude band."""
import json, math
import numpy as np
import q3lib as q

M_PL = 2.435e18
o = json.load(open('q3_scan.json'))
out = {}
lo, hi = -0.9 - 5.1, -0.9 + 5.1

# robustness of every declared-map point against the final slice: recompute f_NL at H_f = -1e5 and flag |diff| > 5% (+0.05)
flag = {}
for r in o['declared_map']:
    if 'fNL' not in r:
        continue
    d2 = q.derivs(r['c'], r['V1'], r['w'], r['variant'], Hf=-1e5)
    r['fNL_Hf1e5'] = d2['fNL']; r['N_chi_Hf1e5'] = d2['N_chi']
    r['slice_converged'] = bool(abs(d2['fNL'] - r['fNL']) < 0.05 + 0.05*abs(r['fNL']))
json.dump(o, open('q3_scan.json', 'w'), indent=1)

maps = {}
for variant in ('sat', 'exp'):
    for w in (0.6, 0.3):
        rows = [r for r in o['declared_map'] if r['variant'] == variant and r['w'] == w and 'fNL' in r]
        f = np.array([r['fNL'] for r in rows]); conv = np.array([r['slice_converged'] for r in rows])
        E = np.array([r['V_end_quarter_MPl']*M_PL for r in rows])
        inP = (f > lo) & (f < hi); small = np.abs(f) < 1
        key = '%s_w%.1f' % (variant, w)
        e = dict(n_points=len(rows), n_slice_converged=int(conv.sum()), fNL_min=float(f.min()), fNL_max=float(f.max()),
                 frac_inside_Planck_1sigma=float(inP.mean()), frac_abs_lt_1=float(small.mean()),
                 frac_inside_Planck_1sigma_converged_only=float((inP & conv).sum()/max(conv.sum(), 1)),
                 frac_abs_lt_1_converged_only=float((small & conv).sum()/max(conv.sum(), 1)),
                 fNL_at_c10_A0p8=[r['fNL'] for r in rows if r['c'] == 10.0 and r['A'] == 0.8][0],
                 angle_max_at_c10_A0p8=[r['angle_max'] for r in rows if r['c'] == 10.0 and r['A'] == 0.8][0],
                 conversion_efolds_at_c10_A0p8=[r['conversion_efolds_5_95'] for r in rows if r['c'] == 10.0 and r['A'] == 0.8][0],
                 N_chi_at_c10_A0p8=[r['N_chi'] for r in rows if r['c'] == 10.0 and r['A'] == 0.8][0],
                 spread_over_c_at_A0p8=[min(r['fNL'] for r in rows if r['A'] == 0.8), max(r['fNL'] for r in rows if r['A'] == 0.8)])
        sel = inP & conv
        if sel.any():
            e['E_end_band_GeV_inside_Planck'] = [float(E[sel].min()), float(E[sel].max())]
            e['E_end_band_ratio'] = float(E[sel].max()/E[sel].min())
        e['E_end_at_c10_A0p8_GeV'] = [r['V_end_quarter_MPl']*M_PL for r in rows if r['c'] == 10.0 and r['A'] == 0.8][0]
        # table rows for the report: c = 6, 10, 14
        e['rows'] = {('c=%g' % c): [round(r['fNL'], 2) for r in rows if r['c'] == c] for c in (6.0, 10.0, 14.0)}
        e['rows_converged'] = {('c=%g' % c): [bool(r['slice_converged']) for r in rows if r['c'] == c] for c in (6.0, 10.0, 14.0)}
        maps[key] = e
out['declared_maps'] = maps

# extension: zero crossings and width of |f_NL| < 1 in A for each w
ext = {}
As = np.array([round(0.1*i, 1) for i in range(1, 16)])
for variant in ('sat', 'exp'):
    for w in (0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.9, 1.2):
        rows = [r for r in o['extension_A_w'] if r['variant'] == variant and r['w'] == w and 'fNL' in r]
        f = np.array([r['fNL'] for r in rows]); A = np.array([r['A'] for r in rows])
        zc = [float(A[i] - f[i]*(A[i+1] - A[i])/(f[i+1] - f[i])) for i in range(len(f)-1) if f[i]*f[i+1] < 0]
        # width in A where |f| < 1, by linear interpolation on a fine grid
        Af = np.linspace(A.min(), A.max(), 2801); ff = np.interp(Af, A, f)
        width1 = float((np.abs(ff) < 1).mean()*(A.max() - A.min()))
        widthP = float(((ff > lo) & (ff < hi)).mean()*(A.max() - A.min()))
        widthq = float((np.abs(ff + 0.364) < 0.05).mean()*(A.max() - A.min()))
        ext['%s_w%.2f' % (variant, w)] = dict(fNL=[round(x, 2) for x in f], zero_crossings_A=zc, width_A_abs_lt_1=width1, width_A_inside_Planck=widthP,
                                              width_A_within_0p05_of_m0p364=widthq, conversion_efolds_at_A0p8=[r['conversion_efolds_5_95'] for r in rows if r['A'] == 0.8][0],
                                              E_end_GeV_range=[min(r['V_end_quarter_MPl'] for r in rows)*M_PL, max(r['V_end_quarter_MPl'] for r in rows)*M_PL],
                                              N_chi_range=[min(abs(r['N_chi']) for r in rows), max(abs(r['N_chi']) for r in rows)])
out['extension_c10'] = ext
out['A_range_scanned'] = [float(As.min()), float(As.max())]

# amplitude: dependence on c at fixed A (the knob that moves E)
sat = [r for r in o['declared_map'] if r['variant'] == 'sat' and r['w'] == 0.6 and r['A'] == 0.8]
out['E_end_vs_c_at_A0p8_sat_w0p6_GeV'] = {('c=%g' % r['c']): r['V_end_quarter_MPl']*M_PL for r in sat}
out['rho_end_quarter_vs_c_GeV'] = {('c=%g' % r['c']): r['rho_end_quarter_MPl']*M_PL for r in sat}
# analytic relation of group I: A_s = kappa^2 eps |V_end|/(4 pi^2) -> E = (4 pi^2 A_s/(kappa^2 eps))^(1/4) M_Pl; which kappa gives the quoted edges at eps = 50?
A_s = 2.1e-9
out['kappa_for_quoted_edges_eps50_no_tilt'] = {str(E): math.sqrt(4*math.pi**2*A_s/(50*(E/M_PL)**4)) for E in (2.25e16, 3.2e16, 4.36e16)}
out['quoted_band_ratio'] = 4.36/2.25
out['quoted_band_ratio^4 (range of kappa^2 eps)'] = (4.36/2.25)**4
out['tilt_factor exp(-(1-ns)*60)'] = math.exp(-(1 - 0.9649)*60)
json.dump(out, open('q3_analysis.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
