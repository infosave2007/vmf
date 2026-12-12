# Verifier, Q3 (continued): f_NL in the efficiency band implied by the quoted E_b band, and widths of the windows around zero.
import json, numpy as np
H = json.load(open(__file__.replace('vq3b_windows.py', 'vq3_deltaN_hill.json')))
def ok(r):
    if not r.get('ok') or 'fNL' not in r: return False
    alts = [r.get(k) for k in ('fNL_h5e4', 'fNL_h2e3', 'fNL_rtol1e10', 'fNL_xf_plus_decade')]
    return all(a is not None and np.isfinite(a) for a in alts) and max(abs(a - r['fNL']) for a in alts) <= 0.02*max(abs(r['fNL']), 0.05)
out = {}
rows = [r for t in H.values() for r in t if ok(r)]
# band of conversion efficiency implied by E_b in [2.25, 4.36]e16 GeV at eps = 50: |N_s| in [0.123, 0.477]
for lo, hi, name in [(0.123, 0.477, 'Ns in quoted band [0.123, 0.477]'), (0.40, 0.55, 'Ns near the quoted sweet spot (0.40..0.55)'), (0.477, 10, 'Ns > 0.477')]:
    f = np.array([r['fNL'] for r in rows if lo <= abs(r['Ns']) <= hi])
    out[name] = dict(n=len(f), fNL_percentiles_5_25_50_75_95=[float(x) for x in np.percentile(f, [5, 25, 50, 75, 95])] if len(f) else None,
                     frac_inside_planck_1sigma=float(np.mean(np.abs(f + 0.9) < 5.1)) if len(f) else None, frac_abs_lt_1=float(np.mean(np.abs(f) < 1)) if len(f) else None)
# zero crossings along the impact parameter for each c; width of |f_NL| < 1 and of |f_NL + 0.364| < 0.05 by linear interpolation
W = {}
for tag, t in H.items():
    cs = sorted(set(r['c'] for r in t)); res = []
    for c in cs:
        line = sorted([(r['b_over_w'], r['fNL'], r['Ns']) for r in t if r['c'] == c and ok(r)])
        b = np.array([x[0] for x in line]); f = np.array([x[1] for x in line])
        for i in range(len(b) - 1):
            if f[i]*f[i + 1] < 0 and abs(f[i]) < 60 and abs(f[i + 1]) < 60:      # smooth sign change (not a pole where N_s = 0)
                slope = (f[i + 1] - f[i])/(b[i + 1] - b[i])
                res.append(dict(c=c, b_zero=float(b[i] - f[i]/slope), slope_per_unit_b=float(slope), width_abs_lt_1=float(2/abs(slope)), width_target_pm_0p05=float(0.1/abs(slope)),
                                Ns_there=float(0.5*(line[i][2] + line[i + 1][2]))))
    span = 3.0 - 0.2
    W[tag] = dict(crossings=res, scanned_span_b_over_w=span,
                  mean_fraction_abs_lt_1=float(np.mean([x['width_abs_lt_1'] for x in res])/span) if res else 0.0,
                  mean_fraction_target=float(np.mean([x['width_target_pm_0p05'] for x in res])/span) if res else 0.0)
out['zero_crossings'] = W
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
for k, v in out.items():
    if k != 'zero_crossings': print(k, v)
for t, v in W.items(): print(t, 'n_cross', len(v['crossings']), 'frac |f|<1:', round(v['mean_fraction_abs_lt_1'], 4), 'frac target:', round(v['mean_fraction_target'], 5), [(x['c'], round(x['b_zero'], 3), round(x['slope_per_unit_b'], 1)) for x in v['crossings']][:9])
