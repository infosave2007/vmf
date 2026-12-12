# Verifier, Q3: analysis of the delta N maps (fractions inside bands, convergence, sign changes, window widths).
import json, numpy as np
W = json.load(open(__file__.replace('vq3_analysis.py', 'vq3_deltaN_walls.json')))
H = json.load(open(__file__.replace('vq3_analysis.py', 'vq3_deltaN_hill.json')))
out = {}
def conv_ok(r, tol=0.02):
    if not r.get('ok') or 'fNL' not in r or not np.isfinite(r['fNL']): return False
    f = r['fNL']; alts = [r.get(k) for k in ('fNL_h5e4', 'fNL_h2e3', 'fNL_rtol1e10', 'fNL_xf_plus_decade')]
    if any(a is None or not np.isfinite(a) for a in alts): return False
    return max(abs(a - f) for a in alts) <= tol*max(abs(f), 0.05)
def stats(rows, label, eff_min=None):
    good = [r for r in rows if conv_ok(r)]
    if eff_min is not None: good = [r for r in good if abs(r['Ns']) >= eff_min]
    f = np.array([r['fNL'] for r in good]); n = len(rows)
    d = dict(label=label, n_points=n, n_converged=len(good))
    if len(f):
        d.update(fNL_min=float(f.min()), fNL_max=float(f.max()), fNL_median=float(np.median(f)), abs_fNL_median=float(np.median(np.abs(f))),
                 frac_inside_planck_1sigma=float(np.mean(np.abs(f + 0.9) < 5.1)), frac_inside_planck_2sigma=float(np.mean(np.abs(f + 0.9) < 10.2)),
                 frac_abs_lt_1=float(np.mean(np.abs(f) < 1)), frac_positive=float(np.mean(f > 0)),
                 Ns_abs_min=float(min(abs(r['Ns']) for r in good)), Ns_abs_max=float(max(abs(r['Ns']) for r in good)),
                 A_min=float(min(abs(r['A']) for r in good)), A_max=float(max(abs(r['A']) for r in good)))
    return d
# walls
for k in ('Wa_sharp', 'Wb_sharp', 'Wc_null'):
    out[k] = [dict(gam=r['gam'], lnr=r['lnr'], A=r.get('A'), dur_efolds_aH=r.get('dur_efolds_aH'), Ns=r.get('Ns'), Ns_sym=r.get('Ns_from_symmetry'), fNL=r.get('fNL')) for r in W[k]]
for k in ('Wd', 'We'):
    out[k] = stats(W[k], k)
    out[k + '_efficient_only(|Ns|>0.05)'] = stats(W[k], k, eff_min=0.05)
    good = [r for r in W[k] if conv_ok(r)]
    sym = [abs(r['fNL_from_symmetry'] - r['fNL'])/max(abs(r['fNL']), 0.05) for r in good if abs(r['Ns']) > 1e-4]
    out[k]['symmetry_check_median_rel_diff_fNL'] = float(np.median(sym)) if sym else None
    out[k]['symmetry_check_Ns_median_rel_diff'] = float(np.median([abs(r['Ns_from_symmetry'] - r['Ns'])/abs(r['Ns']) for r in good if abs(r['Ns']) > 1e-4])) if sym else None
    out[k]['table_gam_0.75'] = [dict(lnr=r['lnr'], A=r['A'], dur=r.get('dur_efolds_aH'), Ns=r['Ns'], fNL=r['fNL'], conv=conv_ok(r)) for r in W[k] if abs(r['gam'] - 0.75) < 1e-6 and r.get('ok') and 'fNL' in r]
out['walls_note'] = W['note']
# hills
allrows = []
for tag, rows in H.items():
    out['hill_' + tag] = stats(rows, tag)
    out['hill_' + tag + '_efficient_only(|Ns|>0.05)'] = stats(rows, tag, eff_min=0.05)
    cs = sorted(set(r['c'] for r in rows)); bs = sorted(set(r['b_over_w'] for r in rows))
    grid = {}
    for r in rows: grid[(r['c'], r['b_over_w'])] = r
    out['hill_' + tag]['map_fNL_rows_c_cols_b'] = dict(c=cs, b_over_w=bs, fNL=[[(round(grid[(c, b)]['fNL'], 3) if conv_ok(grid[(c, b)]) else None) for b in bs] for c in cs],
                                                   A=[[round(grid[(c, b)].get('A', np.nan), 3) for b in bs] for c in cs],
                                                   Ns=[[round(grid[(c, b)].get('Ns', np.nan), 4) for b in bs] for c in cs])
    # dependence on c at fixed b: relative spread
    sp = []
    for b in bs:
        f = [grid[(c, b)]['fNL'] for c in cs if conv_ok(grid[(c, b)])]
        if len(f) > 3: sp.append((max(f) - min(f))/max(np.median(np.abs(f)), 0.05))
    out['hill_' + tag]['median_rel_spread_over_c_at_fixed_b'] = float(np.median(sp)) if sp else None
    # sign changes along b at c = 10 and window widths
    f10 = [(b, grid[(10, b)]['fNL'], grid[(10, b)]['A'], grid[(10, b)]['Ns'], grid[(10, b)].get('dur_efolds_aH')) for b in bs if conv_ok(grid[(10, b)])]
    out['hill_' + tag]['row_c10'] = [dict(b_over_w=b, fNL=f, A=A, Ns=Ns, dur_efolds_aH=du) for b, f, A, Ns, du in f10]
    allrows += [r for r in rows if conv_ok(r)]
f = np.array([r['fNL'] for r in allrows])
out['hill_all'] = dict(n=len(f), frac_inside_planck_1sigma=float(np.mean(np.abs(f + 0.9) < 5.1)), frac_abs_lt_1=float(np.mean(np.abs(f) < 1)), frac_within_0p05_of_minus0p364=float(np.mean(np.abs(f + 0.364) < 0.05)),
                       fNL_percentiles_5_25_50_75_95=[float(x) for x in np.percentile(f, [5, 25, 50, 75, 95])])
# correlation f_NL ~ 1/N_s
x = np.array([abs(r['Ns']) for r in allrows]); out['hill_all']['corr_log_absf_log_absNs'] = float(np.corrcoef(np.log(np.abs(f) + 1e-9), np.log(x))[0, 1])
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
for k, v in out.items():
    if isinstance(v, dict):
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if not isinstance(b, (list, dict))})
print('Wc_null', out['Wc_null']); print('Wa_sharp', out['Wa_sharp'][:3])
for tag in H:
    m = out['hill_' + tag]['map_fNL_rows_c_cols_b']; print(tag); print('  b/w', m['b_over_w'])
    for c, row, ra in zip(m['c'], m['fNL'], m['A']): print('  c=%2d' % c, row)
    print('  A at c=10:', m['A'][4]); print('  Ns at c=10:', m['Ns'][4])
