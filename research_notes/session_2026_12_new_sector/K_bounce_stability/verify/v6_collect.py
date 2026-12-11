#!/usr/bin/env python3
"""Verifier: collect own results and compare with the builder's summary.json."""
import json, numpy as np
from collections import defaultdict
R3 = json.load(open('v3_runs.json')); R4 = json.load(open('v4_extra.json'))
B = json.load(open('../summary.json'))
out = {}
def group(rs, keyf):
    g = defaultdict(list)
    for r in rs: g[keyf(r)].append(r)
    return g
# required subset
req = [r for r in R3 if r['tag'] == 'required']
tab = {}
for xb in (10, 1e2, 1e3, 1e4):
    rs = [r for r in req if r['xb'] == xb]
    g = group(rs, lambda r: (r['prof'], r['A']))
    spread = max(abs(v[0]['Kmax']/v[1]['Kmax'] - 1) for v in g.values())
    tab[f'{xb:g}'] = dict(maxK=max(r['Kmax'] for r in rs), maxK_pre=max(r['Kmax_pre'] for r in rs), max_rel_spread_K_two_settings=spread,
                         max_constraint=max(max(r['cmax'].values()) for r in rs), all_done=all(r['status'] == 'done' for r in rs), n_runs=len(rs))
out['required_set_mine'] = tab
out['required_set_builder_maxK'] = {'10': 16.624, '100': 23.117, '1000': 23.922, '10000': 23.995}
# linear
lin = [r for r in R3 if r['tag'] == 'linear']
lt = {}
for prof in ('P1', 'P2', 'P3'):
    row = {}
    for xb in (1e6, 1e8, 1e10, 1e12):
        rs = sorted([r for r in lin if r['prof'] == prof and r['xb'] == xb], key=lambda r: r['n'])
        row[f'{xb:g}'] = dict(c_n128=rs[0]['c_lin'], c_n256=rs[1]['c_lin'])
    cs = {k: v['c_n256'] for k, v in row.items()}
    row['exponent_1e8_1e10_n256'] = 0.25 + np.log(cs['1e+10']/cs['1e+08'])/np.log(100)
    row['exponent_1e6_1e8_n256'] = 0.25 + np.log(cs['1e+08']/cs['1e+06'])/np.log(100)
    lt[prof] = row
out['linear_mine'] = lt
out['linear_builder_c_at_1e12'] = B['linear_theory']['prefactor c in max|q-1|(x=1, expanding) = c A x_b^(1/4), at x_b = 1e12']
# nonlinear
nl = [r for r in R3 if r['tag'] in ('nonlin', 'same_s', 'other', 'V1neg')]
g = group(nl, lambda r: f"{r['prof']}|A={r['A']:g}|xb={r['xb']:g}")
nt = {}
for k, v in g.items():
    v = sorted(v, key=lambda r: (r['n'], r['method']))
    nt[k] = dict(s=v[0]['s'], K_by_setting={f"n{r['n']}_o{r['order']}_{r['method']}": r['Kmax'] for r in v}, Kpre_max=max(r['Kmax_pre'] for r in v),
                 peak_after_bounce=all(r['Kmax_post'] >= r['Kmax_pre'] or r['Kmax'] < 24.0001 for r in v), nGam_max=max(r['nGam'] for r in v),
                 Lam_min=min(r['Lam_min'] for r in v), qmin=min(r['qmin'] for r in v), max_constraint_finest=max(v[-1]['cmax'].values()),
                 status=[r['status'] for r in v])
out['nonlinear_mine'] = nt
out['nonlinear_builder'] = {'P1|A=0.01|xb=1e+09': 38.997, 'P1|A=0.01|xb=1e+10': 815.39, 'P1|A=0.01|xb=1e+11': 449489.1, 'P1|A=0.01|xb=1e+12': 2516277917.8,
                            'P1|A=0.1|xb=1e+06': 947.70, 'P1|A=0.001|xb=1e+14': 799.06, 'V1|A=-0.005|xb=10000': 5.29e5, 'V1|A=-0.01|xb=1000': 27.4866,
                            'P2|A=0.01|xb=1e+12': 400, 'P3|A=0.01|xb=1e+12': 44}
# task amplitudes with expansion-type data
g = group([r for r in R4 if r['tag'] == 'task_amp'], lambda r: f"V1|A={r['A']:g}|xb={r['xb']:g}")
ta = {}
for k, v in g.items():
    v = sorted(v, key=lambda r: r['n'])
    ta[k] = dict(beta=v[0]['beta'], K_by_n={f"n{r['n']}": r['Kmax'] for r in v}, status=[r['status'] for r in v], Kpre_max=max(r['Kmax_pre'] for r in v),
                 contrast_at_bounce=(v[-1]['bounce'] or {}).get('contrast'), max_constraint_by_n=[max(r['cmax'].values()) for r in v],
                 converged=bool(all(r['status'] == 'done' for r in v) and abs(v[-1]['Kmax']/v[-2]['Kmax'] - 1) < 0.02))
out['task_amplitudes_expansion_type'] = ta
g = group([r for r in R4 if r['tag'] == 'bigbeta'], lambda r: f"V1|beta={r['beta']:.3g}|xb={r['xb']:g}")
bb = {}
for k, v in g.items():
    v = sorted(v, key=lambda r: r['n'])
    bb[k] = dict(status=[r['status'] for r in v], Kpre_max=max(r['Kmax_pre'] for r in v), K_reached=[r['Kmax'] for r in v],
                 contrast_at_bounce=(v[-1]['bounce'] or {}).get('contrast'), max_constraint_by_n=[max(r['cmax'].values()) for r in v])
out['large_beta'] = bb
# our universe: e-folds after the bounce at which the linear law reaches |q-1| = 1 (own c values), N1 = -ln(sqrt(2) c A)
ou = {}
for prof in ('P1', 'P2', 'P3'):
    c = lt[prof]['1e+10']['c_n256']
    ou[prof] = dict(c=c, N1_for_A_1e_5=float(-np.log(np.sqrt(2)*c*1e-5)), time_microsec=float(-np.log(np.sqrt(2)*c*1e-5)*2.2017/299792.458*1e6),
                    A_threshold_cs_1p2={f'{xb:g}': float(1.2/(c*xb**0.25)) for xb in (1.37e45, 3.43e46, 5.49e47)})
out['our_universe_extrapolated'] = ou
json.dump(out, open('verify_summary.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
