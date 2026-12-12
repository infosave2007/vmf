#!/usr/bin/env python3
"""P2: thresholds in the radiation coupling. For each exit slope c_out (and power n) scan c_r on a log grid with c_m/c_r fixed,
then bisect the upper edge of the region where the limit cycle has matter and dark-energy eras."""
import json, math, sys, warnings
warnings.filterwarnings('ignore')
from v2c_knobs import limit_cycle

def full(d):
    return d.get('N_mat') is not None and d.get('N_DE') is not None and d.get('stationary_dDN') is not None and d['stationary_dDN'] < 1e-5

def probe(lc, **kw):
    try:
        d = limit_cycle(c_r=10**lc, c_m=10**(lc - 24), nb=5, **kw)
    except Exception as e:
        d = dict(status='exception %r' % e)
    return d

out = {}
configs = [('c_out30_n4', dict()), ('c_out20_n4', dict(c_out=20.0)), ('c_out60_n4', dict(c_out=60.0)), ('c_out30_n6', dict(n=6))]
for name, kw in configs:
    rows = []
    grid = [x for x in range(-14, 2)]
    for lc in grid:
        d = probe(lc, **kw); d['log10_c_r'] = lc; d['full'] = full(d); rows.append(d)
        print(name, lc, d['full'], d.get('Delta_N'), d.get('N_kin'), d.get('N_mat'), d.get('N_DE'), d.get('T_reh_GeV'), d.get('stationary_dDN'), d.get('period2_dDN'), flush=True)
    fl = [r['log10_c_r'] for r in rows if r['full']]
    res = dict(grid=rows)
    if fl:
        hi_ok = max(fl); lo_ok = min(fl)
        res['full_history_grid_range_log10_c_r'] = [lo_ok, hi_ok]
        if hi_ok < grid[-1]:
            a, b = hi_ok, hi_ok + 1
            da = [r for r in rows if r['log10_c_r'] == hi_ok][0]
            for _ in range(9):
                mid = 0.5*(a + b); d = probe(mid, **kw)
                if full(d): a, da = mid, d
                else: b = mid
            res['upper_threshold_log10_c_r'] = [a, b]; res['T_reh_at_upper_threshold_GeV'] = da.get('T_reh_GeV'); res['N_kin_at_upper_threshold'] = da.get('N_kin'); res['u_reh_at_upper'] = da.get('u_reh'); res['u_today_at_upper'] = da.get('u_today')
        if lo_ok > grid[0]:
            a, b = lo_ok - 1, lo_ok
            db = [r for r in rows if r['log10_c_r'] == lo_ok][0]
            for _ in range(7):
                mid = 0.5*(a + b); d = probe(mid, **kw)
                if full(d): b, db = mid, d
                else: a = mid
            res['lower_threshold_log10_c_r'] = [a, b]; res['T_reh_at_lower_threshold_GeV'] = db.get('T_reh_GeV'); res['N_kin_at_lower_threshold'] = db.get('N_kin')
    out[name] = res
    print(name, {k: v for k, v in res.items() if k != 'grid'}, flush=True)
    json.dump(out, open('v2d_threshold.json', 'w'), indent=1, default=float)
