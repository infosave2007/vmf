#!/usr/bin/env python3
"""P2: tolerance convergence and attractor test on the declared first-attempt model (no parameter changed)."""
import json, time, math
from vhot import Pot, Hot, brief
out = {}
pot = Pot()
ref = None
for rtol in (1e-9, 1e-10, 1e-11, 1e-12):
    m = Hot(pot, c_r=1e-5, c_m=1e-29, rtol=rtol)
    t0 = time.time(); res = m.run(u_b=1.0, n_bounces=5)
    c = res['cycles']
    out['rtol_%g' % rtol] = dict(status=res['status'], sec=time.time() - t0, nfev=res['nfev'], maxres_T=res['max_constraint_residual_T'],
                                 last=brief(c[-1]), spread_DeltaN_cycles2to5=max(r['Delta_N'] for r in c[1:]) - min(r['Delta_N'] for r in c[1:]),
                                 spread_u_b=max(r['u_b_next'] for r in c[1:]) - min(r['u_b_next'] for r in c[1:]),
                                 max_bounce_err=max(r['bounce_err_next'] for r in c), max_turn_err=max(r['turn_err'] for r in c), peak=res['peak'])
    print(rtol, out['rtol_%g' % rtol]['sec'], c[-1]['Delta_N'], c[-1]['u_b_next'], out['rtol_%g' % rtol]['spread_DeltaN_cycles2to5'], res['max_constraint_residual_T'], out['rtol_%g' % rtol]['max_bounce_err'], out['rtol_%g' % rtol]['max_turn_err'])
ref = out['rtol_1e-12']['last']
# attractor: different starts
starts = []
for ub in (0.2, 0.6, 1.0, 1.65, 2.5, 4.0, 8.0, 15.0, 25.0, 38.0, 45.0, 60.0, 70.0):
    starts.append((ub, 1e-30, 1e-30))
for rr0, rm0 in ((1e-4, 1e-30), (1e-2, 1e-30), (0.3, 1e-30), (0.6, 1e-30), (1e-30, 1e-3), (1e-3, 1e-3), (0.2, 0.2)):
    starts.append((1.0, rr0, rm0))
rows = []
for ub, rr0, rm0 in starts:
    m = Hot(pot, c_r=1e-5, c_m=1e-29, rtol=1e-10)
    try:
        res = m.run(u_b=ub, rr0=rr0, rm0=rm0, n_bounces=5)
        c = res['cycles']
        rows.append(dict(u_b0=ub, rr0=rr0, rm0=rm0, status=res['status'], first_cycle_DeltaN=c[0]['Delta_N'], first_cycle_n_turn=c[0]['n_turnarounds'],
                         DeltaN=[r['Delta_N'] for r in c], last_DeltaN=c[-1]['Delta_N'], last_u_b=c[-1]['u_b_next'],
                         dev_DeltaN=c[-1]['Delta_N'] - ref['Delta_N'], dev_u_b=c[-1]['u_b_next'] - ref['u_b_next'],
                         last=brief(c[-1])))
        print(ub, rr0, rm0, res['status'], ['%.4f' % r['Delta_N'] for r in c], '%.3e %.3e' % (rows[-1]['dev_DeltaN'], rows[-1]['dev_u_b']))
    except Exception as e:
        rows.append(dict(u_b0=ub, rr0=rr0, rm0=rm0, status='exception: %r' % e)); print(ub, rr0, rm0, 'EXC', e)
out['attractor'] = rows
json.dump(out, open('v2b_convergence_attractor.json', 'w'), indent=1, default=float)
