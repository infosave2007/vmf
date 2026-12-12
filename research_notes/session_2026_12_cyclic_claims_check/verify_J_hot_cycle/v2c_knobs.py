#!/usr/bin/env python3
"""P2: which numbers are knobs. One parameter changed at a time around the declared first-attempt model."""
import json, math, warnings
warnings.filterwarnings('ignore')
from vhot import Pot, Hot, brief

BASE = dict(V_DE=1e-112, V0=0.3, c_in=8.0, c_out=30.0, P=75.0, lam=1.0, u_ref=20.0)

def limit_cycle(c_r=1e-5, c_m=1e-29, nb=5, n=4, K_d=None, rtol=1e-10, u_b=1.65, **kw):
    p = dict(BASE); p.update(kw)
    m = Hot(Pot(**p), c_r=c_r, c_m=c_m, n=n, K_d=K_d, rtol=rtol)
    res = m.run(u_b=u_b, n_bounces=nb)
    c = res['cycles']
    if len(c) < 2:
        return dict(status=res['status'], cycles=len(c))
    last, prev = c[-1], c[-2]
    d = brief(last); d['status'] = res['status']
    d['stationary_dDN'] = abs(last['Delta_N'] - prev['Delta_N'])
    d['period2_dDN'] = abs(last['Delta_N'] - c[-3]['Delta_N']) if len(c) >= 3 else None
    d['Om_m_max'] = res['peak']['Om_m']
    for k in ('rr_b_next', 'rm_b_next', 'w_today', 'E_today', 'N_today_to_turn', 'T_today_GeV', 'u_reh', 'u_today', 'u_turn', 'rho_r_reh'):
        d[k] = last.get(k)
    return d

if __name__ == '__main__':
    out = {}
    def rec(name, **kw):
        try:
            d = limit_cycle(**kw)
        except Exception as e:
            d = dict(status='exception %r' % e)
        out[name] = d
        g = lambda k: ('%.4f' % d[k]) if d.get(k) is not None else '  --  '
        print('%-22s DN %s kin %s rad %s mat %s DE %s con %s z_eq %s T_reh %s stat %s' % (name, g('Delta_N'), g('N_kin'), g('N_rad'), g('N_mat'), g('N_DE'), g('N_contraction'),
              ('%.0f' % d['z_eq']) if d.get('z_eq') else '--', ('%.3e' % d['T_reh_GeV']) if d.get('T_reh_GeV') else '--', ('%.1e' % d['stationary_dDN']) if d.get('stationary_dDN') is not None else d.get('status')), flush=True)
    rec('base')
    for f in (0.01, 0.1, 10, 100):
        rec('c_r x%g' % f, c_r=1e-5*f, c_m=1e-29*f)      # c_m/c_r kept
    for f in (0.1, 10):
        rec('c_m x%g' % f, c_m=1e-29*f)
    for lam in (0.5, 0.7, 1.3, 1.4):
        rec('lam %g' % lam, lam=lam)
    for P in (60, 65, 70, 85, 97.5):
        rec('P %g' % P, P=P)
    for co in (15, 20, 40):
        rec('c_out %g' % co, c_out=co)
    for ci in (6, 10, 14):
        rec('c_in %g' % ci, c_in=ci, P=75.0 + (258/ci - 258/8))    # keep the plateau length roughly
    for V0 in (0.1, 0.6):
        rec('V0 %g' % V0, V0=V0)
    for VDE, P in ((1e-60, 75 - 120/8), (1e-90, 75 - 50.7/8), (1e-112*0.24, 75.0)):
        rec('V_DE %g (P %.2f)' % (VDE, P), V_DE=VDE, P=P)
    json.dump(out, open('v2c_knobs.json', 'w'), indent=1, default=float)
