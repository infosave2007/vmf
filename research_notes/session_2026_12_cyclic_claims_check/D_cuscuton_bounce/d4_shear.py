#!/usr/bin/env python3
"""D4: Bianchi I shear with back-reaction. rho_sigma = S0/a^6 enters the constraint and the chi equation (d1_background.py):
   3H^2 = phidot^2/2 + V + U + rho_sigma,  chidot = 3 mu^2 (phidot^2 + 2 rho_sigma)/(3 mu^4 - 2 U'').
f = rho_sigma/(rho_sigma + phidot^2/2) at the anchor (chi = -2 chi0, phi = 0). Declared scan."""
import json
import numpy as np
from dlib import Cusc, Well, Free, Background

D = json.load(open('declared.json'))['own_parameters']
cu = Cusc('gauss', mu=D['mu'], chi0=D['chi0'], U0=D['U0'])
fs = [0.0, 1e-12, 1e-8, 1e-4, 1e-2, 0.1, 0.5, 0.9, 0.99, 0.999, 1 - 1e-9]
out = {'definition': 'Omega_sigma = rho_sigma/(3H^2) (diverges at H=0); regular measures: rho_sigma/U0 and rho_sigma/(rho_sigma+rho_phi)'}
for name, pot in (('well', Well(0.5, 2.0)), ('free', Free())):
    rows = []
    for f in fs:
        row = {'f_anchor': f}
        try:
            bg = Background(cu, pot, -2.0, T=80.0, f_shear=f)
            row['bounce'] = bg.t_b is not None
            tt = np.linspace(bg.t_min, bg.t_max, 80001)
            d = bg.d(tt)
            row.update({'max_residual': float(np.max(np.abs(d['residual']))), 'min_den': float(d['den'].min()), 'min_chidot': float(d['chidot'].min()),
                        'all_finite': bool(all(np.isfinite(d[q]).all() for q in ('H', 'Hdot', 'phidot', 'rho_sigma', 'a'))),
                        'max|phidot|': float(np.max(np.abs(d['phidot']))), 'max rho_sigma': float(d['rho_sigma'].max()),
                        'chi_range': [float(d['u'][0]), float(d['u'][-1])]})
            if row['bounce']:
                db = bg.d(np.array([bg.t_b]))
                row['at_bounce'] = {'t': bg.t_b, 'H': float(db['H'][0]), 'Hdot': float(db['Hdot'][0]), 'rho_sigma': float(db['rho_sigma'][0]),
                                    'rho_phi': float(db['rho_phi'][0]), 'rho_sigma/U0': float(db['rho_sigma'][0]/D['U0']),
                                    'rho_sigma/(rho_sigma+rho_phi)': float(db['rho_sigma'][0]/(db['rho_sigma'][0] + db['rho_phi'][0])),
                                    'a': float(db['a'][0])}
                # compare shear fraction at equal |H| = H_max (chi = -chi0 and +chi0) and at chi = -2, +2
                for ua, ub in ((-1.0, 1.0), (-2.0, 2.0), (-3.0, 3.0)):
                    try:
                        ta, tb_ = bg.t_of_u(ua), bg.t_of_u(ub)
                        da, db2 = bg.d(np.array([ta])), bg.d(np.array([tb_]))
                        fa = float(da['rho_sigma'][0]/(da['rho_sigma'][0] + da['rho_phi'][0])) if f > 0 else 0.0
                        fb = float(db2['rho_sigma'][0]/(db2['rho_sigma'][0] + db2['rho_phi'][0])) if f > 0 else 0.0
                        row[f'frac_shear_of_matter at chi={ua:+.0f} / {ub:+.0f}'] = [fa, fb]
                        row[f'Omega_sigma=rho_sigma/3H^2 at chi={ua:+.0f} / {ub:+.0f}'] = [float(da['rho_sigma'][0]/(3*da['H'][0]**2)), float(db2['rho_sigma'][0]/(3*db2['H'][0]**2))]
                    except Exception as ex:
                        row[f'chi={ua:+.0f}/{ub:+.0f}'] = 'outside run'
        except Exception as ex:
            row['error'] = repr(ex)
        rows.append(row)
    out[name] = rows
out['analytic'] = ('Shear enters exactly like extra stiff kinetic energy. chi stays monotonic, H = U\'(chi)/(3mu^2) is still slaved to chi, and the '
                   'total non-cuscuton energy rho_phi + rho_sigma = 3H^2 - U(chi) <= U0 is bounded. In Bianchi I the bounce at chi = 0 cannot be prevented '
                   'by shear; rho_sigma at the bounce is at most U0 - V(phi_b).')
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
for name in ('well', 'free'):
    print(name)
    for r in out[name]:
        if 'error' in r:
            print('  f=%g ERROR %s' % (r['f_anchor'], r['error'])); continue
        b = r.get('at_bounce', {})
        print('  f=%-8g bounce=%s res=%.1e finite=%s  at bounce: Hdot=%.4f rs/U0=%.3e frac=%.3e | frac(-1/+1)=%s  Om(-2/+2)=%s frac(-2/+2)=%s' % (
            r['f_anchor'], r['bounce'], r['max_residual'], r['all_finite'], b.get('Hdot', np.nan), b.get('rho_sigma/U0', np.nan), b.get('rho_sigma/(rho_sigma+rho_phi)', np.nan),
            np.array2string(np.array(r.get('frac_shear_of_matter at chi=-1 / +1', [np.nan]*2)), precision=3),
            np.array2string(np.array(r.get('Omega_sigma=rho_sigma/3H^2 at chi=-2 / +2', [np.nan]*2)), precision=3),
            np.array2string(np.array(r.get('frac_shear_of_matter at chi=-2 / +2', [np.nan]*2)), precision=3)))
