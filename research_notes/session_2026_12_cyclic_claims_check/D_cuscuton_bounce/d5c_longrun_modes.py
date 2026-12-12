#!/usr/bin/env python3
"""D5c: mode evolution over the whole run (not only the bounce window), Gaussian cuscuton. Tests the IR band where c_s^2 < 0."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from dlib import Cusc, Well, Free, Background
from d5b_modes import AB

D = json.load(open('declared.json'))['own_parameters']
cu = Cusc('gauss', mu=D['mu'], chi0=D['chi0'], U0=D['U0'])
out = {'note': 'solution A: zeta=1, zetadot=0 at t=-T. solution B: zeta=0, Pi=A zetadot = A(-T)/T at t=-T. growth = max|zeta| over the run. '
               'exponent = int sqrt(max(0,-c_s^2)) k/a dt over the run.'}
for name, pot in (('well', Well(0.5, 2.0)), ('free', Free())):
    for T in (80.0, 1000.0, 10000.0):
        bg = Background(cu, pot, -2.0, T=T)
        tt = np.linspace(-T, T, 400001)
        d = bg.d(tt)
        rows = []
        for k in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0):
            A, B, _ = AB(bg, tt, k)
            cs2 = B*d['a']**2/(A*k*k)
            expo = float(np.trapezoid(np.sqrt(np.clip(-cs2, 0, None))*k/d['a'], tt))
            def rhs(t, y):
                A_, B_, _ = AB(bg, t, k)
                return [y[1]/A_[0], -B_[0]*y[0]]
            A0 = AB(bg, -T, k)[0][0]
            g = []
            for y0 in ([1.0, 0.0], [0.0, A0/T]):
                s = solve_ivp(rhs, (-T, T), y0, method='DOP853', rtol=1e-9, atol=1e-12, dense_output=True)
                z = s.sol(tt)[0]
                g.append((float(np.max(np.abs(z))), float(z[-1])))
            rows.append({'k': k, 'exponent': expo, 'exp(exponent)': float(np.exp(expo)), 'time_with_cs2<0': float(np.trapezoid((cs2 < 0).astype(float), tt)),
                         'A: max|zeta|': g[0][0], 'A: zeta(T)': g[0][1], 'B: max|zeta|': g[1][0], 'B: zeta(T)': g[1][1]})
        out[f'{name}_T{int(T)}'] = {'chi_range': [float(d['u'][0]), float(d['u'][-1])], 'a_range': [float(d['a'][0]), float(d['a'][-1])],
                                    'P_end': float(0.5*d['phidot'][-1]**2), 'cs2_IR(k=1e-3) at -T, +T': None, 'rows': rows}
        print(name, T, out[f'{name}_T{int(T)}']['chi_range'], out[f'{name}_T{int(T)}']['a_range'])
        for r in rows:
            print('   k=%-6g expo=%.3f t(cs2<0)=%.1f  A:max=%.3e zT=%.3e   B:max=%.3e zT=%.3e' % (r['k'], r['exponent'], r['time_with_cs2<0'], r['A: max|zeta|'], r['A: zeta(T)'], r['B: max|zeta|'], r['B: zeta(T)']))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
