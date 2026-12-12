#!/usr/bin/env python3
"""D5c: mode evolution over the whole run (not only the bounce window), Gaussian cuscuton. Tests the IR band where c_s^2 < 0.
Coefficients A(t), B(t) are tabulated on a grid (dense near the bounce) and splined for the mode ODE."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from dlib import Cusc, Well, Free, Background
from d5b_modes import AB

D = json.load(open('declared.json'))['own_parameters']
cu = Cusc('gauss', mu=D['mu'], chi0=D['chi0'], U0=D['U0'])
out = {'note': 'solution A: zeta=1, zetadot=0 at t=-T. solution B: zeta=0, zetadot=1/T at t=-T. max|zeta| over the run. '
               'exponent = int sqrt(max(0,-c_s^2)) k/a dt over the run. A first version with direct evaluation of the background in the mode ODE was stopped for run time; this version uses splines.'}
for name, pot in (('well', Well(0.5, 2.0)), ('free', Free())):
    for T in (80.0, 1000.0, 10000.0):
        bg = Background(cu, pot, -2.0, T=T)
        tt = np.unique(np.concatenate([np.linspace(-T, T, 200001), np.linspace(-min(T, 40.0), min(T, 40.0), 200001)]))
        d = bg.d(tt)
        rows = []
        for k in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0):
            A, B, _ = AB(bg, tt, k)
            cs2 = B*d['a']**2/(A*k*k)
            expo = float(np.trapezoid(np.sqrt(np.clip(-cs2, 0, None))*k/d['a'], tt))
            lA = CubicSpline(tt, np.log(A)); Bs = CubicSpline(tt, B)
            def rhs(t, y):
                return [y[1]*np.exp(-lA(t)), -Bs(t)*y[0]]
            g = []
            for y0 in ([1.0, 0.0], [0.0, A[0]/T]):
                s = solve_ivp(rhs, (-T, T), y0, method='DOP853', rtol=1e-9, atol=1e-12, dense_output=True)
                z = s.sol(tt)[0]
                g.append((float(np.max(np.abs(z))), float(z[-1])))
            rows.append({'k': k, 'exponent': expo, 'exp(exponent)': float(np.exp(expo)), 'time_with_cs2<0': float(np.trapezoid((cs2 < 0).astype(float), tt)),
                         'cs2_at_-T': float(cs2[0]), 'cs2_at_+T': float(cs2[-1]),
                         'A: max|zeta|': g[0][0], 'A: zeta(T)': g[0][1], 'B: max|zeta|': g[1][0], 'B: zeta(T)': g[1][1]})
        out[f'{name}_T{int(T)}'] = {'chi_range': [float(d['u'][0]), float(d['u'][-1])], 'a_range': [float(d['a'][0]), float(d['a'][-1])],
                                    'P_at_ends': [float(0.5*d['phidot'][0]**2), float(0.5*d['phidot'][-1]**2)], 'rows': rows}
        print(name, T, out[f'{name}_T{int(T)}']['chi_range'], out[f'{name}_T{int(T)}']['a_range'], out[f'{name}_T{int(T)}']['P_at_ends'], flush=True)
        for r in rows:
            print('   k=%-6g expo=%.3f t(cs2<0)=%.1f cs2(-T)=%.3f A:max=%.3e zT=%.3e   B:max=%.3e zT=%.3e' % (r['k'], r['exponent'], r['time_with_cs2<0'], r['cs2_at_-T'], r['A: max|zeta|'], r['A: zeta(T)'], r['B: max|zeta|'], r['B: zeta(T)']), flush=True)
        json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
