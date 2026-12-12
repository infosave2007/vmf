#!/usr/bin/env python3
"""V8: extra checks added after the declaration (listed as deviations).
(a) inferred reported set (mu=0.5, U0=0.05, chi0=1, free scalar): long-mode growth inside the reported window |t| <= 80 and beyond.
(b) repo function with Bianchi I shear: does the bounce survive.
(c) builder's free scalar control numbers for |H| x15.6 (r = 0.4), analytic."""
import json
import numpy as np
from scipy.optimize import brentq
from vlib import Gauss, FreeV, RepoLQC, TwoExp, TwoSided, bounce_data
from v5c_longrun import long_case

out = {}
gi = Gauss(0.5, 0.05, 1.0)
y0, _ = bounce_data(gi, FreeV(), 0.0)
for T in (80.0, 1000.0, 10000.0):
    print('inferred', T, flush=True)
    out[f'inferred_free_T{int(T)}'] = long_case(gi, FreeV(), 0.0, y0, T, [0.003, 0.01, 0.03, 0.1, 0.3])
# (b)
cu = RepoLQC(3.0)
rows = []
ss = np.linspace(-30, 30, 60001)
for name, pot in (('free', FreeV()), ('well', TwoExp(0.02, 3.0, 4.0))):
    for f in (1e-8, 1e-2, 0.5, 0.99, 1 - 1e-8):
        ts = TwoSided(cu, pot, 0.5, -30.0, 30.0, f_b=f)
        Y = ts.y(ss); ph, p, N, t = Y
        rs = ts.s0*np.exp(-6*N)
        res = 3*cu.H(ss)**2 - (p*p/2 + pot.V(ph) + cu.U(ss) + rs)
        rows.append({'matter': name, 'f_b': f, 'solver_ok': ts.ok, 'finite': bool(np.all(np.isfinite(Y))), 'max residual/rho_c': float(np.max(np.abs(res))/3.0),
                     'rho_sigma_b/rho_c': float(ts.s0/3.0), 'Hdot_b': float(cu.h(0.0)*(ts.y(0.0)[1, 0]**2 + 2*ts.s0)),
                     'Omega_sigma at s=-30, +30': [float(rs[0]/(3*cu.H(-30.0)**2)), float(rs[-1]/(3*cu.H(30.0)**2))]})
        print(rows[-1])
out['repo_function_with_shear'] = rows
# (c)
def efolds_free(r):
    f = lambda xx: xx*np.exp(-xx*xx/2)
    x1 = brentq(lambda xx: f(xx) - f(1.0)/15.6, 1.0, 6.0)
    E = lambda xx: np.exp(-xx*xx/2)*(1 + (r/2)*xx*xx*np.exp(-xx*xx/2))
    dN = np.log(E(1.0)/E(x1))/6
    return x1, dN, np.exp(6*dN)/15.6**2
out['free scalar, |H| x15.6 (analytic a^-6 = E): r = 0.4 (builder), 8/15 (inferred), own'] = {str(r): [float(v) for v in efolds_free(r)] for r in (0.4, 8/15, 2*0.25/(3*0.7**4))}
out['builder quoted for r = 0.4'] = [0.653, 0.207]
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out['free scalar, |H| x15.6 (analytic a^-6 = E): r = 0.4 (builder), 8/15 (inferred), own'], indent=1))
