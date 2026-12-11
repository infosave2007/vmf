"""Verifier V2b: n = 1/2 gate (g = |1 - W^2/W0^2|) cusp at W0 pins W exactly at W0 (g = 0, GR).
Cusp force of the gated term at W0 in GR background (s = 2 sqrt(x)): (2/3) rho_c x^2 / W0 (scale and amp alike,
leading order); thermal push at W0: high-T and full one-loop (V2 functions)."""
import json, math
import importlib.util, sys
src = open('v2_scale_selfconsistent.py').read()
ns = {}
exec(src[:src.index("out = {'T0': T0}")], ns)
rc, W0, force = ns['rc'], ns['W0'], ns['force']
from scipy.optimize import brentq
out = {}
for model in ('highT', 'full'):
    for gstar in (25.25, 47.5, 61.75):
        ar = math.pi**2 / 30 * gstar
        f = lambda T: (2 / 3) * rc * ((ar * T**4) / rc)**2 / W0 - force(W0, T, model)
        import numpy as np
        Ts = np.linspace(150, 900, 751); v = [f(T) for T in Ts]
        k = max(i for i in range(750) if v[i] < 0 <= v[i + 1])
        Tp = brentq(f, Ts[k], Ts[k + 1])
        out[f'{model}/g*={gstar}'] = {'T_pin_MeV': Tp, 'x=rho/rho_c': ar * Tp**4 / rc}
json.dump(out, open('v2b_pinning.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
