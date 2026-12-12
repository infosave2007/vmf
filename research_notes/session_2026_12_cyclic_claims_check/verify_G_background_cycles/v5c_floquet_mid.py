#!/usr/bin/env python3
"""v5c (added after seeing v5a; not in the declared plan): test-mode Floquet multiplier on backgrounds with intermediate and large Delta N.
Question: for which Delta N does the gradient energy of a long mode fall from bounce to bounce, i.e. |l|^2 exp(-2 Delta N) < 1,
and which Delta N reproduces the quoted decline 2429^(1/8) = 2.65 per cycle?"""
import json
import numpy as np
from vfloq import settle, floquet
from vlib import PotA, Model
out = {'rows': []}
for V0, beta in ((1.0, 30.0), (1.0, 100.0), (3.0, 300.0)):
    for P in (7.6, 7.8, 8.0, 8.2, 8.5, 9.0, 10.0):
        kw = dict(P=P, sigma=0.8, V0=V0, beta=beta)
        m = Model(PotA(**kw)); fp, why = settle(m)
        row = {'par': kw}
        if fp is None:
            row['outcome'] = why
        else:
            phib, r = fp; M, dN, umax = floquet(m, phib); ev = np.linalg.eigvals(M); l = float(np.max(np.abs(ev)))
            row.update({'phi_b': float(phib), 'Delta_N': dN, 'abs_max_multiplier': l, 'ln|l|': float(np.log(l)), 'factor per cycle |l|^2 exp(-2 Delta N)': float(l*l*np.exp(-2*dN)),
                        'log10 factor': float((2*np.log(l) - 2*dN)/np.log(10)), 'max |u| inside the cycle': umax, 'det/exp(-3dN)': float(np.linalg.det(M).real/np.exp(-3*dN))})
        out['rows'].append(row); print(json.dumps(row)[:400], flush=True)
ok = [r for r in out['rows'] if 'Delta_N' in r]
out['summary'] = {'rule': 'gradient energy of a frozen long mode falls from bounce to bounce only if Delta N > ln|l|',
                  'ln|l| range': [min(r['ln|l|'] for r in ok), max(r['ln|l|'] for r in ok)],
                  'Delta N that would give the quoted decline 2.65 per cycle': 'Delta N = ln|l| + 0.487, i.e. between %.2f and %.2f in this family' % (min(r['ln|l|'] for r in ok) + 0.487, max(r['ln|l|'] for r in ok) + 0.487)}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(out['summary'])
