#!/usr/bin/env python3
"""V3c: convergence of the delta N derivatives for the w = 0.3 feature (the w = 0.6 rows of v3b are NOT reliable:
exp(b phi) times the Gaussian tail moves the effective feature to phi = b w^2 where chi is very light; N_chi is 1e-3 or less
and the second derivative is at the noise level, 3-point and 5-point values differ). Also: dependence on the initial time."""
import json
from v3b_deltaN import derivs, N_of
out = []
for (c, D, V1, beta) in ((4.0, 0.0154, 30.0, 0.0), (5.07, 0.0162, 10.0, 0.0), (4.0, 0.0154, 30.0, 1.0)):
    for Hf in (-1e3, -1e4, -1e5):
        for h in (1e-3, 2e-3, 4e-3):
            r = derivs(c, D, V1, 0.3, beta, h=h, Hf=Hf)
            r.update(dict(c=c, V1=V1, beta=beta, Hf=Hf, h=h)); out.append(r)
            print('c=%.2f V1=%g beta=%g Hf=%g h=%g N_chi=%+.6e N_chichi=%+.6e fNL=%+.4f' % (c, V1, beta, Hf, h, r['N_chi'], r['N_chichi'], r['fNL']))
json.dump(out, open('v3c_deltaN_convergence.json', 'w'), indent=1)
