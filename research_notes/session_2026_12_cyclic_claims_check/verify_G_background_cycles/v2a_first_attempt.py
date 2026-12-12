#!/usr/bin/env python3
"""v2a: first attempt with the declared baselines (potential A periodic, potential B not periodic). Nothing tuned."""
import json, time
import numpy as np
from vlib import PotA, PotB, Model, table
out = {}
for name, pot, phib in (('A_periodic', PotA(), 2.5), ('B_not_periodic', PotB(), 2.5)):
    m = Model(pot); y0 = m.bounce_state(phib)
    t0 = time.time()
    segs = m.run(y0, 25)
    rows = table(m, segs, y0)
    out[name] = {'parameters': {k: v for k, v in vars(pot).items()}, 'phi_b': phib, 'wall_s': time.time() - t0, 'rows': rows}
    for r in rows[:6] + rows[-2:]:
        print(name, r)
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
