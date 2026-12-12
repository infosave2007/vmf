#!/usr/bin/env python3
"""V1d: the stress case s = 0.01, rho_w = 1000 rho_t that failed in v1c (bad slow-roll start, see vlib.start_on_plateau).
Also s = 0.01, rho_w = 300 rho_t. Same measures as v1c."""
import json
import numpy as np
from vlib import Law, Pot
from v1c_turnaround import study

kap = [1e-3, 1e-2, 1e-1, 0.3, 1.0, 2.0, 3.0, 5.0, 10.0]
res = {}
for rw in (300, 1000):
    law = Law(s=0.01, rho_w=3e-7*rw); pot = Pot(L=11.5)
    for wname, win in (('rule30', None), ('fixed[-3,0.3]', (-3.0, 0.3)), ('full', 'full')):
        lab = 's=0.01 rw=%d %s' % (rw, wname)
        try:
            r = study(law, pot, kap, lab, fixed_window=win)
        except Exception as ex:
            res[lab] = {'error': repr(ex)}; print(lab, 'ERROR', repr(ex)); continue
        res[lab] = r
        fr = [x['max_frozen'] for x in r['rows']]; E = [x['E_wkb'] for x in r['rows']]; zz = [abs(x['max_from_zdot']) for x in r['rows']]
        print('%-28s r_T=%+.3f win=[%.1f,%.1f]tau dN=[%.2f,%.2f] maxfrozen=%.3f(k=%g) Emax=%.3f(k=%g) max_from_zdot=%.2f(k=%g) reached=%s' % (lab, r['r_T=Hdot/P'], r['t1_minus_tT_over_tau'], r['t2_minus_tT_over_tau'], r['N1_minus_NT'], r['N2_minus_NT'], max(fr), kap[int(np.argmax(fr))], max(E), kap[int(np.argmax(E))], max(zz), kap[int(np.argmax(zz))], r['ratio_reached_before_after']), flush=True)
json.dump(res, open('v1d_widest_case.json', 'w'), indent=1)
