#!/usr/bin/env python3
"""P2: what sets the upper threshold in c_r. Locate the top of the potential between the well and the plateau, and look at the
orbit just below and just above the threshold (does phidot change sign, where does the field stop)."""
import json, math
import numpy as np
from scipy.optimize import brentq
from hotlib import Pot, Hot
out = {}
for co in (20.0, 40.0, 80.0):
    pot = Pot(c_out=co)
    us = np.linspace(2.0, 20.0, 18001); Vp = np.array([pot.VVp(float(u))[1] for u in us]); V = np.array([pot.VVp(float(u))[0] for u in us])
    i = np.where((Vp[:-1] > 0) & (Vp[1:] <= 0))[0]
    utop = float(brentq(lambda u: pot.VVp(u)[1], us[i[0]], us[i[0] + 1])) if len(i) else None
    izero = np.where((V[:-1] < 0) & (V[1:] >= 0))[0]
    o = {'top of the barrier between well and plateau: u': utop, 'V_top/V_DE': pot.VVp(utop)[0]/pot.V_DE if utop else None,
         'V = 0 on the exit flank at u': float(us[izero[0]]) if len(izero) else None}
    thr = json.load(open('p2c_tuning_thresholds.json'))['thresholds']['c_out=%g' % co]['c_r threshold (upper)']
    for nm, c in (('just below', thr*0.98), ('just above', thr*1.05)):
        m = Hot(pot, c_r=c, c_m=1e-24*c, rtol=1e-10)
        r = m.run(m.bounce_state(1.5), n_bounces=3, traj=True)
        tr = r['traj']; ev = r['events']
        ib = [e[1] for e in ev if e[0] == 'bounce']
        tau = np.array([s[0] for s in tr]); sel = tau >= ib[-2]
        v = np.array([s[2][1] for s in tr])[sel]; ph = np.array([s[2][0] for s in tr])[sel]; N = np.array([s[1] for s in tr])[sel]; K = np.array([s[6] for s in tr])[sel]; rr = np.array([s[8] for s in tr])[sel]
        ifz = int(np.argmax(K < 1e-6*rr)) if (K < 1e-6*rr).any() else None        # field frozen by Hubble friction
        o[nm] = {'c_r': c, 'Delta_N': r['cycles'][-1]['Delta_N'], 'Delta_phi/P': r['cycles'][-1]['Delta_phi/P'], 'sign changes of phidot in the last cycle': int(np.sum(np.diff(np.sign(v)) != 0)),
                 'u where the field is frozen during the radiation era': float(ph[ifz] % pot.P) if ifz is not None else None, 'max u reached minus u_b': float(ph.max() - ph[0]),
                 'N_kin': r['cycles'][-1].get('N_kin'), 'eras': {k: r['cycles'][-1].get(k) for k in ('N_rad', 'N_mat', 'N_DE')}}
    out['c_out=%g' % co] = o
out['reading'] = ('the field leaves the bounce, loses its kinetic energy to radiation and Hubble friction and freezes at u_b + sqrt(6) N_kin + about 1.3. '
                  'If this point is beyond the top of the barrier (or, for a wide exit flank, beyond V = 0), it later rolls forward along the plateau: full hot history. '
                  'If not, it sits at V < 0 or rolls back into the well: early turnaround, no matter and dark-energy eras. The threshold in c_r is therefore set by the shape of the potential near the well.')
json.dump(out, open('p2d_threshold_mechanism.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
