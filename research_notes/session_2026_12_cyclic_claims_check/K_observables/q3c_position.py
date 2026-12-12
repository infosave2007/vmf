#!/usr/bin/env python3
"""Q3 extension (added after the main scan, said so in the report): sensitivity of f_NL at (c, A) = (10, 0.8), variant 'sat',
to the position of the bending feature = length of the kinetic phase between the end of ekpyrosis (phi_e) and the conversion (phi_c = 0).
Kinetic e-folds before conversion = (phi_e - phi_c)/sqrt(6)."""
import json, math
import q3lib as q
out = []
for phi_e in (1.5, 2.0, 3.0, 4.5, 6.0):
    q.PHI_E = phi_e
    for w in (0.3, 0.6):
        try:
            K = q.calibrate_K(10.0, w, 'sat')
            d = q.derivs(10.0, 0.8/K, w, 'sat')
            d2 = q.derivs(10.0, 0.8/K, w, 'sat', Hf=-1e5)
            r = dict(phi_e_minus_phi_c=phi_e, kinetic_efolds_before_conversion=phi_e/math.sqrt(6), w=w, fNL=d['fNL'], fNL_Hf1e5=d2['fNL'], N_chi=d['N_chi'])
        except Exception as ex:
            r = dict(phi_e_minus_phi_c=phi_e, w=w, error=str(ex)[:100])
        out.append(r); print(r, flush=True)
json.dump(out, open('q3c_position.json', 'w'), indent=1)
