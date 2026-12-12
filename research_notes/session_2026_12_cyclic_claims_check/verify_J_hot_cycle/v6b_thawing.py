#!/usr/bin/env python3
"""P6 / V4: thawing line of a canonical field on an exponential plateau, own integration in autonomous variables
x = phidot/(sqrt6 H), y = sqrt(V/3)/H (matter + field), frozen start in the matter era, today at Omega_phi = 0.685.
Compared with the quoted pairs and with the DESI DR2 values read in arXiv 2503.14738 (TeX source, table of cosmological constraints)."""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

S6 = math.sqrt(6.0)
def rhs(N, s, lam):
    x, y = s
    q = 1.5*(2*x*x + (1 - x*x - y*y))
    return [-3*x + 0.5*S6*lam*y*y + x*q, -0.5*S6*lam*x*y + y*q]

def thaw(lam, OL=0.685):
    ev = lambda N, s, lam: s[0]**2 + s[1]**2 - OL
    ev.terminal = True; ev.direction = 1
    sol = solve_ivp(rhs, (0, 40), [0.0, 1e-6], args=(lam,), rtol=1e-11, atol=1e-14, events=[ev], dense_output=True)
    N0 = sol.t_events[0][0]
    a = np.linspace(1/3.0, 1.0, 400)
    st = sol.sol(N0 + np.log(a))
    w = (st[0]**2 - st[1]**2)/(st[0]**2 + st[1]**2)
    w0 = w[-1]
    wa_deriv = -(w[-1] - w[-2])/(a[-1] - a[-2])
    A = np.vstack([np.ones_like(a), 1 - a]).T
    w0_fit, wa_fit = np.linalg.lstsq(A, w, rcond=None)[0]
    wa_2pt = (w[np.argmin(abs(a - 0.5))] - w0)/0.5
    return dict(lam=lam, w0=float(w0), wa_derivative=float(wa_deriv), w0_fit_z_lt_2=float(w0_fit), wa_fit_z_lt_2=float(wa_fit), wa_two_point_a_half=float(wa_2pt),
                one_plus_w0_over_lam2=float((1 + w0)/lam**2), ratio_wa_over_1_plus_w0_derivative=float(wa_deriv/(1 + w0)), ratio_fit=float(wa_fit/(1 + w0_fit)),
                w_min=float(w.min()), phantom_crossing=bool(w.min() < -1))

out = {}
out['scherrer_sen_coefficient_at_0.685'] = (1/math.sqrt(0.685) - (1/0.685 - 1)*math.atanh(math.sqrt(0.685)))**2/3
out['slopes'] = [thaw(l) for l in (0.2, 0.5, 0.75, 1.0, 1.4)]
for r in out['slopes']: print(r)
# slope that reproduces the quoted w0 at the two ends of the quoted range
quoted = [(0.5, -0.9904, -0.0127), (1.4, -0.9330, -0.0930)]
rows = []
for cde, w0q, waq in quoted:
    lam = brentq(lambda l: thaw(l)['w0'] - w0q, 0.05, 2.0)
    r = thaw(lam); r.update(c_de_quoted=cde, w0_quoted=w0q, wa_quoted=waq, lam_eff_over_c_de=lam/cde, quoted_ratio_wa_over_1_plus_w0=waq/(1 + w0q),
                            quoted_one_plus_w0_over_c_de2=(1 + w0q)/cde**2)
    rows.append(r); print(r)
out['quoted_pairs'] = rows
# DESI DR2 (read in the TeX source of arXiv 2503.14738, table tab:cosmo_constraints)
desi = {'DESI+CMB': (-0.42, 0.21, -1.75, 0.58, 3.1), 'DESI+CMB+Pantheon+': (-0.838, 0.055, -0.62, 0.22, 2.8), 'DESI+CMB+Union3': (-0.667, 0.088, -1.09, 0.31, 3.8), 'DESI+CMB+DESY5': (-0.752, 0.057, -0.86, 0.23, 4.2)}
d = {}
for name, (w0, s0, wa, sa, sig) in desi.items():
    d[name] = dict(w0=w0, sigma_w0=s0, wa=wa, sigma_wa_toward_zero=sa, LCDM_rejected_sigma_quoted_in_paper=sig,
                   quoted_pair_1_distance_sigma=dict(w0=(-0.9904 - w0)/s0, wa=(-0.0127 - wa)/sa),
                   quoted_pair_2_distance_sigma=dict(w0=(-0.9330 - w0)/s0, wa=(-0.0930 - wa)/sa),
                   LCDM_marginal_distance_sigma=dict(w0=(-1 - w0)/s0, wa=(0 - wa)/sa))
out['DESI_DR2'] = d
out['note'] = 'Marginal one-dimensional distances only. w0 and wa are strongly anti-correlated in the DESI posteriors, so these are not a joint significance; the joint preference over LCDM is the number quoted in the paper.'
for k, v in d.items(): print(k, v)
json.dump(out, open('v6b_thawing.json', 'w'), indent=1)
