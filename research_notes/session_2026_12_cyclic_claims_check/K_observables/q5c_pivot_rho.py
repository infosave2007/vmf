#!/usr/bin/env python3
"""Q5 addition: Gaussian approximation of the DESI DR2 (w0, wa) posteriors with the correlation taken from the quoted pivot
(rho = -sqrt(1 - (sigma_wp/sigma_w0)^2)) instead of calibrating it to Delta chi2 of LCDM.  Shows how approximate the Gaussian picture is:
the LCDM point gets a chi2 different from the quoted Delta chi2_MAP."""
import json, math
from scipy.stats import chi2 as chi2dist, norm
desi = {'DESI+CMB': dict(w0=-0.42, s0=0.21, wa=-1.75, sa=0.58, dchi2=12.5, swp=0.043),
        'DESI+CMB+DESY5': dict(w0=-0.752, s0=0.057, wa=-0.86, sa=0.215, dchi2=21.0, swp=0.024)}
pts = {'LCDM': (-1.0, 0.0), 'quoted end c_de=0.5': (-0.9904, -0.0127), 'quoted end c_de=1.4': (-0.9330, -0.0930),
       'own lam=0.5 (F3)': (-0.9631, -0.0556), 'own lam=1.0 (F3)': (-0.8474, -0.2208), 'own lam=1.4 (F3)': (-0.6862, -0.4264)}
out = {}
for name, d in desi.items():
    rho = -math.sqrt(1 - (d['swp']/d['s0'])**2)
    e = {'rho_from_pivot': rho, 'quoted_dchi2_LCDM': d['dchi2']}
    for pn, (a, b) in pts.items():
        u = (a - d['w0'])/d['s0']; v = (b - d['wa'])/d['sa']
        c2 = (u*u - 2*rho*u*v + v*v)/(1 - rho*rho)
        e[pn] = dict(chi2=c2, n_sigma_2dof=float(norm.isf(chi2dist.sf(c2, 2)/2)))
    for pn in list(pts)[1:]:
        e[pn]['minus_LCDM'] = e[pn]['chi2'] - e['LCDM']['chi2']
    out[name] = e
json.dump(out, open('q5c_pivot_rho.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
