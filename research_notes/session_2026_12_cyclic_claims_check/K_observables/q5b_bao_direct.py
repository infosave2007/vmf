#!/usr/bin/env python3
"""Q5 (direct test): chi^2 of the DESI DR2 BAO data vector (13 points with full covariance, copied from the repo bundle
verification/data/planck2018_plik_lite_lensing_desi_dr2.npz, the same data the repo's frontier109 script uses) for
(a) flat LCDM, (b) thawing quintessence on an exponential slope lam, (c) free CPL.  Free nuisance: Omega_m and h*r_d (BAO only).
Second block: the same with a Gaussian prior Omega_m = 0.315 +- 0.007 (Planck 2018 LCDM value; a crude stand-in for the CMB, stated as such)."""
import json, math, os
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.optimize import minimize, brentq

HERE = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(HERE, '..', '..', '..', 'verification', 'data', 'planck2018_plik_lite_lensing_desi_dr2.npz')
d = np.load(src, allow_pickle=False)
z_arr = np.asarray(d['desi_z'], float); val = np.asarray(d['desi_val'], float); qty = [str(q) for q in d['desi_qty']]; cov = np.asarray(d['desi_cov'], float)
json.dump(dict(z=z_arr.tolist(), val=val.tolist(), qty=qty, cov=cov.tolist()), open(os.path.join(HERE, 'q5b_desi_dr2_bao_copy.json'), 'w'))
icov = np.linalg.inv(cov)
C = 299792.458
OR = 9.2e-5
zg = np.linspace(0, 2.4, 1201)


def E_cpl(z, om, w0, wa):
    a = 1/(1 + z)
    return np.sqrt(om/a**3 + OR/a**4 + (1 - om - OR)*a**(-3*(1 + w0 + wa))*np.exp(-3*wa*(1 - a)))


def E_thaw(z, om, lam):
    NI = math.log(1e-3)

    def run(V0):
        def rhs(N, y):
            ph, x = y
            rm = 3*om*math.exp(-3*N); rr = 3*OR*math.exp(-4*N)
            V = V0*math.exp(-lam*ph)
            H2 = (rm + rr + V)/(3 - 0.5*x*x)
            dlnH = -0.5*(rm + (4/3)*rr + H2*x*x)/H2
            return [x, -(3 + dlnH)*x + lam*V/H2]
        return solve_ivp(rhs, (NI, 0.0), [0.0, 0.0], method='DOP853', rtol=1e-10, atol=1e-12, dense_output=True)

    def H0(V0):
        s = run(V0); ph, x = s.y[:, -1]
        return math.sqrt((3*om + 3*OR + V0*math.exp(-lam*ph))/(3 - 0.5*x*x)) - 1
    V0 = brentq(H0, 0.3, 30.0, xtol=1e-12)
    s = run(V0)
    N = -np.log(1 + z)
    ph, x = s.sol(N)
    H2 = (3*om*np.exp(-3*N) + 3*OR*np.exp(-4*N) + V0*np.exp(-lam*ph))/(3 - 0.5*x*x)
    return np.sqrt(H2)


def chi2(E, hrd):
    DM = cumulative_trapezoid(1/E, zg, initial=0.0)
    pref = C/(100*hrd)
    pred = np.empty(len(z_arr))
    for i, (z, q) in enumerate(zip(z_arr, qty)):
        dm = pref*np.interp(z, zg, DM); dh = pref/np.interp(z, zg, E)
        pred[i] = dm if q == 'DM_over_rs' else dh if q == 'DH_over_rs' else (z*dm*dm*dh)**(1/3)
    r = pred - val
    return float(r @ icov @ r)


def best(Efun, x0, prior=None):
    def f(p):
        om, hrd = p[0], p[1]
        if not (0.15 < om < 0.6 and 80 < hrd < 120):
            return 1e9
        c = chi2(Efun(om, *p[2:]), hrd)
        if prior:
            c += ((om - prior[0])/prior[1])**2
        return c
    r = minimize(f, x0, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-6, maxiter=4000))
    return r


out = {}
for label, prior in (('BAO_only', None), ('BAO_plus_Omega_m_prior_0.315+-0.007', (0.315, 0.007))):
    blk = {}
    r = best(lambda om: E_cpl(zg, om, -1.0, 0.0), [0.30, 101.0], prior)
    blk['LCDM'] = dict(chi2=r.fun, Omega_m=r.x[0], h_rd=r.x[1])
    def fc(om, w0, wa):
        if not (-3 < w0 < 1 and -5 < wa < 3 and w0 + wa < 0):
            return np.full_like(zg, 1e6)
        return E_cpl(zg, om, w0, wa)
    r = best(fc, [0.33, 97.0, -0.7, -1.0], prior)
    blk['free_CPL'] = dict(chi2=r.fun, Omega_m=r.x[0], h_rd=r.x[1], w0=r.x[2], wa=r.x[3])
    th = []
    for lam in (0.25, 0.5, 0.67, 1.0, 1.4):
        r = best(lambda om, lam=lam: E_thaw(zg, om, lam), [0.30, 101.0], prior)
        th.append(dict(lam=lam, chi2=r.fun, Omega_m=r.x[0], h_rd=r.x[1], dchi2_vs_LCDM=r.fun - blk['LCDM']['chi2']))
        print(label, 'thaw', th[-1], flush=True)
    blk['thawing'] = th
    blk['free_CPL']['dchi2_vs_LCDM'] = blk['free_CPL']['chi2'] - blk['LCDM']['chi2']
    out[label] = blk
    print(label, blk['LCDM'], blk['free_CPL'], flush=True)
json.dump(out, open(os.path.join(HERE, 'q5b_bao_direct.json'), 'w'), indent=1)
