#!/usr/bin/env python3
"""Q5/Q6: thawing quintessence on an exponential slope, (w0, wa), comparison with DESI DR2.
8 pi G = 1, H0 = 1.  Canonical scalar, V = V0 exp(-lam phi), frozen (phi' = 0) at a_i = 1e-3, matter + radiation, flat,
Omega_m = 0.315 today (V0 found by root finding: this is a calibration, said so).
CPL conventions (declared in advance):
 F1: w0 = w(a=1), wa = -dw/da at a = 1
 F2: least squares of w(a) on a uniform grid in a over 0 <= z <= 2
 F3: least squares of ln H(z) and ln D_M(z) on a uniform grid in z over 0 < z <= 2.33 at fixed Omega_m (what distance data see)
"""
import json, math
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid, quad
from scipy.optimize import brentq, least_squares, minimize

OM, OR = 0.315, 9.2e-5
NI = math.log(1e-3)


def integrate(lam, V0, N_end=0.0, dense=True):
    rm0, rr0 = 3*OM, 3*OR

    def rhs(N, y):
        ph, x = y
        rm = rm0*math.exp(-3*N); rr = rr0*math.exp(-4*N)
        V = V0*math.exp(-lam*ph)
        H2 = (rm + rr + V)/(3 - 0.5*x*x)
        dlnH = -0.5*(rm + (4/3)*rr + H2*x*x)/H2
        return [x, -(3 + dlnH)*x + lam*V/H2]
    s = solve_ivp(rhs, (NI, N_end), [0.0, 0.0], method='DOP853', rtol=1e-11, atol=1e-13, dense_output=dense)
    return s, rhs


def obs(lam, V0, N):
    s, _ = integrate(lam, V0, max(0.0, float(np.max(N))))
    ph, x = s.sol(N)
    rm = 3*OM*np.exp(-3*N); rr = 3*OR*np.exp(-4*N)
    V = V0*np.exp(-lam*ph)
    H2 = (rm + rr + V)/(3 - 0.5*x*x)
    K = 0.5*H2*x*x
    return dict(H=np.sqrt(H2), w=(K - V)/(K + V), Ode=(K + V)/(3*H2), phi=ph, x=x, V=V)


def solve_V0(lam):
    f = lambda V0: obs(lam, V0, np.array([0.0]))['H'][0] - 1.0
    return brentq(f, 0.5, 20.0, xtol=1e-13)


def cpl_E(z, w0, wa):
    a = 1/(1 + z)
    ode = (1 - OM - OR)*a**(-3*(1 + w0 + wa))*np.exp(-3*wa*(1 - a))
    return np.sqrt(OM/a**3 + OR/a**4 + ode)


def fits(lam):
    V0 = solve_V0(lam)
    r = {'lam': lam, 'V0': V0}
    o0 = obs(lam, V0, np.array([-1e-3, 0.0, 1e-3]))
    w0 = float(o0['w'][1]); dwdN = float((o0['w'][2] - o0['w'][0])/2e-3)
    r['F1'] = dict(w0=w0, wa=-dwdN)            # dw/da at a = 1 equals dw/dN
    r['Omega_de_today'] = float(o0['Ode'][1]); r['x_today (dphi/dN)'] = float(o0['x'][1]); r['phi_today'] = float(o0['phi'][1])
    a = np.linspace(1/3, 1, 200)
    w = obs(lam, V0, np.log(a))['w']
    Amat = np.vstack([np.ones_like(a), 1 - a]).T
    c2 = np.linalg.lstsq(Amat, w, rcond=None)[0]
    r['F2'] = dict(w0=float(c2[0]), wa=float(c2[1]))
    z = np.linspace(0.0, 2.33, 400)
    H = obs(lam, V0, -np.log(1 + z))['H']
    DM = cumulative_trapezoid(1/H, z, initial=0.0)

    def resid(p):
        E = cpl_E(z, p[0], p[1])
        D = cumulative_trapezoid(1/E, z, initial=0.0)
        return np.concatenate([np.log(E/H), np.log(D[1:]/DM[1:])])
    ls = least_squares(resid, [w0, -dwdN], xtol=1e-14, ftol=1e-14)
    r['F3'] = dict(w0=float(ls.x[0]), wa=float(ls.x[1]), max_abs_frac_residual=float(np.max(np.abs(ls.fun))))
    r['w_min_over_history'] = float(np.min(obs(lam, V0, np.linspace(NI, 0, 400))['w']))
    r['wa_over_(1+w0)_F1'] = -dwdN/(1 + w0) if 1 + w0 > 0 else None
    # Scherrer-Sen estimate of 1 + w0 (0712.3450): (lam^2/3) [1/sqrt(Ode) - (1/Ode - 1) atanh(sqrt(Ode))]^2
    Od = 1 - OM
    r['Scherrer_Sen_1+w0'] = (lam**2/3)*(1/math.sqrt(Od) - (1/Od - 1)*math.atanh(math.sqrt(Od)))**2
    return r


def future(lam, V0, N_list):
    """Q6: evolution into the future on the same exponential slope (no cliff)"""
    o = obs(lam, V0, np.array(N_list))
    Nf = np.linspace(0, max(N_list), 4000)
    of = obs(lam, V0, Nf)
    t = cumulative_trapezoid(1/of['H'], Nf, initial=0.0)   # in units 1/H0
    out = []
    for N in N_list:
        i = int(np.argmin(abs(Nf - N)))
        out.append(dict(N=N, w=float(of['w'][i]), dphi_from_today=float(of['phi'][i] - of['phi'][0]), x=float(of['x'][i]), Ode=float(of['Ode'][i]),
                        t_H0=float(t[i]), V_over_V_today=float(of['V'][i]/of['V'][0])))
    return out


if __name__ == '__main__':
    out = {'params': dict(Omega_m=OM, Omega_r=OR, a_i=1e-3)}
    lams = [round(0.25 + 0.05*i, 2) for i in range(24)]
    tab = [fits(l) for l in lams]
    out['table'] = tab
    for r in tab:
        print('lam=%.2f  F1: w0=%.4f wa=%.4f | F2: %.4f %.4f | F3: %.4f %.4f | wa/(1+w0)=%.3f  SS 1+w0=%.4f own=%.4f  x0=%.3f' % (
            r['lam'], r['F1']['w0'], r['F1']['wa'], r['F2']['w0'], r['F2']['wa'], r['F3']['w0'], r['F3']['wa'], r['wa_over_(1+w0)_F1'], r['Scherrer_Sen_1+w0'], 1 + r['F1']['w0'], r['x_today (dphi/dN)']))
    # which slope reproduces the quoted ends of w0 (convention F1)?
    quoted = {'w0_at_c_de=0.5': -0.9904, 'w0_at_c_de=1.4': -0.9330, 'wa_at_c_de=0.5': -0.0127, 'wa_at_c_de=1.4': -0.0930}
    out['quoted'] = quoted
    inv = {}
    for conv in ('F1', 'F2', 'F3'):
        f = lambda l, target: fits(l)[conv]['w0'] - target
        l1 = brentq(f, 0.1, 1.4, args=(-0.9904,), xtol=1e-6); l2 = brentq(f, 0.1, 1.6, args=(-0.9330,), xtol=1e-6)
        inv[conv] = dict(lam_for_w0_m0p9904=l1, wa_there=fits(l1)[conv]['wa'], lam_for_w0_m0p9330=l2, wa_there_2=fits(l2)[conv]['wa'],
                         ratio_to_quoted_c_de=[l1/0.5, l2/1.4])
    out['slope_that_reproduces_quoted_w0'] = inv
    print(json.dumps(inv, indent=1))

    # DESI DR2 (2503.14738 eqs. 24-28, table of Delta chi2_MAP): Gaussian approximation, correlation calibrated to the quoted Delta chi2 of LCDM
    desi = {
        'DESI+CMB': dict(w0=-0.42, s0=0.21, wa=-1.75, sa=0.58, dchi2=12.5, sig='3.1', zp=0.53, wp=-1.024, swp=0.043),
        'DESI+CMB+Pantheon+': dict(w0=-0.838, s0=0.055, wa=-0.62, sa=0.205, dchi2=10.7, sig='2.8'),
        'DESI+CMB+Union3': dict(w0=-0.667, s0=0.088, wa=-1.09, sa=0.29, dchi2=17.4, sig='3.8'),
        'DESI+CMB+DESY5': dict(w0=-0.752, s0=0.057, wa=-0.86, sa=0.215, dchi2=21.0, sig='4.2', zp=0.31, wp=-0.954, swp=0.024),
    }
    from scipy.stats import chi2 as chi2dist, norm

    def chi2pt(d, rho, w0, wa):
        u = (w0 - d['w0'])/d['s0']; v = (wa - d['wa'])/d['sa']
        return (u*u - 2*rho*u*v + v*v)/(1 - rho*rho)

    def nsig(dc):
        p = chi2dist.sf(dc, 2)
        return float(norm.isf(p/2))
    res = {}
    for name, d in desi.items():
        f = lambda rho: chi2pt(d, rho, -1.0, 0.0) - d['dchi2']
        # scan for roots in (-0.999, 0)
        rr = np.linspace(-0.995, -0.05, 400); vals = [f(x) for x in rr]
        roots = [brentq(f, rr[i], rr[i+1]) for i in range(len(rr)-1) if vals[i]*vals[i+1] < 0]
        e = dict(quoted=d, rho_roots_reproducing_LCDM_dchi2=roots, chi2_LCDM_if_rho_0=chi2pt(d, 0.0, -1.0, 0.0))
        if 'zp' in d:
            e['rho_from_pivot_width'] = -math.sqrt(1 - (d['swp']/d['s0'])**2)
            e['rho_from_pivot_redshift'] = -(d['zp']/(1 + d['zp']))*d['sa']/d['s0']
        rows = []
        for rho in roots:
            for r in tab:
                if abs(r['lam']*20 - round(r['lam']*20)) < 1e-9 and r['lam'] in (0.25, 0.5, 0.7, 1.0, 1.2, 1.4):
                    for conv in ('F1', 'F3'):
                        c2 = chi2pt(d, rho, r[conv]['w0'], r[conv]['wa'])
                        rows.append(dict(rho=rho, lam=r['lam'], conv=conv, w0=r[conv]['w0'], wa=r[conv]['wa'], dchi2_vs_bestfit=c2, n_sigma_2dof=nsig(c2),
                                         dchi2_minus_LCDM=c2 - d['dchi2']))
            # quoted segment ends
            for nm, (a_, b_) in (('quoted end c_de=0.5', (-0.9904, -0.0127)), ('quoted end c_de=1.4', (-0.9330, -0.0930))):
                c2 = chi2pt(d, rho, a_, b_)
                rows.append(dict(rho=rho, point=nm, w0=a_, wa=b_, dchi2_vs_bestfit=c2, n_sigma_2dof=nsig(c2), dchi2_minus_LCDM=c2 - d['dchi2']))
        e['model_points'] = rows
        e['n_sigma_LCDM_from_quoted_dchi2_2dof'] = nsig(d['dchi2'])
        res[name] = e
        print(name, 'rho roots', roots, 'pivot rho', e.get('rho_from_pivot_width'), e.get('rho_from_pivot_redshift'), 'LCDM nsig', e['n_sigma_LCDM_from_quoted_dchi2_2dof'])
        for row in rows:
            print('   ', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    out['desi_gaussian_approx'] = res

    # Q6: future evolution on the pure exponential
    fut = {}
    for lam in (0.25, 0.5, 0.7, 1.0, 1.2, 1.4, 1.6):
        V0 = solve_V0(lam)
        fut[str(lam)] = dict(asymptotic_w=-1 + lam*lam/3, accelerates_forever=bool(lam*lam < 2), future=future(lam, V0, [1.0, 5.0, 10.0, 19.59, 30.0]))
        print('future lam', lam, [(f['N'], round(f['w'], 4), round(f['dphi_from_today'], 3), round(f['t_H0'], 2), '%.2e' % f['V_over_V_today']) for f in fut[str(lam)]['future']])
    out['future_pure_exponential'] = fut
    out['ln(1/a_eq) with a_eq = (Om/(1-Om))^(1/3)'] = -math.log((OM/(1 - OM))**(1/3))
    json.dump(out, open('q5_thawing.json', 'w'), indent=1)
