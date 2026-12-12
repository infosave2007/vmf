#!/usr/bin/env python3
"""P2: (a) three knobs fitted to the three quoted era lengths (declared as a FIT, with window widths);
(b) knobs fitted to 'real' inputs (T_reh = 1.01e12 GeV, z_eq = 3400, real critical density) to see what S_Hubble is then;
(c) timing of radiation production and maximal temperature for the phidot^4 law, for n = 6, and for a genuinely delayed law."""
import json, math, warnings
import numpy as np
warnings.filterwarnings('ignore')
from vhot import Pot, Hot, T_of_rho, brief
from v2c_knobs import limit_cycle, BASE

MPL = 2.435e18; EB = 3.2e16; MSTAR = 7.70e14
out = {}

def newton(fun, x0, target, steps=4, h=1e-3):
    x = np.array(x0, float); hist = []
    for it in range(steps):
        f0 = np.array(fun(x)); hist.append(dict(x=x.tolist(), f=f0.tolist()))
        if np.max(np.abs(f0 - target)) < 5e-7: break
        J = np.zeros((len(f0), len(x)))
        for j in range(len(x)):
            xp = x.copy(); xp[j] += h
            J[:, j] = (np.array(fun(xp)) - f0)/h
        x = x + np.linalg.solve(J, target - f0)
    f0 = np.array(fun(x)); hist.append(dict(x=x.tolist(), f=f0.tolist()))
    return x, f0, J, hist

# ---- (a) fit (log10 c_r, log10 c_m, P) to (N_kin, N_mat, N_DE) = (6.43, 8.00, 19.85); lam = 1 kept
def fa(x):
    d = limit_cycle(c_r=10**x[0], c_m=10**x[1], P=x[2], nb=3, rtol=1e-11)
    return [d['N_kin'], d['N_mat'], d['N_DE']]
x, f, J, hist = newton(fa, [-5.0, -29.0, 75.0], np.array([6.43, 8.00, 19.85]))
d = limit_cycle(c_r=10**x[0], c_m=10**x[1], P=x[2], nb=4, rtol=1e-11)
Jinv = np.linalg.inv(J)
out['fit_to_quoted_eras'] = dict(c_r=10**x[0], c_m=10**x[1], c_m_over_c_r=10**(x[1] - x[0]), P=x[2], newton_history=hist, result=d,
    windows_for_last_quoted_digit=dict(c_r_relative_width=abs(1/J[0, 0])*0.01*math.log(10), c_m_relative_width=abs(1/J[1, 1])*0.01*math.log(10), P_relative_width=abs(1/J[2, 2])*0.01/x[2]),
    quoted=dict(N_rad=48.82, Delta_N=82.5921, z_eq=5729, T_reh=1.01e12, Om_m_max=0.9953))
print('FIT A', 10**x[0], 10**x[1], x[2], {k: d[k] for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'z_eq', 'T_reh_GeV', 'Om_m_max', 'w_today')}, out['fit_to_quoted_eras']['windows_for_last_quoted_digit'], len(hist), flush=True)

# ---- (b) fit (log10 c_r, log10 c_m, log10 V_DE) to (T_reh = 1.01e12, z_eq = 3400, E_today = real critical density / rho_c)
h = 0.674; H0 = h*2.1332e-42; rho_crit = 3*H0**2*MPL**2/EB**4
def fb(x):
    d = limit_cycle(c_r=10**x[0], c_m=10**x[1], V_DE=10**x[2], nb=3, rtol=1e-11)
    return [math.log10(d['T_reh_GeV']), math.log10(d['z_eq']), math.log10(d['E_today'])]
xb, f, J, hist = newton(fb, [-6.2, -30.0, -114.3], np.array([math.log10(1.01e12), math.log10(3400.0), math.log10(rho_crit)]), h=1e-3)
m = Hot(Pot(**dict(BASE, V_DE=10**xb[2])), c_r=10**xb[0], c_m=10**xb[1], rtol=1e-11)
res = m.run(u_b=1.65, n_bounces=4); c = res['cycles'][-1]
Tg = T_of_rho(c['rr_today'], g=3.363); Hh = math.sqrt(c['E_today']/3.0)*EB**2/MPL
S_H = (2*math.pi**2/45)*3.909*Tg**3*(4*math.pi/3)/Hh**3
out['fit_to_real_inputs'] = dict(c_r=10**xb[0], c_m=10**xb[1], c_m_over_c_r=10**(xb[1] - xb[0]), V_DE=10**xb[2], newton_history=hist, cycle=brief(c), T_today_K=Tg/8.617e-14, H_today_GeV=Hh,
                                 S_Hubble_today=S_H, w_today=c['w_today'], Om_m_max=res['peak']['Om_m'], N_today_to_turn=c['N_today_to_turn'],
                                 real_universe_S_Hubble_from_memory='about 3e88 (2891 photons-plus-neutrino entropy per cm^3 times the Hubble volume)')
print('FIT B', out['fit_to_real_inputs']['c_r'], out['fit_to_real_inputs']['c_m_over_c_r'], 10**xb[2], brief(c), 'T0[K]', Tg/8.617e-14, 'S_H', S_H, flush=True)

# ---- (c) timing of production
def timing(label, **kw):
    p = dict(BASE); 
    for k in list(kw):
        if k in p: p[k] = kw.pop(k)
    m = Hot(Pot(**p), rtol=1e-11, **kw)
    res = m.run(u_b=1.65, n_bounces=3, traj=True)
    c = res['cycles'][-1]; tr = res['traj']; N = np.array([s[0] for s in tr])
    mins = [0] + [j for j in range(1, len(N) - 1) if N[j] < N[j - 1] and N[j] <= N[j + 1]]
    j0 = mins[-2]; Nb = N[j0]
    if 'N_kin' not in c:
        r = dict(label=label, status='no kination-to-radiation transition', cycle=brief(c)); print(r); return r
    Rfin = c['rho_r_reh']*math.exp(4*c['N_kin'])
    xs = [0.0]; Rs = [c['rr_b']]; rmax = c['rr_b']; xmax = 0.0
    for j in range(j0 + 1, len(tr)):
        x = tr[j][0] - Nb
        if x > c['N_kin'] + 0.5: break
        if x >= 0:
            xs.append(x); Rs.append(tr[j][3]*math.exp(4*x))
            if tr[j][3] > rmax: rmax, xmax = tr[j][3], x
    xs = np.array(xs); Rs = np.array(Rs); o = np.argsort(xs); xs, Rs = xs[o], Rs[o]
    r = dict(label=label, c_r=m.c_r, n=m.n, K_d=m.K_d, N_kin=c['N_kin'], T_reh_GeV=c['T_reh_GeV'], fraction_at_bounce=c['rr_b']/Rfin,
             fraction_at={('%.2f' % dn): float(np.interp(dn, xs, Rs)/Rfin) for dn in (0.25, 0.5, 1.0, 2.0, 3.0, 4.0)},
             efolds_after_bounce_when_half_exists=float(np.interp(0.5*Rfin, Rs, xs)) if Rs[0] < 0.5*Rfin else 0.0,
             T_max_GeV=T_of_rho(rmax), efolds_after_bounce_of_T_max=xmax, T_max_over_Mstar=T_of_rho(rmax)/MSTAR, T_max_over_T_reh=T_of_rho(rmax)/c['T_reh_GeV'],
             T_max_predicted_cube_root_Treh_Tc2=(c['T_reh_GeV']*T_of_rho(1.0)**2)**(1/3.0), Delta_N=c['Delta_N'], N_mat=c.get('N_mat'), N_DE=c.get('N_DE'))
    print({k: (('%.4g' % v) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return r
T = []
T.append(timing('phidot^4, c_r = 1e-5 (declared)', c_r=1e-5, c_m=1e-29))
T.append(timing('phidot^4, c_r fitted to T_reh = 1.01e12', c_r=10**xb[0], c_m=10**xb[1], V_DE=10**xb[2]))
T.append(timing('phidot^4, c_r = 1e-3 (near the upper threshold)', c_r=1e-3, c_m=1e-27))
T.append(timing('phidot^6, c_r = 1e-5', c_r=1e-5, c_m=1e-29, n=6))
for Kd, cr in ((1e-4, 1e-2), (1e-8, 2.0), (1e-12, 2e2)):
    T.append(timing('delayed law w = 1/(1 + (K/K_d)^2), K_d = %g, c_r = %g' % (Kd, cr), c_r=cr, c_m=cr*1e-24, K_d=Kd))
out['timing'] = T
json.dump(out, open('v2e_fits_delay.json', 'w'), indent=1, default=float)
