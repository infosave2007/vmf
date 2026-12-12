#!/usr/bin/env python3
"""D7: the repo's own cuscuton function (limiting curvature, H^2 = rho (1 - rho/rho_c)/3) with a flat ekpyrotic-well scalar.

Units: M_Pl = 1, c = 1, l = 1. H_m = 1/(2 l) = 0.5, rho_c = 12 H_m^2 = 3/l^2. mu = 1 (redundant).
Parametrisation (own derivation): rho = rho_c sin^2(theta/2), H = -H_m sin(theta), U = -rho^2/rho_c = -rho_c sin^4(theta/2),
chi = (2 H_m/mu^2)(theta - sin theta), thetadot = (phidot^2 + 2 rho_sigma)/(2 H_m). Bounce at theta = pi.
"""
import json
import numpy as np
import sympy as sp
from scipy import constants as C
from dlib import Cusc, Well, Free, Background
from d5b_modes import analyse

out = {}
# --- symbolic checks ---
th, Hm, mu = sp.symbols('theta H_m mu', positive=True)
rc = 12*Hm**2
rho = rc*sp.sin(th/2)**2
H = -Hm*sp.sin(th)
U = -rc*sp.sin(th/2)**4
chi = (2*Hm/mu**2)*(th - sp.sin(th))
Up = sp.diff(U, th)/sp.diff(chi, th)
Upp = sp.diff(Up, th)/sp.diff(chi, th)
out['symbolic'] = {
    'friedmann 3H^2 - rho - U': str(sp.simplify(3*H**2 - rho - U)),
    'target H^2 - rho(1-rho/rho_c)/3': str(sp.simplify(H**2 - rho*(1 - rho/rc)/3)),
    "constraint U'(chi) - 3 mu^2 H": str(sp.simplify(Up - 3*mu**2*H)),
    "U'' ": str(sp.simplify(Upp)),
    "denominator 3mu^4 - 2U'' - 3mu^4/(1-cos theta)": str(sp.simplify(3*mu**4 - 2*Upp - 3*mu**4/(1 - sp.cos(th)))),
    "r = 2U''/(3mu^4) at the bounce theta=pi": str(sp.simplify((2*Upp/(3*mu**4)).subs(th, sp.pi))),
    'U - (-rho^2/rho_c)': str(sp.simplify(U + rho**2/rc)),
    'near theta=0: chi ~ H_m theta^3/(3 mu^2), U ~ -rho_c theta^4/16, so U ~ -|chi|^(4/3)': str(sp.series(chi, th, 0, 5)) + ' ; ' + str(sp.series(U, th, 0, 6))}
# Legendre transform F(K) = mu^2 chi K - U with K = 3H, compared with the repo closed form (LAYERED_TIME_BRIDGE_RU.md item 2)
s = -sp.sin(th)                                   # s = K/K_max on the contracting low-density branch 0 < theta < pi/2
F_mine = mu**2*chi*3*H - U
F_repo = (rc/2)*(1 + s**2/2 - sp.cos(th) - (-th)*s)   # sqrt(1-s^2) = cos(theta), asin(s) = -theta
out['symbolic']['Legendre F(K) minus repo closed form (branch 0<theta<pi/2)'] = str(sp.simplify(sp.expand(sp.expand_trig((F_mine - F_repo).rewrite(sp.cos)).subs(sp.cos(th/2)**2, (1+sp.cos(th))/2))))  + ' ; numeric at theta=0.7,H_m=1.3,mu=0.9: ' + str(float((F_mine - F_repo).subs({th: 0.7, Hm: 1.3, mu: 0.9})))
# --- numbers in SI for the NVG l ---
hbarc = C.hbar*C.c/C.e*1e-6          # MeV m
rho_c_SI = 1.05*859.0**4/4/hbarc**3*1e6*C.e
ell = np.sqrt(3*C.c**4/(8*np.pi*C.G*rho_c_SI))
out['NVG_scale'] = {'rho_c_J_m3': rho_c_SI, 'l_km': ell/1e3, 'time unit l/c (microseconds)': ell/C.c*1e6,
                    'H_max = c/(2l) (1/s)': C.c/(2*ell), 'note': 'l is fixed by rho_c = lambda W0^4/4; no new parameter in the cuscuton function'}
# --- run ---
ks = [1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
cu = Cusc('repo', Hm=0.5, mu=1.0)
th_a = 2*np.arcsin(np.sqrt(0.05))
runs = {}
for name, pot in (('well', Well(0.05, 2.0)), ('free', Free())):
    bg = Background(cu, pot, th_a, T=80.0, bounce_u=np.pi)
    tt = np.linspace(bg.t_min, bg.t_max, 160001)
    d = bg.d(tt)
    r = {'theta_range': [float(d['u'][0]), float(d['u'][-1])], 'bounce_found': bg.t_b is not None,
         'max_friedmann_residual': float(np.max(np.abs(d['residual']))), 'min_den': float(d['den'].min()), 'min_chidot': float(d['chidot'].min()),
         'max|H|': float(np.max(np.abs(d['H']))), 'H_m': 0.5}
    if bg.t_b is not None:
        db = bg.d(np.array([bg.t_b]))
        r['bounce'] = {'t': bg.t_b, 'H': float(db['H'][0]), 'Hdot': float(db['Hdot'][0]), 'phidot^2/2': float(db['K'][0]), 'rho_phi/rho_c': float(db['rho_phi'][0]/3.0),
                       'a': float(db['a'][0]), 'w_phi': float(db['w_phi'][0])}
        t1, t2 = bg.t_of_u(np.pi/2), bg.t_of_u(3*np.pi/2)
        r['NEC_violating_window (rho > rho_c/2)'] = {'t1': t1, 't2': t2, 'duration_in_l/c': t2 - t1, 'duration_microseconds_for_NVG_l': (t2 - t1)*ell/C.c*1e6}
        m = tt < t1
        r['w_phi_max_before_window'] = float(np.nanmax(d['w_phi'][m]))
        r['efolds_contraction in run before bounce'] = float(d['N'][0] - db['N'][0])
        r['late: 3H^2/rho_phi at end'] = float(3*d['H'][-1]**2/d['rho_phi'][-1])
        r['H_stays_positive_after_bounce'] = bool((d['H'][tt > bg.t_b + 1e-6] > 0).all())
        r['perturbations'] = analyse(bg, np.pi/2, 3*np.pi/2, ks, [0.3, 0.9, np.pi/2, 2.4, np.pi, 3.9, 3*np.pi/2, 2*np.pi - 0.9, 2*np.pi - 0.3], 'repo cuscuton + ' + name)
        # restricted statistics after the turnaround region (theta > 0.3), where the variable zeta is regular
        from d5b_modes import AB
        from scipy.interpolate import CubicSpline
        t_lo = bg.t_of_u(0.3)
        tg = np.linspace(t_lo, bg.t_max, 120001)
        rr = []
        for k in ks:
            Ag, Bg, dg = AB(bg, tg, k)
            cs2 = Bg*dg['a']**2/(Ag*k*k)
            sp_ = CubicSpline(tg, np.log(Ag)); l1, l2 = sp_(tg, 1), sp_(tg, 2)
            om2 = Bg/Ag - (0.5*l2 + 0.25*l1*l1)
            rr.append({'k': k, 'A_min': float(Ag.min()), 'A_max': float(Ag.max()), 'cs2_min': float(cs2.min()), 'cs2_max': float(cs2.max()),
                       'N_tach(theta>0.3)': float(np.trapezoid(np.sqrt(np.clip(-om2, 0, None))[20:-20], tg[20:-20]))})
        r['perturbations_restricted_theta>0.3'] = rr
        r['history_note'] = ('backward from the anchor the well run passes theta = 0 (rho_phi = 0, H = 0, chidot = 0: GR-type turnaround caused by V < 0; '
                             'the cuscuton term is at its non-analytic point X = 0 there and A diverges) and an earlier bounce at theta = -pi') if d['u'][0] < 0 else 'single bounce in the run'
    runs[name] = r
out['runs'] = runs
# shear in the repo model
sh = []
for f in (1e-8, 1e-2, 0.5, 0.99):
    bg = Background(cu, Well(0.05, 2.0), th_a, T=40.0, f_shear=f, bounce_u=np.pi)
    d = bg.d(np.linspace(bg.t_min, bg.t_max, 40001))
    db = bg.d(np.array([bg.t_b])) if bg.t_b is not None else None
    sh.append({'f_anchor': f, 'bounce': bg.t_b is not None, 'max_residual': float(np.max(np.abs(d['residual']))),
               'rho_sigma/rho_c at bounce': None if db is None else float(db['rho_sigma'][0]/3.0)})
out['shear_repo_model'] = sh
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out['symbolic'], indent=1)); print(json.dumps(out['NVG_scale'], indent=1)); print(json.dumps(sh))
for name in runs:
    r = runs[name]
    print(name, {k_: v for k_, v in r.items() if k_ != 'perturbations'})
    print('  restricted', [(q['k'], round(q['cs2_min'],3), round(q['cs2_max'],3), round(q['N_tach(theta>0.3)'],3), '%.2e'%q['A_max']) for q in r['perturbations_restricted_theta>0.3']])
    pr = r['perturbations']
    print('  at bounce', pr['at_bounce'], 'IR kernel', pr['IR_kernel A(t1) int dt/A over window / duration'])
    for row in pr['per_k']:
        print('  k=%-6g Amin=%.3e cs2[min,max]=[%.3f,%.3f] t(cs2<0)=%.3f gradexp=%.3f Ntach_w=%.4f exp=%.3f Ntach_all=%.3f T11=%.4f T12=%.4f' % (
            row['k'], row['A_min_over_run'], row['cs2_min_over_run'], row['cs2_max_over_run'], row['time_with_cs2<0_in_run'],
            row['gradient_growth_exponent int sqrt(-cs2) k/a dt over run'], row['N_tach_window'], row['exp(N_tach_window)'], row['N_tach_whole_run'],
            row['T11: zeta(t2) for zeta=1,zetadot=0'], row['T12: zeta(t2)/(zetadot(t1)*dt)']))
    print('  cs2 table u=', pr['cs2_table']['u_values']); print('  ', {k_: [round(v, 3) for v in vv] for k_, vv in pr['cs2_table']['cs2[k][u]'].items()})
