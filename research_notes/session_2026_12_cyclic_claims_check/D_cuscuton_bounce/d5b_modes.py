#!/usr/bin/env python3
"""D5b: no-ghost / gradient coefficients and mode evolution on the own Gaussian background (and reusable for the repo model).

Uses the coefficients derived in d5_quadratic_action.py:  L = A zetadot^2 - B zeta^2,  c_s^2 = B a^2/(A k^2).
"""
import json
import pickle
import sys
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from dlib import Cusc, Well, Free, Background

co = pickle.load(open('d5_coeffs.pkl', 'rb'))
sy = {s.name: s for s in co['A'].free_symbols | co['B'].free_symbols}
args = [sy.get(n, sp.Symbol(n)) for n in ('a', 'H', 'H1', 'H2', 'p', 'p1', 'k')]
A_f = sp.lambdify(args, co['A'], 'numpy')
B_f = sp.lambdify(args, co['B'], 'numpy')


def AB(bg, t, k):
    d = bg.d(t)
    A = A_f(d['a'], d['H'], d['Hdot'], d['Hddot'], d['phidot'], d['phiddot'], k)
    B = B_f(d['a'], d['H'], d['Hdot'], d['Hddot'], d['phidot'], d['phiddot'], k)
    return A, B, d


def analyse(bg, u_lo, u_hi, ks, u_table, label, wide=None):
    res = {'label': label}
    t1, t2, tb = bg.t_of_u(u_lo), bg.t_of_u(u_hi), bg.t_b
    res['window'] = {'t1': t1, 't2': t2, 'duration': t2 - t1, 't_bounce': tb}
    tt_all = np.linspace(bg.t_min, bg.t_max, 160001)
    tw = np.linspace(t1, t2, 20001)
    rows = []
    t_tab = [bg.t_of_u(u_) for u_ in u_table]
    cs_table = {}
    for k in ks:
        A, B, d = AB(bg, tt_all, k)
        cs2 = B*d['a']**2/(A*k*k)
        Aw, Bw, dw = AB(bg, tw, k)
        cs2w = Bw*dw['a']**2/(Aw*k*k)
        # canonical frequency omega^2 = B/A - (sqrt A)''/sqrt A, via spline of ln A
        def ntach(tg):
            Ag, Bg, dg = AB(bg, tg, k)
            sp_ = CubicSpline(tg, np.log(Ag))
            l1, l2 = sp_(tg, 1), sp_(tg, 2)
            om2 = Bg/Ag - (0.5*l2 + 0.25*l1*l1)
            g = np.sqrt(np.clip(-om2, 0, None))
            # drop 20 points at each end (spline end effects)
            return float(np.trapezoid(g[20:-20], tg[20:-20])), float(om2[20:-20].min()), float(om2[20:-20].max())
        nt_w, om2min_w, om2max_w = ntach(np.linspace(t1 - 0.02*(t2 - t1), t2 + 0.02*(t2 - t1), 20841))
        nt_all, om2min_all, _ = ntach(tt_all)
        # transfer through the window
        def rhs(t, y):
            A_, B_, _ = AB(bg, t, k)
            return [y[1]/A_[0], -B_[0]*y[0]]
        A1 = AB(bg, t1, k)[0][0]
        dt = t2 - t1
        sols = []
        for y0 in ([1.0, 0.0], [0.0, A1/dt]):          # (zeta=1, zetadot=0) and (zeta=0, zetadot=1/dt)
            s = solve_ivp(rhs, (t1, t2), y0, method='DOP853', rtol=1e-10, atol=1e-13, dense_output=True)
            zs = s.sol(tw)[0]
            sols.append((s.y[0, -1], s.y[1, -1]*dt/A1, float(np.max(np.abs(zs)))))
        T = np.array([[sols[0][0], sols[1][0]], [sols[0][1], sols[1][1]]])   # in variables (zeta, Pi*dt/A(t1))
        sv = np.linalg.svd(T, compute_uv=False)
        A2 = AB(bg, t2, k)[0][0]
        rows.append({'k': k, 'A_min_over_run': float(A.min()), 'A_positive_everywhere': bool((A > 0).all()),
                     'cs2_min_over_run': float(cs2.min()), 't_at_cs2_min': float(tt_all[np.argmin(cs2)]), 'cs2_max_over_run': float(cs2.max()),
                     'cs2_min_in_window': float(cs2w.min()), 'cs2_max_in_window': float(cs2w.max()),
                     'time_with_cs2<0_in_run': float(np.trapezoid((cs2 < 0).astype(float), tt_all)),
                     'gradient_growth_exponent int sqrt(-cs2) k/a dt over run': float(np.trapezoid(np.sqrt(np.clip(-cs2, 0, None))*k/d['a'], tt_all)),
                     'N_tach_window': nt_w, 'exp(N_tach_window)': float(np.exp(nt_w)), 'omega2_min_window': om2min_w,
                     'N_tach_whole_run': nt_all, 'exp(N_tach_whole_run)': float(np.exp(nt_all)),
                     'T11: zeta(t2) for zeta=1,zetadot=0': float(T[0, 0]), 'max|zeta| in window for that solution': sols[0][2],
                     'T12: zeta(t2)/(zetadot(t1)*dt)': float(T[0, 1]), 'max|zeta|/(zetadot1*dt)': sols[1][2],
                     'largest_singular_value': float(sv[0]), 'det_T*A1/A2 (should be 1: Wronskian)': float(np.linalg.det(T)),
                     'A(t1)': float(A1), 'A(t2)': float(A2)})
        At, Bt, dt_ = AB(bg, np.array(t_tab), k)
        cs_table[str(k)] = [float(v) for v in Bt*dt_['a']**2/(At*k*k)]
    res['per_k'] = rows
    res['cs2_table'] = {'u_values': list(u_table), 't': t_tab, 'cs2[k][u]': cs_table}
    # IR kernel of Quintin-Yoshida: Delta zeta = zetadot(t1) * A(t1) * int dt/A   (k -> 0)
    Aw0 = A_f(*(bg.d(tw)[q] for q in ('a', 'H', 'Hdot', 'Hddot', 'phidot', 'phiddot')), 0.0)
    res['IR_kernel A(t1) int dt/A over window / duration'] = float(Aw0[0]*np.trapezoid(1/Aw0, tw)/(t2 - t1))
    db = bg.d(np.array([tb]))
    P = 0.5*db['phidot'][0]**2
    res['at_bounce'] = {'Hdot/P': float(db['Hdot'][0]/P), 'cs2_UV_at_H=0 = 1 + 2 Hdot/P': float(1 + 2*db['Hdot'][0]/P),
                        'cs2_IR_at_H=0 = -1/3 + 2 Hdot/(3P)': float(-1/3 + 2*db['Hdot'][0]/(3*P)),
                        'r_eff = 2U\'\'/(3mu^4)': float(2*db['Upp'][0]/(3*bg.cu.mu**4))}
    return res


if __name__ == '__main__':
    D = json.load(open('declared.json'))['own_parameters']
    ks = D['perturbation_k'] if isinstance(D['perturbation_k'], list) else [1e-3, 1e-2, 0.1, 0.3, 1, 3, 10, 30, 100]
    ks = [1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    cu = Cusc('gauss', mu=D['mu'], chi0=D['chi0'], U0=D['U0'])
    out = {}
    bg = Background(cu, Well(0.5, 2.0), -2.0, T=80.0)
    out['gauss_well'] = analyse(bg, -1.0, 1.0, ks, [-2, -1, -0.5, 0, 0.5, 1, 2], 'Gaussian cuscuton + well')
    bg0 = Background(cu, Free(), -2.0, T=80.0)
    out['gauss_free'] = analyse(bg0, -1.0, 1.0, ks, [-2, -1, -0.5, 0, 0.5, 1, 2], 'Gaussian cuscuton + free scalar (literature case)')
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
    for key in out:
        r = out[key]
        print(key, json.dumps(r['window']), json.dumps(r['at_bounce']), 'IRkernel', r['IR_kernel A(t1) int dt/A over window / duration'])
        for row in r['per_k']:
            print('  k=%-6g Amin=%.3e cs2[min,max]=[%.3f,%.3f] t(cs2<0)=%.3f gradexp=%.3f Ntach_w=%.4f exp=%.3f Ntach_all=%.3f T11=%.4f T12=%.4f sv=%.3f det=%.6f' % (
                row['k'], row['A_min_over_run'], row['cs2_min_over_run'], row['cs2_max_over_run'], row['time_with_cs2<0_in_run'],
                row['gradient_growth_exponent int sqrt(-cs2) k/a dt over run'], row['N_tach_window'], row['exp(N_tach_window)'], row['N_tach_whole_run'],
                row['T11: zeta(t2) for zeta=1,zetadot=0'], row['T12: zeta(t2)/(zetadot(t1)*dt)'], row['largest_singular_value'],
                row['det_T*A1/A2 (should be 1: Wronskian)']*1.0))
        print('  cs2 table', json.dumps(r['cs2_table']['cs2[k][u]']))
