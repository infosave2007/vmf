#!/usr/bin/env python3
"""Y1d / Y4: actual mode transfer (not WKB) through the turnaround, the bounce and one whole cycle.

zeta: d/dt(A zetadot) + B zeta = 0 with A, B from y2_action_hl.py (no HL terms; they are negligible at these k, see y2b).
entropic test field (massless, canonical, minimally coupled): A_s = a^3, B_s = a k^2.
For each k the 2x2 real transfer matrix M of (zeta, Pi = A zetadot) is computed.
Measures:
  frozen: zeta_out/zeta_in for the initial data (1, 0)                       (meaningful for long modes)
  beta2 : |beta|^2 between zeroth-order adiabatic vacua at the two ends       (meaningful where omega^2 > 0 and |omegadot|/omega^2 << 1 at both ends)
  sigma : largest singular value of M in the variables (sqrt(A w) zeta, Pi/sqrt(A w)), = |alpha| + |beta|
Control: s = 0.99 (nearly GR turnaround).
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
from ylib import Law, PeriodicWell, rhs, derived, AB
from y1b_cs2_map import attractor_cycle


def transfer(law, pot, sol, t1, t2, ks, entropic=False, rtol=1e-10):
    n = len(ks)
    kk = np.repeat(np.asarray(ks, float), 2)

    def f(t, Y):
        y = Y[:4]
        out = np.empty_like(Y)
        out[:4] = rhs(t, y, law, pot)
        z, Pi = Y[4:4 + 2*n], Y[4 + 2*n:]
        if entropic:
            a = np.exp(y[3]); A = a**3 + 0*kk; B = a*kk**2
        else:
            A, B, _ = AB(law, pot, y, kk)
        out[4:4 + 2*n] = Pi/A
        out[4 + 2*n:] = -B*z
        return out
    y1 = sol.sol(t1)
    if entropic:
        a = np.exp(y1[3]); A1 = a**3 + 0*kk; B1 = a*kk**2
    else:
        A1, B1, _ = AB(law, pot, y1, kk)
    # scaled unit for Pi so both columns are O(1): Pi0 = A1*sqrt(|B1/A1|)
    sc = A1*np.sqrt(np.abs(B1/A1))
    z0 = np.tile([1.0, 0.0], n)
    P0 = np.tile([0.0, 1.0], n)*sc
    Y0 = np.concatenate([y1, z0, P0])
    atol = np.concatenate([[1e-14, 1e-18, 1e-18, 1e-12], 1e-12*np.ones(2*n), 1e-12*sc])
    r = solve_ivp(f, (t1, t2), Y0, method='DOP853', rtol=rtol, atol=atol)
    assert r.success, r.message
    Yf = r.y[:, -1]
    y2 = Yf[:4]
    if entropic:
        a = np.exp(y2[3]); A2 = a**3 + 0*kk; B2 = a*kk**2
    else:
        A2, B2, _ = AB(law, pot, y2, kk)
    res = []
    for i in range(n):
        M = np.array([[Yf[4 + 2*i], Yf[4 + 2*i + 1]/sc[2*i]], [Yf[4 + 2*n + 2*i], Yf[4 + 2*n + 2*i + 1]/sc[2*i]]])   # maps (zeta, Pi) -> (zeta, Pi)
        a1, b1, a2, b2 = A1[2*i], B1[2*i], A2[2*i], B2[2*i]
        det = float(np.linalg.det(M))
        row = {'k': float(ks[i]), 'frozen_zeta_out_over_in': float(M[0, 0]), 'det_M': det, 'omega2_in': float(b1/a1), 'omega2_out': float(b2/a2)}
        if b1 > 0 and b2 > 0:
            w1, w2 = np.sqrt(b1/a1), np.sqrt(b2/a2)
            S1 = np.diag([1/np.sqrt(a1*w1), np.sqrt(a1*w1)])      # (q, p) -> (zeta, Pi)
            S2i = np.diag([np.sqrt(a2*w2), 1/np.sqrt(a2*w2)])
            Mn = S2i @ M @ S1
            sv = np.linalg.svd(Mn, compute_uv=False)
            # in-vacuum: q = 1/sqrt2, p = -i/sqrt2 ; out: alpha = (q + i p)/sqrt2 ..., beta = (q - i p)... with (q,p) final
            q = (Mn[0, 0] - 1j*Mn[0, 1])/np.sqrt(2)
            p = (Mn[1, 0] - 1j*Mn[1, 1])/np.sqrt(2)
            al = (q + 1j*p)/np.sqrt(2)
            be = (q - 1j*p)/np.sqrt(2)
            row.update({'sigma_max': float(sv[0]), 'beta2': float(abs(be)**2), 'alpha2_minus_beta2': float(abs(al)**2 - abs(be)**2)})
        res.append(row)
    return res


def main():
    out = {}
    kap_units = [1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    for s in (1/3, 0.9, 0.99):
        law, pot, sol, ev = attractor_cycle(s)
        turns = [e for e in ev if e['kind'] == 'turnaround']
        bounces = [e for e in ev if e['kind'] == 'bounce']
        T = turns[1]
        tT, PT, aT = T['t'], T['P'], np.exp(T['N'])
        tau = 1/np.sqrt(PT)
        tb = min(b['t'] for b in bounces if b['t'] > tT)
        Bn = [b for b in bounces if b['t'] == tb][0]
        T2 = [t for t in turns if t['t'] > tb]
        ks = np.array(kap_units)*np.sqrt(PT)*aT
        r = {'tau': tau, 't_T': tT, 't_bounce_after': tb, 'P_T': PT}
        # (1) turnaround window
        t1, t2 = tT - 3*tau, tT + 0.2*tau
        d1, d2 = derived(law, pot, sol.sol(t1)), derived(law, pot, sol.sol(t2))
        r['turn_window'] = {'t1-tT_in_tau': -3, 't2-tT_in_tau': 0.2, 'H1/sqrtPT': float(d1['H']*tau), 'H2/sqrtPT': float(d2['H']*tau),
                            'a1/aT': float(d1['a']/aT), 'a2/aT': float(d2['a']/aT), 'fprime_1': float(d1['fp']), 'fprime_2': float(d2['fp'])}
        tr = transfer(law, pot, sol, t1, t2, ks)
        for row, ku in zip(tr, kap_units):
            row['kappa_T/sqrt(P_T)'] = ku
        r['turnaround'] = tr
        # (2) bounce window: zeta and entropic, k/a_b in units of sqrt(rho_c)=1
        ab = np.exp(Bn['N'])
        kb_units = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        kb = np.array(kb_units)*ab
        for half in (20.0,):
            t1b, t2b = tb - half, tb + half
            db1, db2 = derived(law, pot, sol.sol(t1b)), derived(law, pot, sol.sol(t2b))
            trb = transfer(law, pot, sol, t1b, t2b, kb)
            trs = transfer(law, pot, sol, t1b, t2b, kb, entropic=True)
            for row, row_s, ku in zip(trb, trs, kb_units):
                row['k/(a_b sqrt(rho_c))'] = ku
                row['entropic_frozen_out_over_in'] = row_s['frozen_zeta_out_over_in']
            r['bounce'] = {'half_window': half, 'rho_1': float(db1['rho']), 'rho_2': float(db2['rho']), 'H1': float(db1['H']), 'H2': float(db2['H']),
                           'fprime_1': float(db1['fp']), 'fprime_2': float(db2['fp']), 'rows': trb}
        # (3) whole cycle for long modes: from 3 tau before turnaround n to 3 tau before turnaround n+1
        if T2:
            t2c = T2[0]['t'] - 3*tau
            kl_units = [1e-4, 1e-3, 1e-2, 1e-1]
            trc = transfer(law, pot, sol, t1, t2c, np.array(kl_units)*np.sqrt(PT)*aT)
            trcs = transfer(law, pot, sol, t1, t2c, np.array(kl_units)*np.sqrt(PT)*aT, entropic=True)
            for row, rs, ku in zip(trc, trcs, kl_units):
                row['kappa_T/sqrt(P_T)'] = ku
                row['entropic_frozen_out_over_in'] = rs['frozen_zeta_out_over_in']
            r['whole_cycle'] = {'duration': t2c - t1, 'net_efolds': float(T2[0]['N'] - T['N']), 'rows': trc}
        out['s=%.4g' % s] = r
        print('s=%.4g' % s, r['turn_window'])
        for row in tr:
            print('  turn kap=%7.3g frozen=%+.5f sigma=%s beta2=%s w2in=%.3g w2out=%.3g det=%.6f' % (row['kappa_T/sqrt(P_T)'], row['frozen_zeta_out_over_in'],
                  '%.4f' % row['sigma_max'] if 'sigma_max' in row else None, '%.3e' % row['beta2'] if 'beta2' in row else None, row['omega2_in'], row['omega2_out'], row['det_M']))
        for row in r['bounce']['rows']:
            print('  bounce k=%7.3g zeta frozen=%+.6f entropic frozen=%+.6f sigma=%s' % (row['k/(a_b sqrt(rho_c))'], row['frozen_zeta_out_over_in'], row['entropic_frozen_out_over_in'], row.get('sigma_max')))
        if 'whole_cycle' in r:
            print('  cycle', r['whole_cycle']['duration'], r['whole_cycle']['net_efolds'])
            for row in r['whole_cycle']['rows']:
                print('  cycle kap=%7.3g zeta frozen=%+.6f entropic frozen=%+.6f' % (row['kappa_T/sqrt(P_T)'], row['frozen_zeta_out_over_in'], row['entropic_frozen_out_over_in']))
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
