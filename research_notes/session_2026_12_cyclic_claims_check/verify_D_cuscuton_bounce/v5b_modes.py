#!/usr/bin/env python3
"""V5b: c_s^2(k, t), no-ghost coefficient, NEC-window amplification and N_tach on MY background (declared parameters).
Modes are integrated in the Newtonian gauge (v5a), zeta is built afterwards."""
import json
import numpy as np
from vlib import Gauss, TwoExp, FreeV, TwoSided
from vmodes import run_modes, zeta_of, cs2_A, bgq

g = Gauss(0.7, 0.25, 1.0)
out = {'parameters': 'mu=0.7, U0=0.25, chi0=1, r=%.4f; V = -2*0.1/(exp(-3 phi)+exp(4 phi)); a = 1 at the bounce' % g.r}
ks = [1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]
xs = np.array([-2, -1, -0.5, 0, 0.5, 1, 2.0])
for name, pot, phib in (('well', TwoExp(0.1, 3.0, 4.0), 0.5), ('free', FreeV(), 0.5)):
    ts = TwoSided(g, pot, phib, -5.0, 5.0)
    o = {}
    # tables
    tab = {}
    cc = np.linspace(-5, 5, 20001)
    yb = ts.y(cc)
    Amin = {}; csr = {}
    for k in ks:
        cs2, A, c1, q = cs2_A(g, pot, cc, yb, k)
        Amin[str(k)] = float(np.min(A))
        csr[str(k)] = [float(np.min(cs2)), float(np.max(cs2))]
        cs2t, At, _, qt = cs2_A(g, pot, xs*g.chi0, ts.y(xs*g.chi0), k)
        tab[str(k)] = [float(v) for v in cs2t]
    o['cs2 table rows k, columns chi/chi0 = -2,-1,-0.5,0,0.5,1,2'] = tab
    o['min A over chi in [-5,5] per k (no ghost if > 0)'] = Amin
    o['cs2 range over chi in [-5,5] per k'] = csr
    qb = bgq(g, pot, 0.0, ts.y(0.0)[:, 0])
    o['at bounce: 1 + 2Hdot/P (UV), -1/3 + 2Hdot/(3P) (IR)'] = [float(1 + 4*qb['H1']/qb['p']**2), float(-1/3 + 4*qb['H1']/(3*qb['p']**2))]
    o['analytic 1 + 2r/(1-r), -1/3 + 2r/(3(1-r))'] = [1 + 2*g.r/(1 - g.r), -1/3 + 2*g.r/(3*(1 - g.r))]
    o['P = phidot^2/2 at chi/chi0 = -2,-1,0,1,2'] = [float(v**2/2) for v in ts.y(np.array([-2, -1, 0, 1, 2.0]))[1]]
    # NEC window
    y1 = ts.y(-g.chi0)[:, 0]; y2 = ts.y(g.chi0)[:, 0]
    dtw = float(y2[3] - y1[3])
    o['NEC window duration'] = dtw
    win = {}
    for k in ks:
        s = run_modes(g, pot, -g.chi0, y1, g.chi0, k, [(1.0, 0.0), (0.0, 1.0/dtw)])
        ye = s.y[:, -1]
        zA, zdA = zeta_of(g, pot, g.chi0, ye, k, 4)
        zB, zdB = zeta_of(g, pot, g.chi0, ye, k, 6)
        M = np.array([[zA, zB], [zdA*dtw, zdB*dtw]])
        # N_tach with omega2 = -c0 - c1'/2... canonical v = sqrt(A) zeta: omega2 = cs2 k^2/a^2 - (g'' + g'^2), g' = -c1/2
        cw = np.linspace(-g.chi0, g.chi0, 40001)
        yw = ts.y(cw)
        cs2, A, c1, q = cs2_A(g, pot, cw, yw, k)
        tw = q['t']
        gp = -c1/2
        gpp = np.gradient(gp, tw)
        om2 = cs2*k*k/q['a']**2 - (gpp + gp**2)
        nt = float(np.trapezoid(np.sqrt(np.clip(-om2, 0, None)), tw))
        ng = float(np.trapezoid(np.sqrt(np.clip(-cs2, 0, None))*k/q['a'], tw))
        win[str(k)] = {'zeta_end for (zeta,zetadot*dt)=(1,0)': float(zA), 'zeta_end for (0,1)': float(zB),
                       'largest singular value of transfer matrix': float(np.linalg.svd(M, compute_uv=False)[0]),
                       'N_tach (declared definition)': nt, 'exp(N_tach)': float(np.exp(nt)),
                       'gradient-only exponent int sqrt(-cs2) k/a dt': ng, 'min cs2 in window': float(np.min(cs2))}
    o['NEC window per k'] = win
    out[name] = o
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
for name in ('well', 'free'):
    o = out[name]
    print(name, 'bounce UV/IR', o['at bounce: 1 + 2Hdot/P (UV), -1/3 + 2Hdot/(3P) (IR)'], o['analytic 1 + 2r/(1-r), -1/3 + 2r/(3(1-r))'], 'window', o['NEC window duration'])
    print(' P:', o['P = phidot^2/2 at chi/chi0 = -2,-1,0,1,2'])
    for k in ks:
        w = o['NEC window per k'][str(k)]
        print('  k=%-6g Amin=%.3e cs2 range=[%.3f, %.3f] table=%s' % (k, o['min A over chi in [-5,5] per k (no ghost if > 0)'][str(k)], *o['cs2 range over chi in [-5,5] per k'][str(k)],
              ' '.join('%.3f' % v for v in o['cs2 table rows k, columns chi/chi0 = -2,-1,-0.5,0,0.5,1,2'][str(k)])))
        print('      window: zA=%.4f zB=%.4f svd=%.3f Ntach=%.4f exp=%.3f grad-exp=%.4f' % (w['zeta_end for (zeta,zetadot*dt)=(1,0)'], w['zeta_end for (0,1)'], w['largest singular value of transfer matrix'], w['N_tach (declared definition)'], w['exp(N_tach)'], w['gradient-only exponent int sqrt(-cs2) k/a dt']))
