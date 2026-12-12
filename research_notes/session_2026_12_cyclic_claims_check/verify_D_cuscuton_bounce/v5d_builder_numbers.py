#!/usr/bin/env python3
"""V5d: are the builder's parameter-dependent perturbation numbers reproduced by my Newtonian-gauge code?
Builder setup: mu=1, U0=0.6, chi0=1, V=-0.5/cosh(2 phi), anchor chi=-2, phi=0, a=1, t=0; run |t| <= 80."""
import json
import numpy as np
from scipy.optimize import brentq
from vlib import Gauss, run_chi, diag
from vmodes import cs2_A, run_modes, zeta_of, bgq
from v5c_longrun import Cosh

if __name__ == '__main__':
    g = Gauss(1.0, 0.6, 1.0); pot = Cosh(0.5, 2.0)
    E = g.E(-2.0) - pot.V(0.0)
    ya = np.array([0.0, np.sqrt(2*E), 0.0, 0.0])
    bw = run_chi(g, pot, ya, 0.0, -2.0, -6.0); fw = run_chi(g, pot, ya, 0.0, -2.0, 6.0)
    cs = brentq(lambda c: bw.sol(c)[3] + 80, -6, -2); ce = brentq(lambda c: fw.sol(c)[3] - 80, -2, 6)
    cc = np.linspace(cs, ce, 400001)
    Y = np.where(cc[None, :] < -2.0, bw.sol(cc), fw.sol(cc))
    d = diag(g, pot, cc, Y, 0.0)
    out = {'chi range for |t|<=80': [cs, ce], 'builder chi range': [-3.5197665825545994, 3.3510107257599655]}
    i0 = np.argmin(np.abs(cc))
    m = cc < -1.0
    out['own recomputation'] = {'max residual': float(np.max(np.abs(d['res']))), 'min den': float(np.min(d['den'])), 'min chidot': float(np.min(d['chidot'])),
                               'Hdot_b': float(g.Upp(0.0)*np.interp(0.0, cc, Y[1])**2/g.den(0.0)),
                               'NEC window': float(np.interp(1.0, cc, Y[3]) - np.interp(-1.0, cc, Y[3])),
                               'w_phi max': float(np.max(d['w_phi'])), 'w_eff max before window': float(np.nanmax(d['w_eff'][m]))}
    out['builder quoted'] = {'min den': 1.800, 'min chidot': 2.44e-3, 'Hdot_b': 0.4184, 'NEC window': 1.359, 'w_phi max': 21.5, 'w_eff max before window': 36.2,
                             'A min': 1.13, 'cs2 range k=1e-3': [-0.476, 0.141], 'cs2 range k=3': [0.49, 2.04], 'cs2 range k=100': [0.997, 2.33],
                             'N_tach window k<=0.1, k=1, k>=3': [0.768, 0.440, 0.0], 'IR kernel': 1.386}
    # |H| x 15.6
    Hm = abs(g.H(-1.0)); c1 = brentq(lambda c: abs(g.H(c)) - Hm/15.6, -6, -1)
    dN = float(np.interp(c1, cc, Y[2]) - np.interp(-1.0, cc, Y[2]))
    out['own recomputation']['|H| x15.6: e-folds, Omega factor'] = [dN, float(np.exp(6*dN)/15.6**2)]
    out['builder quoted']['|H| x15.6: e-folds, Omega factor'] = [0.142, 0.0096]
    rows = {}
    y1 = np.array([np.interp(-1.0, cc, Y[i]) for i in range(4)]); y1 = fw.sol(-1.0)
    dtw = float(fw.sol(1.0)[3] - fw.sol(-1.0)[3])
    for k in (1e-3, 0.1, 1.0, 3.0, 100.0):
        cs2, A, c1_, q = cs2_A(g, pot, cc, Y, k)
        s = run_modes(g, pot, -1.0, y1, 1.0, k, [(1.0, 0.0), (0.0, 1.0/dtw)])
        zA, _ = zeta_of(g, pot, 1.0, s.y[:, -1], k, 4); zB, _ = zeta_of(g, pot, 1.0, s.y[:, -1], k, 6)
        cw = np.linspace(-1, 1, 40001); Yw = fw.sol(cw)
        cs2w, Aw, c1w, qw = cs2_A(g, pot, cw, Yw, k)
        gp = -c1w/2; gpp = np.gradient(gp, qw['t']); om2 = cs2w*k*k/qw['a']**2 - (gpp + gp**2)
        rows[str(k)] = {'A min': float(np.min(A)), 'cs2 range': [float(np.min(cs2)), float(np.max(cs2))], 'window zeta_end (1,0)': float(zA), 'window zeta_end (0,1) = IR kernel': float(zB),
                        'N_tach window': float(np.trapezoid(np.sqrt(np.clip(-om2, 0, None)), qw['t']))}
        print(k, rows[str(k)])
    out['per k'] = rows
    qb = bgq(g, pot, 0.0, fw.sol(0.0))
    out['bounce UV/IR cs2'] = [float(1 + 4*qb['H1']/qb['p']**2), float(-1/3 + 4*qb['H1']/(3*qb['p']**2))]
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'per k'}, indent=1))
