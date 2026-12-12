#!/usr/bin/env python3
"""V5c: long modes over long times in the Gaussian model, Newtonian gauge (own code).
(i) my declared model; (ii) the builder's parameters (mu=1, U0=0.6, chi0=1, free scalar or V=-0.5/cosh(2 phi), a=1 at chi=-2)
to test whether the builder's quoted growth numbers are reproduced by an independent gauge and integrator.
Initial data as in the builder's definition: solution A (zeta=1, zetadot=0) and B (zeta=0, zetadot=1/T) at t=-T."""
import json, sys
import numpy as np
from vlib import Gauss, TwoExp, FreeV, run_chi, bounce_data
from vmodes import run_modes, zeta_of, cs2_A, bgq


class Cosh:
    def __init__(self, V0, c): self.V0, self.c = V0, c
    def V(self, ph): return -self.V0/np.cosh(self.c*ph)
    def Vp(self, ph): return self.V0*self.c*np.tanh(self.c*ph)/np.cosh(self.c*ph)


def long_case(cu, pot, c_anchor, y_anchor, T, ks, c_far=6.0):
    """y_anchor: background (phi, p, N, t=0) at c_anchor. Returns per-k results over t in [-T_eff, +T_eff] around the bounce time."""
    bw = run_chi(cu, pot, y_anchor, 0.0, c_anchor, -c_far, rtol=1e-12, atol=1e-15)
    fw = run_chi(cu, pot, y_anchor, 0.0, c_anchor, c_far, rtol=1e-12, atol=1e-15)
    from scipy.optimize import brentq
    cs = brentq(lambda c: bw.sol(c)[3] + T, -c_far, c_anchor)
    ce = brentq(lambda c: fw.sol(c)[3] - T, c_anchor, c_far)
    ys = bw.sol(cs)
    res = {'chi_range': [cs, ce], 'a_start': float(np.exp(ys[2])), 'a_end': float(np.exp(fw.sol(ce)[2]))}
    rows = []
    for k in ks:
        s = run_modes(cu, pot, cs, ys, ce, k, [(1.0, 0.0), (0.0, 1.0/T)], rtol=1e-10, atol=1e-14)
        cc = np.linspace(cs, ce, 200001)
        Y = s.sol(cc)
        zA, _ = zeta_of(cu, pot, cc, Y, k, 4)
        zB, _ = zeta_of(cu, pot, cc, Y, k, 6)
        cs2, A, c1, q = cs2_A(cu, pot, cc, Y[:4], k)
        expo = float(np.trapezoid(np.sqrt(np.clip(-cs2, 0, None))*k/q['a'], q['t']))
        PhA = Y[4]; PhB = Y[6]
        rows.append({'k': k, 'WKB exponent int sqrt(-cs2) k/a dt': expo, 'exp': float(np.exp(expo)), 'solver_ok': bool(s.success),
                     'A: max|zeta|': float(np.max(np.abs(zA))), 'A: zeta(T)': float(zA[-1]), 'B: max|zeta|': float(np.max(np.abs(zB))), 'B: zeta(T)': float(zB[-1]),
                     'A: max|Phi|/|Phi(-T)|': float(np.max(np.abs(PhA))/abs(PhA[0])), 'A: |Phi(T)|/|Phi(-T)|': float(abs(PhA[-1])/abs(PhA[0])),
                     'A: max|delta phi|/|delta phi(-T)|': float(np.max(np.abs(Y[5]))/abs(Y[5][0])) if Y[5][0] != 0 else None,
                     'cs2 at -T, +T': [float(cs2[0]), float(cs2[-1])], 'min A': float(np.min(A)),
                     'time with cs2<0': float(np.trapezoid((cs2 < 0).astype(float), q['t']))})
        print('   k=%-6g expo=%.3f A:max=%.3e zT=%.3e B:max=%.3e zT=%.3e  Phi growth=%.3e  cs2 ends=%.3f %.3f' % (
            k, expo, rows[-1]['A: max|zeta|'], rows[-1]['A: zeta(T)'], rows[-1]['B: max|zeta|'], rows[-1]['B: zeta(T)'],
            rows[-1]['A: max|Phi|/|Phi(-T)|'], cs2[0], cs2[-1]), flush=True)
    res['rows'] = rows
    return res

def main():
    out = {}
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    # (i) my model: data at the bounce, a = 1 there, t = 0 there
    g = Gauss(0.7, 0.25, 1.0)
    for name, pot in (('own_well', TwoExp(0.1, 3.0, 4.0)), ('own_free', FreeV())):
        y0, _ = bounce_data(g, pot, 0.5)
        for T in (80.0, 1000.0, 10000.0):
            print(name, T, flush=True)
            out[f'{name}_T{int(T)}'] = long_case(g, pot, 0.0, y0, T, [0.001, 0.01, 0.03, 0.1, 1.0])
            json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
    # (ii) builder parameters: anchor chi = -2, phi = 0, a = 1, t = 0 there (builder convention: t = 0 at the anchor, window [-T, T] about the anchor)
    gb = Gauss(1.0, 0.6, 1.0)
    for name, pot in (('builder_free', FreeV()), ('builder_well', Cosh(0.5, 2.0))):
        E = gb.E(-2.0) - pot.V(0.0)
        ya = np.array([0.0, np.sqrt(2*E), 0.0, 0.0])
        for T, ks in ((80.0, [0.03]), (1000.0, [0.03]), (10000.0, [0.01])):
            print(name, T, flush=True)
            out[f'{name}_T{int(T)}'] = long_case(gb, pot, -2.0, ya, T, ks)
            json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
    out['builder quoted (d5c json)'] = {'free T=1e4 k=0.01': {'A max': 1.826e11, 'exponent': 26.333}, 'free T=1e3 k=0.03': {'A max': 1.528e4, 'exponent': 10.036},
                                        'free T=80 k=0.03': {'A max': 3.346}, 'well T=1e4 k=0.01': {'A max': 7.498e9, 'exponent': 24.157}}
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
