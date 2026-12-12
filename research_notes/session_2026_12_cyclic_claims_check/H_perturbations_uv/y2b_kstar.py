#!/usr/bin/env python3
"""Y2b: where do the Horava-Lifshitz terms matter? omega^2 = c_s^2(kappa) kappa^2 + 16 (a^3/A) (c4 kappa^4/M^2 + c6 kappa^6/M^4).
At H = 0: a^3/A = delta/(kappa^2 + 3P), delta = (1 + r) P, r = Hdot/P.
Physical numbers (from memory, standard): H0 = 1.44e-33 eV; M_Pl(reduced) = 2.435e27 eV. sqrt(P_T) is taken = H0 (dark-energy turnaround).
M* values are from memory (see declared.json).
"""
import json
import pickle
import numpy as np
import sympy as sp

d = pickle.load(open('y2_coeffs.pkl', 'rb'))
a, k = sp.symbols('a k', positive=True)
H, H1, H2, p, p1 = sp.symbols('H H1 H2 p p1', real=True)
kap, P, r = sp.symbols('kappa P r', real=True)
cs2_H0 = sp.simplify(d['cs2'].subs(H, 0).subs({k: kap*a}).subs({H1: r*P}).subs(p, sp.sqrt(2*P)))
cs2_H0 = sp.factor(sp.simplify(cs2_H0))
out = {'cs2_at_H0(kappa, P, r=Hdot/P)': str(cs2_H0)}
# band edge without HL terms
edge = sp.solve(sp.numer(sp.together(cs2_H0)), kap**2)
out['band_edge_kappa^2_at_H0'] = [str(sp.simplify(e)) for e in edge]
rv = -sp.Rational(1, 3)
edge_v = [sp.simplify(e.subs(r, rv)/P) for e in edge]
out['band_edge_kappa^2/P_at_r=-1/3'] = [str(e) for e in edge_v]
out['band_edge_kappa/sqrtP_at_r=-1/3'] = [float(sp.sqrt(e)) for e in edge_v if e.is_real and e > 0]
out['cs2_IR_H0_r=-1/3'] = float(cs2_H0.subs({kap: 0, r: rv, P: 1}))
out['cs2_UV_H0_r=-1/3'] = float(sp.limit(cs2_H0.subs({r: rv, P: 1}), kap, sp.oo))

H0 = 1.44e-33          # eV, from memory
MPL = 2.435e27         # eV, reduced Planck mass, from memory
sqrtP = H0
rows = []
for name, M in (('M_Pl (2.4e18 GeV)', MPL), ('1e15 GeV (upper bound for healthy extension, from memory)', 1e24), ('1e10 GeV (matter Lorentz-violation lower bound, from memory)', 1e19),
                ('1e-2 eV (gravity-only lower bound, from memory)', 1e-2)):
    rr = -1/3
    cIR = -1/3 + 2*rr/3
    # naive k_* from the IR formula: (16/3)(1+r) c4 kappa^2/M^2 = |cIR|
    kstar = M*np.sqrt(3*abs(cIR)/(16*(1 + rr)))
    kedge = out['band_edge_kappa/sqrtP_at_r=-1/3'][0]*sqrtP
    # relative size of the HL terms at the band edge (c4 = c6 = 1)
    rel4 = 16*(1 + rr)*sqrtP**2/(kedge**2 + 3*sqrtP**2)*kedge**2/M**2/abs(cIR)
    rel6 = rel4*kedge**2/M**2
    # for s > 1/2 (UV cs2 < 0 at the instant H = 0): kappa above which the c6 term wins: (1+2r) + 16 (1+r) P c6 kappa^2/M^4 = 0
    r2 = -0.9
    k_uv = M**2/sqrtP*np.sqrt(abs(1 + 2*r2)/(16*(1 + r2)))
    rows.append({'M_star': name, 'M_star_eV': M, 'k_star_naive_eV (HL term = |cs2_IR|)': kstar, 'band_edge_eV (cuscuton alone)': kedge,
                 'log10(k_star/band_edge)': float(np.log10(kstar/kedge)), 'relative_HL_c4_term_at_band_edge': rel4, 'relative_HL_c6_term_at_band_edge': rel6,
                 'for_r=-0.9: kappa above which c6 term makes omega^2(H=0) positive, eV': k_uv, 'that kappa over M_star': k_uv/M})
out['rows'] = rows
out['growth_if_window_lasted_longer'] = {'formula': 'E = sqrt(|cs2_IR|) kappa Dt = 0.745 kappa Dt for r = -1/3; only for kappa < 2.15 sqrt(P_T)',
                                          'examples': [{'kappa*Dt': x, 'exp(E)': float(np.exp(np.sqrt(5/9)*x))} for x in (0.1, 1, 3, 10, 30)]}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
