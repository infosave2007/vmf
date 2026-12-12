#!/usr/bin/env python3
"""V2b: closed forms for the C variant (HL terms on chi = const slices) from v2_hl.py output, ghost band location, UV scaling,
and k_* numbers (M* values FROM MEMORY)."""
import json, sympy as sp, numpy as np
d = json.load(open('v2_hl.json'))
a, k, Ms = sp.symbols('a k M_s', positive=True)
H, H1, p, c4, c6 = sp.symbols('H H1 p c4 c6', real=True)
loc = {'a': a, 'k': k, 'M_s': Ms, 'H': H, 'H1': H1, 'p': p, 'c4': c4, 'c6': c6}
AC = sp.sympify(d['C_variant_A'], locals=loc)
kap = k/a
c = 16*kap**4*(c4/Ms**2 + c6*kap**2/Ms**4)
d2 = 2*H1 + p**2
closed = a**3*p**2*(d2*(3*p**2 + 2*kap**2) - 4*H**2*c)/(d2*(6*H**2*p**2 + 4*H**2*kap**2 + p**2*d2) - 8*H**4*c)
out = {'A_C_minus_closed_form': str(sp.simplify(AC - closed)),
       'closed_form': 'A_C = a^3 p^2 [d2 (3 p^2 + 2 kappa^2) - 4 H^2 c] / [d2 (6 H^2 p^2 + 4 H^2 kappa^2 + p^2 d2) - 8 H^4 c], d2 = 2 Hdot + p^2 = mu^2 chidot, c = 16 kappa^4 (c4/M^2 + c6 kappa^2/M^4)',
       'ghost_band': 'A_C < 0 for d2 (3 p^2 + 2 kappa^2) < 4 H^2 c < d2 (3 p^2 + 2 kappa^2) + p^2 d2^2/(2 H^2); pole of A_C at the upper edge. Exists for any H != 0, d2 > 0, c6 > 0.'}
# numbers: example with cuscuton active (d2 = p^2, i.e. Hdot = 0) and H^2 = P = p^2/2, c4 = 0, c6 = 1: band edges in kappa/M
ex = []
for (hh, dd) in [(1.0, 1.0), (1.0, 1e-2), (10.0, 1.0), (0.1, 1.0)]:
    # units: p = sqrt(2) (P = 1), H = hh, d2 = dd*p^2 ; M_s = 1e3 (>> background scale)
    pv = np.sqrt(2.0); M = 1e3; d2v = dd*pv**2
    ks = np.geomspace(1e-1, 1e5, 400001)
    cv = 16*ks**6/M**4
    lo = d2v*(3*pv**2 + 2*ks**2); hi = lo + pv**2*d2v**2/(2*hh**2)
    band = ks[(4*hh**2*cv > lo) & (4*hh**2*cv < hi)]
    ex.append({'H/sqrt(P)': hh, 'd2/p^2': dd, 'M*/sqrt(P)': M, 'ghost_band_kappa_over_Mstar': [float(band.min()/M), float(band.max()/M)] if len(band) else None,
               'estimate_kappa_g/M* = (d2/(32 H^2 c6))^(1/4)': float((d2v/(32*hh**2))**0.25)})
out['ghost_band_examples'] = ex
# k_* for the P variant: alpha k^4 = |c_s^2| k^2 with alpha = 16 (1 + r) ... use the builder's own comparison: HL term vs c_s^2 term in B:
# B_HL/B_0 ~ 16 a^3 c4 kappa^4/M^2 over |c_s^2| A kappa^2 with A ~ a^3 (kappa^2 + 3P)/((1 - s) P) at H = 0.
# relative contribution at the band edge kappa^2 = 5 P_T for s = 1/3: ratio = 16 c4 kappa^4/M^2 / (|B0|).  Evaluate at kappa^2 = P_T (inside the band), s = 1/3:
# B0 = cs2 kappa^2 A, cs2(H=0) = ((1 - 2 s) kappa^2 - (1 + 2 s) P)/(kappa^2 + 3 P), A = a^3 (kappa^2 + 3P)/((1 - s) P)
s = 1/3
def ratio(kap2_over_P, P_over_M2, c4=1.0):
    cs2 = ((1 - 2*s)*kap2_over_P - (1 + 2*s))/(kap2_over_P + 3)
    A = (kap2_over_P + 3)/(1 - s)            # in units a^3
    B0 = cs2*kap2_over_P*A                   # in units a^3 P
    Bhl = 16*c4*kap2_over_P**2*P_over_M2     # in units a^3 P
    return Bhl/abs(B0)
eV = 1.0
H0 = 1.44e-33*eV; Mpl = 2.435e27*eV          # FROM MEMORY
Ms_list = {'M_Pl (2.435e18 GeV)': Mpl, '1e15 GeV': 1e24, '1e10 GeV': 1e19, '1e-2 eV': 1e-2}
rows = {}
for name, M in Ms_list.items():
    PT = H0**2                               # assumption: sqrt(P_T) = H0
    r1 = ratio(1.0, PT/M**2)
    # k_* : 16 c4 kappa^4/M^2 = |cs2| A kappa^2 ... solve Bhl = |B0| in the UV-ish form cs2 ~ 1/3 (UV value at H=0 for s=1/3), A ~ kappa^2/((1-s)P):
    # 16 kappa^4/M^2 = (1/3) kappa^4/((1 - s) P)  -> no solution in kappa: both scale as kappa^4 at H = 0!
    rows[name] = {'HL/B0 at kappa^2 = P_T': r1, 'log10': float(np.log10(r1)), 'UV ratio at H=0 (kappa-independent) = 16 (1 - s) P_T c4/(M^2 (1 - 2 s))': 16*(1 - s)*PT/M**2/(1 - 2*s),
                  'log10(0.40 M*/sqrt(5 P_T))': float(np.log10(0.40*M/np.sqrt(5*PT)))}
out['kstar_numbers_M_from_memory'] = rows
out['note_kstar'] = 'At exactly H = 0 the GR+cuscuton part of B also grows as kappa^4 (A ~ kappa^2), so c4 never dominates there; c6 dominates for kappa > M*^2 sqrt((1-2s)/(16 (1-s) P c6)) ... the comparison scale 0.40 M* of the builder refers to H != 0, cs2 = 1: 16 c4 kappa^2/M^2 * (H^2/P) = 1.'
json.dump(out, open('v2b_hl_cvariant.json', 'w'), indent=1)
print(json.dumps(out, indent=1)[:3500])
