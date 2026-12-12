"""M4: add a mass term and a Maxwell term for the vector A to the action and substitute the Hayward solution.
Standalone copy of part (5) of m1b_crosschecks.py (same code), so that it does not wait for the slow parts."""
import json, pickle, sys, time
import sympy as sp
from sympy.calculus.euler import euler_equations
from m_core import Geo

t0 = time.time()
r, mu, ph, tt = sp.symbols('r mu phi t')
ell, kap = sp.symbols('ell kappa', positive=True)
M, qa, qb = sp.symbols('M q_a q_b', real=True)
h, k, p, S, a0, a1, b0, b1 = fields = [sp.Function(n)(r) for n in ['h', 'k', 'p', 'S', 'a0', 'a1', 'b0', 'b1']]
out = {}
E = {}
def substitute(fexpr, a0e, a1e, b0e, b1e, extra=None, eqs=E, hh=None, pp=None, numeric=False):
    sub = {h: fexpr if hh is None else hh, k: sp.Integer(0), p: (1 / fexpr) if pp is None else pp, S: r, a0: a0e, a1: a1e, b0: b0e, b1: b1e}
    o = {}
    for name, e in eqs.items():
        vv = e.subs(sub).doit()
        if extra:
            vv = vv.subs(extra)
        o[name] = vv if numeric else sp.factor(sp.simplify(vv))
    return o


fH = 1 - 2 * M * r**2 / (r**3 + 2 * M * ell**2)
aH = (r - r * fH - M / 2) / (2 * r**2); bH = (r - r * fH + M / 2) / (2 * r**2)
# ---------- (5) M4: mass term and Maxwell term for A ----------
mA, beta, Nn = sp.symbols('m_A beta N_A', positive=True)
sqrtg = sp.sqrt(h * p + k**2) * S**2
W2 = (-p * a0**2 + 2 * k * a0 * a1 + h * a1**2) / (h * p + k**2)
L_mass = -sqrtg * Nn * mA**2 * W2 / 2                           # N_A: unknown normalisation of A relative to a canonical field
L_max = sqrtg * beta * sp.diff(a0, r)**2 / (2 * (h * p + k**2))  # = -(beta/4) sqrt(-g) F_{mu nu} F^{mu nu}
Em = {str(f_.func): (e.lhs - e.rhs) for f_, e in zip(fields, euler_equations(L_mass, fields, r))}
Ex = {str(f_.func): (e.lhs - e.rhs) for f_, e in zip(fields, euler_equations(L_max, fields, r))}
om = substitute(fH, aH, aH / fH, bH, bH / fH, {kap: 1}, eqs=Em)
ox = substitute(fH, aH, aH / fH, bH, bH / fH, {kap: 1}, eqs=Ex)
out['M4_mass_term_residuals_on_Hayward'] = {n: str(vv) for n, vv in om.items()}
out['M4_maxwell_term_residuals_on_Hayward'] = {n: str(vv) for n, vv in ox.items()}
print('mass term residuals:', out['M4_mass_term_residuals_on_Hayward']); print('Maxwell residuals:', out['M4_maxwell_term_residuals_on_Hayward']); sys.stdout.flush()
# size of the mass residual relative to the individual terms of the vector equation that cancel on the solution.
# radial component of own covariant vector equation, term by term, on Hayward in (t,r) chart:
gH = sp.Matrix([[-fH, 0, 0, 0], [0, 1 / fH, 0, 0], [0, 0, r**2 / (1 - mu**2), 0], [0, 0, 0, r**2 * (1 - mu**2)]])
geoH = Geo([tt, r, mu, ph], gH, simp=sp.simplify)
AH = [aH, aH / fH, 0, 0]
Wu = geoH.up(AH); D = geoH.dcov(AH); dv = sp.simplify(geoH.div(AH))
terms = {'3 W^2 W^r': sp.simplify(3 * geoH.sq(AH) * Wu[1]),
         'W_a G^{r a}': sp.simplify(sum(geoH.Gup[1, a_] * AH[a_] for a_ in range(4))),
         '2 W^r div W': sp.simplify(2 * Wu[1] * dv),
         '-2 W_a nabla^r W^a': sp.simplify(-2 * sum(geoH.gi[1, 1] * D[1, a_] * Wu[a_] for a_ in range(4)))}
out['vector_eq_radial_terms_on_Hayward'] = {kk: str(sp.factor(vv)) for kk, vv in terms.items()}
out['vector_eq_radial_sum'] = str(sp.simplify(sum(terms.values())))
out['A_norm_on_Hayward'] = str(sp.simplify(geoH.sq(AH)))
out['A_upper_components_(t,r)'] = [str(sp.simplify(x)) for x in Wu[:2]]
big = sp.simplify(terms['2 W^r div W'])
ratio = sp.simplify((mA**2 * Wu[1] / 8) / big)        # mass residual (N_A = ell^2, i.e. term  -ell^2 m^2 W^2/2 next to ell^2 L[W]) over one term
out['ratio_mass_residual_over_term_(N_A=ell^2)'] = str(sp.factor(ratio))
out['ratio_large_r_limit'] = str(sp.limit(ratio / r**6, r, sp.oo)) + ' * r^6'
print(out['vector_eq_radial_terms_on_Hayward'], out['vector_eq_radial_sum'], out['A_norm_on_Hayward'], out['A_upper_components_(t,r)'])
print('ratio:', out['ratio_mass_residual_over_term_(N_A=ell^2)'], '| large r:', out['ratio_large_r_limit'])
# numbers: m_A = 782.6 MeV -> inverse Compton length, M = 3,10,30 Msun, r = r_plus and r = 10 r_plus
hbarc = 197.3269804  # MeV fm
mu_inv_fm = 782.6 / hbarc
lam_km = (1 / mu_inv_fm) * 1e-18
Msun_km = 1.4766250382504018
rows = []
for m_ in (3, 10, 30):
    Mk = m_ * Msun_km
    for rr in (2 * Mk, 20 * Mk):
        val = float(ratio.subs({M: Mk, ell: 2.2017, r: rr, mA: 1 / lam_km}))
        rows.append({'M_Msun': m_, 'r_km': rr, 'ratio': val})
out['compton_length_fm'] = 1 / mu_inv_fm
out['ratio_numbers'] = rows
print('Compton length fm', 1 / mu_inv_fm, rows)
out['seconds'] = round(time.time() - t0, 1)
json.dump(out, open('m4_mass_maxwell_results.json', 'w'), indent=1, default=str)
