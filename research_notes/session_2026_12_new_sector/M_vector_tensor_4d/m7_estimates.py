"""M7 quick estimates (not part of the verdict)."""
import json
import sympy as sp
r, M, d, v = sp.symbols('r M delta v', positive=True)
g = sp.Rational(32, 27) * M**3
f = 1 - 2 * M * r**2 / (r**3 + g)
rH = sp.Rational(4, 3) * M
out = {'f_at_rH': str(sp.simplify(f.subs(r, rH))), 'fp_at_rH': str(sp.simplify(sp.diff(f, r).subs(r, rH))),
       'fpp_at_rH': str(sp.simplify(sp.diff(f, r, 2).subs(r, rH)))}
fpp = sp.simplify(sp.diff(f, r, 2).subs(r, rH))
# hair fixed, mass M(1+delta): f(rH) = -delta, roots r - rH = +-sqrt(2 delta/f''), kappa = +-sqrt(delta f''/2)
out['kappa_pm_for_small_delta'] = str(sp.simplify(sp.sqrt(d * fpp / 2))) + '  (kappa_plus = +, kappa_minus = -)'
# degenerate horizon: outgoing rays dr/dv = f/2 ~ (f''/4)(r-rH)^2 -> |r - rH| = 4/(f'' v); blueshift ~ 1/f = f'' v^2/8
out['blueshift_1_over_f_along_outgoing_ray'] = str(sp.simplify(fpp * v**2 / 8)) + '  (power law v^2 instead of exp(kappa_minus v))'
out['price_tail'] = 'flux ~ v^-p, p = 12 for l = 2: product ~ v^(2-12) -> 0  [extrapolated: two-flux model of task I not redone for this theory]'
# third root of the cubic at extremality
out['roots_of_cubic_at_extremality'] = str(sp.factor(r**3 - 2 * M * r**2 + g))
# what delta q_a keeps extremality when M -> M + dM : q_a = 16 M^3/(27 ell^2) -> d q_a/q_a = 3 dM/M
out['hair_change_needed_to_stay_extremal'] = 'd q_a / q_a = 3 dM / M'
out['what_the_field_equations_say'] = ('m2_dynamic_hair.py: with ingoing null dust, M(v) follows the flux (Vaidya), while q_a(v), q_b(v) are ARBITRARY functions. '
                                       'The equations neither keep q_a fixed nor make it follow 16 M^3/(27 ell^2). The tuning is not preserved and not destroyed by dynamics: it is undetermined.')
json.dump(out, open('m7_estimates.json', 'w'), indent=1); print(json.dumps(out, indent=1))
