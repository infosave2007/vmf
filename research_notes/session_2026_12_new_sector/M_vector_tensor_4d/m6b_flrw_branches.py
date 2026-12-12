"""M6: dynamics on the FLRW branches found in m6_flrw.py (flat, k = 0, kappa = 1), with a perfect fluid.
Normalisation from the GR limit of the same Euler-Lagrange equations: E_N/(6 a^3) = 8 pi rho/3,  E_a/(6 a^2) = -8 pi p."""
import json
import sympy as sp
H, Hd, a, ell, k, kap = sp.symbols('H Hdot a ell k kappa')
A0, B0, A0d, B0d = sp.symbols('A_0 B_0 A0dot B0dot')
rho, p = sp.symbols('rho p')
res = json.load(open('m6_flrw_results.json'))
loc = {'H': H, 'Hdot': Hd, 'a': a, 'ell': ell, 'k': k, 'kappa': kap, 'A_0': A0, 'B_0': B0, 'A0dot': A0d, 'B0dot': B0d}
EN = sp.sympify(res['E_N_at_N1'], locals=loc); Ea = sp.sympify(res['E_a_at_N1'], locals=loc)
out = {}
branches = {'A=B=0 (GR)': {A0: 0, A0d: 0, B0: 0, B0d: 0}, 'A on, B off': {A0: -H, A0d: -Hd, B0: 0, B0d: 0},
            'A off, B on': {A0: 0, A0d: 0, B0: -H, B0d: -Hd}, 'A on, B on': {A0: -H, A0d: -Hd, B0: -H, B0d: -Hd}}
for name, sub in branches.items():
    fr = sp.factor(sp.simplify((EN / (6 * a**3)).subs(sub).subs({k: 0, kap: 1})))
    ra = sp.simplify((Ea / (6 * a**2)).subs(sub).subs({k: 0, kap: 1}))
    sol = sp.solve(sp.Eq(ra, -8 * sp.pi * p), Hd)
    hd = sp.factor(sp.simplify(sol[0].subs(p, sp.Symbol('p')))) if sol else None
    # use Friedmann to eliminate p-independent part: Hdot in terms of rho + p
    hd2 = sp.factor(sp.simplify(hd.subs(p, sp.Symbol('P') - 3 * fr / (8 * sp.pi)))) if hd is not None else None   # P = rho + p
    out[name] = {'friedmann_lhs (= 8 pi rho/3)': str(fr), 'Hdot': str(hd), 'Hdot_in_terms_of_P=rho+p': str(hd2)}
    print(name, out[name])
# branch 'A on, B off': maximum of H^2 - ell^2 H^4
x = sp.Symbol('x', positive=True)   # x = ell^2 H^2
out['A_on_B_off_bound'] = {'max of ell^2 * 8 pi rho/3 = x - x^2': '1/4 at x = 1/2', 'rho_max': '3/(32 pi G ell^2) = rho_c/4 if 1/ell^2 = 8 pi G rho_c/3',
                           'Hdot at the maximum': 'diverges: denominator (1 - 2 ell^2 H^2) -> 0 while rho + p > 0',
                           'Ricci scalar 6 (Hdot + 2 H^2)': 'unbounded', 'tensor G_T (from m6_flrw)': '1 - 2 ell^2 H^2 -> 0 at the same point'}
# check ell <-> rho_c relation with repo numbers
G = 6.67430e-11; c = 299792458.0; hbarc = 197.3269804e-15  # MeV m
MeV = 1.602176634e-13
rho_c = 1.4292e11 * MeV / hbarc**3 / c**2      # kg/m^3
ell_from_rho = c / (8 * sp.pi * G * rho_c / 3)**0.5
out['ell_from_rho_c_km'] = float(ell_from_rho) / 1000
out['rho_max_A_branch_MeV4'] = 1.4292e11 / 4
print('ell from rho_c [km]:', out['ell_from_rho_c_km'])
out['closed_universe_k>0'] = 'vector equation 24 ell^2 a W0 [ (W0 + H)^2 a^2 + k ] = 0 has only the real root W0 = 0 for k > 0: closed FLRW is exactly GR (no bounce, singular).'
out['bounce_or_limiting_curvature'] = 'none on any branch'
json.dump(out, open('m6b_flrw_branches_results.json', 'w'), indent=1)
