# Verifier, Q4. Routes different from the checker (who checked the metric variation numerically at random points and
# evaluated Psi(t) on one metric ansatz):
#  (A) 3+1 route: the action in the gauge Psi = Psi(t) and its N, h_ij, Psi variations (exact sympy on a spatially general diagonal metric);
#  (B) covariant consistency: for a general spherically symmetric time-dependent metric and a general Psi(t, r),
#      the tensor T_mn = -U g_mn - mu^2 sqrt(2X) (g_mn + u_m u_n) obeys  nabla^m T_mn = +E * d_n Psi,
#      E = mu^2 * nabla_m n^m - U'(Psi)  (n future normal), checked at random numerical points with exact symbolic derivatives;
#  (C) what the constraint does on a static background: K = const slices, static limit, limiting slice (Schwarzschild, Hayward);
#  (D) size of the residual from scratch.
import json, math, random
import sympy as sp
out = {}
# ---------------- (A) 3+1 ----------------
t, x, y, z = sp.symbols('t x y z')
N = sp.Function('N')(t, x, y, z)
h1, h2, h3 = [sp.Function(n)(t, x, y, z) for n in ('h1', 'h2', 'h3')]
Psi = sp.Function('Psi')(t); U = sp.Function('U'); mu = sp.Symbol('mu', positive=True)
g = sp.diag(-N**2, h1, h2, h3); gi = g.inv()
X = -sp.Rational(1, 2) * gi[0, 0] * sp.diff(Psi, t)**2
sqrt2X = sp.diff(Psi, t) / N                    # Psi_dot > 0, N > 0
assert sp.simplify(2 * X - sqrt2X**2) == 0
sqrth = sp.sqrt(h1 * h2 * h3)
Ldens = N * sqrth * (-mu**2 * sqrt2X - U(Psi))  # sqrt(-g) L
Ldens = sp.expand(Ldens)
# the kinetic part does not contain N:
out['A_kinetic_part_independent_of_N'] = str(sp.simplify(sp.diff(-N * sqrth * mu**2 * sqrt2X, N)))
# energy density seen by the normal observers: rho = -(1/sqrt h) d(sqrt(-g)L)/dN
rho = sp.simplify(-sp.diff(Ldens, N) / sqrth)
out['A_energy_density'] = str(rho)
# spatial stress: T^{ii} = (2/(N sqrt h)) d(sqrt(-g)L)/d h_ii ; pressure p = h_ii T^{ii}
pr = [sp.simplify(2 / (N * sqrth) * sp.diff(Ldens, hh) * hh) for hh in (h1, h2, h3)]
out['A_pressure_three_axes'] = [str(p_) for p_ in pr]
# Psi equation: d/dt (dL/dPsi_dot) - dL/dPsi = 0  ->  -mu^2 d_t sqrt(h) + N sqrt(h) U' = 0
Pd = sp.diff(Psi, t)
eom = sp.diff(sp.diff(Ldens, Pd), t) - sp.diff(Ldens, Psi)
Kslice = sp.diff(sqrth, t) / (N * sqrth)        # mean curvature of t = const for zero shift: K = d_t ln sqrt(h) / N
out['A_field_equation_over_N_sqrt_h_plus_(mu^2 K - U\')'] = str(sp.simplify(eom / (N * sqrth) + (mu**2 * Kslice - sp.diff(U(Psi), Psi))))
out['A_reading'] = 'rho = U(Psi); p = -U - mu^2 Psi_dot/N; constraint mu^2 K = U\'(Psi), K = d_t ln sqrt(h)/N. Agrees with the checker\'s covariant formula.'
# ---------------- (B) covariant identity ----------------
r, th = sp.symbols('r theta', positive=True)
A = sp.Function('A')(t, r); B = sp.Function('B')(t, r); R = sp.Function('R')(t, r); P = sp.Function('P')(t, r)
coords = [t, r, th, sp.Symbol('phi')]
gd = sp.diag(-A, B, R**2, R**2 * sp.sin(th)**2); gu = gd.inv()
def christoffel(gd, gu, c):
    G = [[[0] * 4 for _ in range(4)] for _ in range(4)]
    for a in range(4):
        for b in range(4):
            for cc in range(4):
                G[a][b][cc] = sum(gu[a, d] * (sp.diff(gd[d, b], c[cc]) + sp.diff(gd[d, cc], c[b]) - sp.diff(gd[b, cc], c[d])) for d in range(4)) / 2
    return G
Gam = christoffel(gd, gu, coords)
dP = sp.Matrix([sp.diff(P, c) for c in coords])
X2 = -(dP.T * gu * dP)[0]                       # 2X
s2X = sp.sqrt(X2)
Uf = sp.Function('U')
ud = dP / s2X                                   # u_m, u.u = -1
uu_ = gu * ud                                   # u^m (past directed if P grows to the future)
Tdd = -Uf(P) * gd - mu**2 * s2X * (gd + ud * ud.T)
Tud = gu * Tdd                                  # T^m_n
sg = sp.sqrt(A * B) * R**2 * sp.sin(th)
def div_T(n):
    # nabla_m T^m_n = (1/sg) d_m (sg T^m_n) - Gamma^l_{m n} T^m_l
    return sum(sp.diff(sg * Tud[m, n], coords[m]) for m in range(4)) / sg - sum(Gam[l][m][n] * Tud[m, l] for l in range(4) for m in range(4))
divu = sum(sp.diff(sg * uu_[m], coords[m]) for m in range(4)) / sg       # nabla_m u^m = -K (n = -u future directed)
E = -mu**2 * divu - sp.diff(Uf(P), P)                                     # mu^2 K - U'
random.seed(3)
worst = 0.0
# concrete smooth test functions (arbitrary, not solutions of anything)
subsF = {A: (1 + sp.Rational(1, 5) * sp.sin(t) * sp.exp(-r)) * (1 + r**2 / 7), B: 1 + sp.Rational(1, 3) * sp.cos(t + r) ** 2 + r / 5,
         R: r * (1 + t**2 / 9 + sp.Rational(1, 10) * sp.sin(r)), P: t + sp.Rational(1, 10) * sp.sin(r) * sp.cos(t) + t**3 / 30}
Ufun = lambda q: sp.Rational(1, 2) * q**2 + sp.Rational(1, 3) * q**3
exprs = []
for n in (0, 1):
    e = (div_T(n) - E * dP[n])   # first run had '+' here (my sign slip): residual was exactly 2.0, i.e. div T = +E dPsi
    e = e.subs(Uf(P), Ufun(P)).subs(sp.Derivative(Uf(P), P), sp.diff(Ufun(P), P))
    e = e.subs(subsF).doit()
    exprs.append(e)
scale = (sp.Abs(E * dP[0])).subs(Uf(P), Ufun(P)).subs(sp.Derivative(Uf(P), P), sp.diff(Ufun(P), P)).subs(subsF).doit()
for _ in range(6):
    pt = {t: random.uniform(0.2, 1.0), r: random.uniform(0.5, 2.0), th: random.uniform(0.3, 1.2), mu: 0.7}
    x2 = float(X2.subs(subsF).doit().subs(pt))
    assert x2 > 0
    for e in exprs:
        worst = max(worst, abs(float(e.subs(pt).evalf(30))) / (1e-30 + abs(float(scale.subs(pt).evalf(30)))))
out['B_identity_div_T_minus_E_dPsi_worst_relative_residual'] = worst
out['B_reading'] = 'nabla^m T_mn = (mu^2 K - U\') d_n Psi for arbitrary metric functions and arbitrary Psi(t,r): the tensor is conserved exactly when the constraint holds. This fixes the tensor up to identically conserved terms.'
# ---------------- (C) static backgrounds ----------------
# C1. on-shell form: Psi = (U')^{-1}(mu^2 K), sqrt(2X) = n.dPsi = mu^2 n.dK / U''. For U = m^2 Psi^2/2:
K_, dK, m_ = sp.symbols('K dK m')
Psi_K = mu**2 * K_ / m_**2
rho_on = m_**2 * Psi_K**2 / 2
p_on = -rho_on - mu**2 * (mu**2 * dK / m_**2)
out['C1_quadratic_potential_on_shell'] = {'rho': str(sp.simplify(rho_on)), 'p': str(sp.simplify(p_on)),
    'reading': 'T is built from K^2 and n.dK only (the lambda-term of the khronon, cf. 1612.01824 eq. 43). It vanishes if and only if K = 0 and n.dK = 0. '
               'Then Psi = const and X = 0: the field is switched off and the vector u = dPsi/sqrt(2X) is not defined (0/0).'}
# Friedmann with the quadratic potential: 3 M^2 H^2 = rho_m + (9 mu^4/(2 m^2)) H^2  ->  G_cosmo/G_N = 1/(1 - 3 mu^4/(2 m^2 M^2))
H, Mp, rm = sp.symbols('H M_p rho_m', positive=True)
solH = sp.solve(sp.Eq(3 * Mp**2 * H**2, rm + rho_on.subs(K_, 3 * H)), H**2)[0]
out['C1_G_cosmo_over_G_N'] = str(sp.simplify(solH / (rm / (3 * Mp**2))))
# C2. limiting maximal slice in Schwarzschild and Hayward: slices with K = 0 have lapse^2 = f(r) + C^2/r^4;
#     the limiting slice is the double root: extremum of r^4 f(r).
rr, M_ = sp.symbols('r M', positive=True)
fS = 1 - 2 * M_ / rr
r_lim = sp.solve(sp.diff(rr**4 * fS, rr), rr)
out['C2_Schwarzschild_limiting_slice_r_over_M'] = [str(v / M_) for v in r_lim]
out['C2_Schwarzschild_C2_over_M4'] = str(sp.simplify((-(rr**4 * fS)).subs(rr, sp.Rational(3, 2) * M_) / M_**4))
from scipy.optimize import brentq
G_, c_, Msun = 6.67430e-11, 2.99792458e8, 1.98847e30
l_ = 2201.673
res = {}
for Msol in (1.95, 3.0, 10.0, 1e6):
    m = G_ * Msol * Msun / c_**2
    f = lambda q: 1 - 2 * m * q**2 / (q**3 + 2 * m * l_**2)
    F = lambda q: q**4 * f(q)
    dF = lambda q: (F(q * 1.000001) - F(q * 0.999999)) / (2e-6 * q)
    # outermost extremum (minimum of r^4 f) inside the outer horizon
    # horizons
    grid = [2 * m * (0.01 + 0.99 * i / 20000) for i in range(20001)]
    vals = [dF(q) for q in grid]
    roots = [brentq(dF, grid[i], grid[i + 1]) for i in range(len(grid) - 1) if vals[i] * vals[i + 1] < 0]
    res[str(Msol)] = {'r_lim/r_s (outermost extremum of r^4 f)': max(roots) / (2 * m) if roots else None}
out['C2_Hayward_l=2.2017km'] = res
out['C2_reading'] = 'own values to compare with the repo (0.67 r_s at 1.95 Msun, 0.75 r_s for large masses) and with r = 1.5 M of 1612.01824'
# ---------------- (D) residuals ----------------
hbar, e = 1.054571817e-34, 1.602176634e-19
GeV = 1e9 * e
H0 = 67.4e3 / 3.0856775814913673e22
rho_crit = 3 * H0**2 / (8 * math.pi * G_)      # kg/m3
def to_kg(rho_GeV4): return rho_GeV4 * GeV**4 / (hbar * c_)**3 / c_**2
tab = {}
for name, rc in (('NVG', to_kg(1.05 * 0.859**4 / 4)), ('GUT', to_kg(3.2e16**4))):
    xx = rho_crit / rc
    # repo law 3H^2 = rho(1 - rho/rho_c): rho_Psi = U = -rho^2/rho_c = -x rho ; rho_Psi + p_Psi = -2 x (rho + p) from separate conservation
    row = {'x = rho_crit/rho_c': xx, '|rho_Psi| = x*rho_crit [kg/m3]': xx * rho_crit}
    for b, rb, phi in (('Sun (mean 1408 kg/m3)', 1408.0, 2.1e-6), ('neutron star (5e17 kg/m3)', 5e17, 0.2)):
        row[b + ': |rho_Psi|/rho_body'] = xx * rho_crit / rb
        row[b + ': lapse correction of the pressure term 1/N - 1 ~ GM/(Rc^2)'] = phi
    tab[name] = row
out['D_residuals'] = tab
# slice mismatch: a static star in an expanding universe, perturbation of K at fixed Newtonian time: dK = -3 H Phi; the cuscuton removes it by a time shift
# xi with (laplacian xi) ~ 3 H Phi, i.e. xi ~ H Phi R^2 / c^2 [s]; relative change of the already negligible T: xi * H
Rsun, PhiS = 6.957e8, 2.1e-6
xi = H0 * PhiS * Rsun**2 / c_**2
out['D_time_shift_of_slices_Sun_seconds'] = xi
out['D_relative_extra_correction_xi*H0'] = xi * H0
json.dump(out, open('v4_cuscuton.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
