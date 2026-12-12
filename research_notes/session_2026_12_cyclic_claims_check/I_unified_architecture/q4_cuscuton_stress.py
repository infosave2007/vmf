# Q4: stress tensor of the cuscuton L = -mu^2 sqrt(2X) - U(Psi), X = -(1/2) g^{ab} d_a Psi d_b Psi, signature (-,+,+,+).
# Part A: symbolic variation with respect to a general inverse metric: T_mn = -(2/sqrt(-g)) d(sqrt(-g) L)/d g^{mn}.
#         Check T_mn = L g_mn + L_X p_m p_n = -U g_mn - mu^2 sqrt(2X) (g_mn + u_m u_n),  u_m = p_m/sqrt(2X).
# Part B: on a metric -N(t,r)^2 dt^2 + a(t)^2 e^{2 z(r)} (dr^2 + r^2 dOmega^2) with Psi = Psi(t):
#         energy density U(Psi) (uniform on the slice), pressure -U - mu^2 Psidot/N, field equation mu^2 K = -sign * U'.
# Part C: sizes of the residual for the Sun, a neutron star and a black hole, for rho_c at the NVG and at the GUT scale,
#         using the repo law 3H^2 = rho (1 - rho/rho_c): U = -rho^2/rho_c, mu^2 sqrt(2X) = 2 x (rho + p), x = rho/rho_c.
import json, math
import sympy as sp

out = {}
# ---------- Part A ----------
gi = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f'G{min(i,j)}{max(i,j)}'))   # inverse metric g^{ab}, symmetric
p = sp.Matrix([sp.Symbol(f'p{i}') for i in range(4)])                     # d_a Psi
mu, U = sp.symbols('mu U', positive=True)
X = -sp.Rational(1, 2) * (p.T * gi * p)[0, 0]
L = -mu**2 * sp.sqrt(2 * X) - U
sqrtg = 1 / sp.sqrt(-gi.det())            # sqrt(-g) = 1/sqrt(-det g^{ab})
g = gi.inv()
# numeric spot check at random Lorentzian points (exact symbolic simplification of a general 4x4 is slow)
import random
random.seed(7)
worst = 0.0
syms = sorted(gi.free_symbols, key=lambda s: s.name)
for trial in range(5):
    import numpy as np
    A = np.array([[random.uniform(-1, 1) for _ in range(4)] for _ in range(4)]) + 2 * np.eye(4)
    Gn = A @ np.diag([-1, 1, 1, 1]) @ A.T
    # timelike gradient: p_a = g_ab * (frame time vector)
    gn = np.linalg.inv(Gn)
    pn = np.linalg.inv(A.T) @ np.array([1.0, 0.2, -0.1, 0.3])   # p_a with g^{ab} p_a p_b = -1 + 0.14 < 0 (timelike gradient)
    subs = {sp.Symbol(f'G{i}{j}'): Gn[i, j] for i in range(4) for j in range(i, 4)}
    subs.update({sp.Symbol(f'p{i}'): pn[i] for i in range(4)})
    subs.update({mu: 0.7, U: 0.3})
    Xn = float(X.subs(subs))
    assert Xn > 0
    Ln = float(L.subs(subs))
    for m in range(4):
        for n in range(m, 4):
            s = sp.Symbol(f'G{m}{n}')
            d = sp.diff(sqrtg * L, s)
            # for an off-diagonal symbol the derivative counts both g^{mn} and g^{nm}
            val = float(d.subs(subs)) * (1.0 if m == n else 0.5)
            T_var = -2.0 / float(sqrtg.subs(subs)) * val
            T_formula = Ln * gn[m, n] + (-0.7**2 / math.sqrt(2 * Xn)) * pn[m] * pn[n]
            worst = max(worst, abs(T_var - T_formula) / (1 + abs(T_formula)))
out['A_variation_vs_formula_worst_residual'] = worst
out['A_formula'] = 'T_mn = -U g_mn - mu^2 sqrt(2X) (g_mn + u_m u_n);  rho = T_mn u^m u^n = U;  p = -U - mu^2 sqrt(2X);  rho + p = -mu^2 sqrt(2X)'

# ---------- Part B ----------
t, r, th, ph = sp.symbols('t r theta phi', positive=True)
N = sp.Function('N')(t, r); a = sp.Function('a')(t); z = sp.Function('z')(r)
Psi = sp.Function('Psi')(t); Uf = sp.Function('U')
gdd = sp.diag(-N**2, a**2 * sp.exp(2 * z), a**2 * sp.exp(2 * z) * r**2, a**2 * sp.exp(2 * z) * r**2 * sp.sin(th)**2)
guu = gdd.inv()
x = [t, r, th, ph]
dPsi = sp.Matrix([sp.diff(Psi, xi) for xi in x])
Xb = sp.simplify(-sp.Rational(1, 2) * (dPsi.T * guu * dPsi)[0, 0])
sq = sp.diff(Psi, t) / N                  # sqrt(2X) for Psidot > 0, N > 0
mu2 = sp.Symbol('mu2', positive=True)
Lb = -mu2 * sq - Uf(Psi)
LX = -mu2 / sq
Tdd = Lb * gdd + LX * dPsi * dPsi.T
Tud = sp.simplify(guu * Tdd)
out['B_T^t_t'] = str(sp.simplify(Tud[0, 0]))
out['B_T^r_r'] = str(sp.simplify(Tud[1, 1]))
out['B_T^th_th'] = str(sp.simplify(Tud[2, 2]))
# field equation: (1/sqrt(-g)) d_m( sqrt(-g) L_X g^{mn} d_n Psi ) + L_Psi = 0
sg = N * a**3 * sp.exp(3 * z) * r**2 * sp.sin(th)
div = sum(sp.diff(sg * LX * (guu * dPsi)[m], x[m]) for m in range(4)) / sg
eom = sp.simplify(div - sp.diff(Uf(Psi), Psi))
out['B_field_equation (=0)'] = str(eom)
# K of the slices t = const (future-directed normal n^m = (1/N,0,0,0)): K = (1/sg) d_t(sg/N) = 3 adot/(a N)
K = sp.simplify(sp.diff(sg / N, t) / sg)
out['B_K_of_slices'] = str(K)
out['B_constraint'] = str(sp.simplify(eom - (mu2 * K - sp.diff(Uf(Psi), Psi)))) + '  (=0 means: mu^2 K = U\'(Psi))'
out['B_reading'] = ('with Psi = Psi(t) the equation mu^2 * 3 adot/(a N) = U\'(Psi(t)) forces N to be uniform on the slice when H != 0: '
                    'slices are constant-mean-curvature, K = 3H(t). Energy density of the field is U(Psi(t)) at every point of the slice, '
                    'inside a star as well. It is the cosmological value, not zero. The pressure differs from the cosmological one only through 1/N.')

# ---------- Part C ----------
GeV4_to_kgm3 = 1.602176634e-10 / (0.1973269804e-15)**3 / 2.99792458e8**2
rho_crit0 = 1.0537e-5 * 0.674**2 * (0.1973269804e-13)**3      # GeV^4
scales = {'NVG (0.615 GeV)^4': 1.05 * 0.859**4 / 4, 'GUT (3.2e16 GeV)^4': 3.2e16**4}
bodies_kgm3 = {'Sun mean density': 1408.0, 'neutron star (5e17 kg/m3)': 5e17,
               'black hole 10 Msun: M_Pl^2/r_s^2 (curvature scale as density)': None}
# curvature density scale of a 10 Msun hole: rho ~ c^2/(8 pi G r_s^2)
G = 6.67430e-11; c = 2.99792458e8; Msun = 1.98847e30
rs = 2 * G * 10 * Msun / c**2
bodies_kgm3['black hole 10 Msun: M_Pl^2/r_s^2 (curvature scale as density)'] = c**2 / (8 * math.pi * G * rs**2)
tab = {}
for sname, rc in scales.items():
    xx = rho_crit0 / rc
    T_res = xx * rho_crit0                      # |U| = rho^2/rho_c ; rho+p term is of the same order (x * rho_matter)
    row = {'x_today = rho_crit/rho_c': xx, '|T_Psi| ~ x*rho_crit [GeV^4]': T_res, '|T_Psi| [kg/m3]': T_res * GeV4_to_kgm3,
           'G_cosmo/G - 1 = -2x': -2 * xx}
    for b, rho_b in bodies_kgm3.items():
        row['ratio to ' + b] = T_res * GeV4_to_kgm3 / rho_b
    # lapse enhancement near the limiting slice of a 10 Msun hole: 1/N up to ~ 1/(H0 M)^2 (repo LAYERED_TIME_BRIDGE_RU.md:33-34: N plateau 1.8e-44)
    row['pressure term near limiting slice, x*rho_crit/1.8e-44, ratio to hole curvature scale'] = (
        T_res / 1.8e-44 * GeV4_to_kgm3 / bodies_kgm3['black hole 10 Msun: M_Pl^2/r_s^2 (curvature scale as density)'])
    tab[sname] = row
out['C_residuals'] = tab
# khronon term alpha a_i a^i (a_i = d_i ln N): not zero on static bodies. Energy density ~ alpha * M_Pl^2 * g^2 / c^4 relative to Newtonian field energy g^2/(8 pi G): ratio = alpha
out['C_khronon_alpha'] = {
    'alpha_if_M*_upper = sqrt(alpha) M_Pl = 7.70e14 GeV': (7.70e14 / 2.435e18)**2,
    'sqrt(1e-7)*2.435e18 GeV': math.sqrt(1e-7) * 2.435e18,
    'reading': 'the a_i a^i term of khronometric theory is alpha times the Newtonian field energy density: nonzero around every static body, PPN alpha_1, alpha_2 of order alpha',
}
out['C_bodies_kgm3'] = bodies_kgm3
json.dump(out, open('q4_cuscuton_stress.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
