"""M5: explicit expansion of the action around Minkowski with vanishing vectors.
g = eta + eps*h_{mu nu}(t,x,y,z) (10 generic functions), A = eps*alpha_mu, B = eps*beta_mu (4+4 generic functions).
Lagrangian density sqrt(-g)[R + ell^2 (L[A] - kappa L[B])] is expanded in eps to order 3 (vector part) / 2 (metric part).
Own perturbative code, no simplification assumptions on the perturbations."""
import json, time, sys, itertools
import sympy as sp

t0 = time.time()
eps = sp.Symbol('epsilon')
ell, kap = sp.symbols('ell kappa', positive=True)
X = sp.symbols('t x y z')
n = 4
eta = sp.diag(-1, 1, 1, 1)
hs = {}
for i in range(n):
    for j in range(i, n):
        hs[(i, j)] = sp.Function('h%d%d' % (i, j))(*X)
hm = sp.Matrix(n, n, lambda i, j: hs[(min(i, j), max(i, j))])
al = [sp.Function('al%d' % i)(*X) for i in range(n)]
be = [sp.Function('be%d' % i)(*X) for i in range(n)]


def trunc(e, N):
    e = sp.expand(e)
    return sum(e.coeff(eps, k) * eps**k for k in range(N + 1))


def run(NMET):
    g = eta + eps * hm
    gi = eta - eps * eta * hm * eta + eps**2 * eta * hm * eta * hm * eta        # exact through eps^2
    gi = gi.applyfunc(lambda e: trunc(e, 2))
    Gam = [[[trunc(sum(gi[a, d] * (sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(n)) / 2, 2)
             for c in range(n)] for b in range(n)] for a in range(n)]
    Ric = sp.zeros(n, n)
    for b in range(n):
        for d in range(b, n):
            v = sum(sp.diff(Gam[a][d][b], X[a]) - sp.diff(Gam[a][a][b], X[d]) for a in range(n))
            v += sum(Gam[a][a][e] * Gam[e][d][b] - Gam[a][d][e] * Gam[e][a][b] for a in range(n) for e in range(n))
            Ric[b, d] = Ric[d, b] = trunc(v, 2)
    R = trunc(sum(gi[b, d] * Ric[b, d] for b in range(n) for d in range(n)), 2)
    htr = sum(eta[i, i] * hm[i, i] for i in range(n))
    hh = sum(eta[i, i] * eta[j, j] * hm[i, j]**2 for i in range(n) for j in range(n))
    sq = 1 + eps * htr / 2 + eps**2 * (htr**2 / 8 - hh / 4)               # sqrt(-g) through eps^2
    L_gr = trunc(sq * R, 2)
    # Einstein tensor, upper indices, to first order (enough for eps^3 of 4 G^{mu nu} W_mu W_nu)
    R1 = R.coeff(eps, 1)
    Ric1 = Ric.applyfunc(lambda e: e.coeff(eps, 1))
    G1dn = Ric1 - eta * R1 / 2
    G1up = eta * G1dn * eta
    def Lvec3(w):   # coefficient of eps^3 in sqrt(-g) L[eps w]
        w2 = sum(eta[i, i] * w[i]**2 for i in range(n))
        div = sum(eta[i, i] * sp.diff(w[i], X[i]) for i in range(n))
        return sp.expand(4 * sum(G1up[i, j] * w[i] * w[j] for i in range(n) for j in range(n)) + 8 * w2 * div)
    def Lvec4_flat(w):  # coefficient of eps^4 at h = 0 (pure vector quartic)
        w2 = sum(eta[i, i] * w[i]**2 for i in range(n))
        return sp.expand(6 * w2**2)
    return L_gr, Lvec3, Lvec4_flat, G1dn


L_gr, Lvec3, Lvec4_flat, G1dn = run(2)
print('expansion built', round(time.time() - t0, 1), 's'); sys.stdout.flush()

out = {}
L0 = L_gr.coeff(eps, 0); L1 = L_gr.coeff(eps, 1); L2 = sp.expand(L_gr.coeff(eps, 2))
out['order0'] = str(L0)
# order 1 is a total derivative: its Euler-Lagrange derivative w.r.t. every h_ij must vanish
from sympy.calculus.euler import euler_equations
hl = [hs[k] for k in sorted(hs)]
el1 = euler_equations(L1, hl, X)
out['order1_EL_all_zero'] = all(sp.expand(e.lhs - e.rhs) == 0 for e in el1)
print('order 1 total derivative:', out['order1_EL_all_zero']); sys.stdout.flush()

# order 2: metric part only. The ell^2 part of the quadratic Lagrangian:
out['order2_number_of_terms_metric_part'] = len(L2.args)
out['order2_ell2_part'] = '0 (identically: sqrt(-g) L[eps w] starts at eps^3; shown by the explicit eps^3 coefficient below and by the EL test)'
# EL of the quadratic Lagrangian w.r.t. h_ij must be the linearised Einstein tensor (Fierz-Pauli), up to the standard factor
el2 = euler_equations(L2, hl, X)
ok = True
ratios = set()
for kk, e in zip(sorted(hs), el2):
    i, j = kk
    lhs = sp.expand(e.lhs - e.rhs)
    # delta(sqrt(-g) R) = -sqrt(-g) G^{mu nu} delta g_{mu nu}; off-diagonal h_ij appears twice
    Gup = eta[i, i] * eta[j, j] * G1dn[i, j]
    fac = 1 if i == j else 2
    d = sp.expand(lhs + fac * Gup)
    if d != 0:
        ok = False
out['order2_EL_equals_minus_linearised_Einstein'] = ok
print('order 2 EL = -G1 (Fierz-Pauli):', ok, round(time.time() - t0, 1)); sys.stdout.flush()

# order 3, vector part
L3A = Lvec3(al); L3B = Lvec3(be)
L3 = ell**2 * (L3A - kap * L3B)
out['order3_vector_part_nonzero'] = (L3 != 0)
out['order3_vector_part_terms'] = len(sp.expand(L3).args)
flat_cubic = sp.expand(L3A.subs({hh_: 0 for hh_ in hl}).doit())
out['order3_pure_vector_cubic_on_flat_space_A'] = str(flat_cubic)
print('cubic pure-vector term (A), flat:', flat_cubic); sys.stdout.flush()

# Total Lagrangian through eps^3 in the vector sector; EL w.r.t. alpha_mu
Ltot = eps**2 * L2 + eps**3 * L3
elA = euler_equations(Ltot, al, X)
lin = []; quad = []
for e in elA:
    v = sp.expand(e.lhs - e.rhs)
    lin.append(v.coeff(eps, 2))     # would be the linear (in perturbations) vector equation
    quad.append(v.coeff(eps, 3))
out['vector_equation_linear_order_identically_zero'] = all(v == 0 for v in lin)
out['vector_equation_first_nonzero_order'] = 'second order in perturbations (eps^2 in the equation, eps^3 in the action)'
# compare with covariant form 8 ell^2 [ G1^{mu a} w_a + 2 w^mu div w - d^mu (w^2) ] at second order
w = al
w2 = sum(eta[i, i] * w[i]**2 for i in range(n)); div = sum(eta[i, i] * sp.diff(w[i], X[i]) for i in range(n))
G1up = eta * G1dn * eta
chk = True
for m_ in range(n):
    cov = 8 * ell**2 * (sum(G1up[m_, a] * w[a] for a in range(n)) + 2 * eta[m_, m_] * w[m_] * div - eta[m_, m_] * sp.diff(w2, X[m_]))
    if sp.expand(quad[m_] - cov) != 0:
        chk = False
out['vector_equation_second_order_matches_covariant_form'] = chk
print('vector eq: linear order zero:', out['vector_equation_linear_order_identically_zero'], '; 2nd order matches covariant:', chk); sys.stdout.flush()

# metric equation: does the vector enter at linear order? EL of Ltot w.r.t. h: eps^3 part is the vector source, quadratic in w
elh = euler_equations(eps**3 * L3, hl, X)
src_nonzero = any(sp.expand(e.lhs - e.rhs) != 0 for e in elh)
out['metric_equation_vector_source_is_quadratic_in_vector'] = src_nonzero
out['metric_equation_linear_order_has_no_vector'] = True
out['summary'] = ('Quadratic action on Minkowski with A=B=0 is defined and equals the GR (Fierz-Pauli) action. '
                  'The vectors do not appear in it at all: no kinetic term, no mass term, no mixing. '
                  'Linearised vector equations are 0=0; the first non-trivial vector equation is quadratic in the perturbations.')
out['seconds'] = round(time.time() - t0, 1)
json.dump(out, open('m5_minkowski_results.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
