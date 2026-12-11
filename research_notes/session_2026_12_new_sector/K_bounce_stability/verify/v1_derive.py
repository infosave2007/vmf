#!/usr/bin/env python3
"""Verifier, step 1: independent derivation checks (exact arithmetic).
(a) Euler-Lagrange expressions of sqrt(-gamma) L_n (L_n as printed in the G report) for a general 2D metric
    (lapse N, shift beta, Lambda) and areal radius R, compared off shell with
       G_ab = -(2/R) h'(psi)(nabla_a nabla_b R - gamma_ab box R) - gamma_ab (3 h - 2 psi h'),   h = psi^n,
    and E_R compared with the Bianchi combination  (R/2) nabla^a G_ab nabla^b R + G_ab nabla^a R nabla^b R.
(b) K2 on shell for a perfect fluid from the Bianchi identity, for h = psi/(1 - psi) (ell = 1); compared with the
    builder's algebraic formula.  Kretschmann decomposition.
"""
import json, random, sys
import sympy as sp

t, x = sp.symbols('t x')
out = {}

# ---------- (a) EL check ----------
def jets(name):
    return sp.symbols(f'{name} {name}_t {name}_x {name}_tt {name}_tx {name}_xx')

JN, JB, JL, JR = jets('N'), jets('B'), jets('L'), jets('R')

class F:
    """a field given by its 2-jet; derivative returns jets (only up to second order needed in L)"""
    def __init__(self, J): self.J = J
    @property
    def v(self): return self.J[0]
    def d(self, i): return self.J[1 + i]
    def dd(self, i, j): return self.J[3 + i + j]

def lagrangian(n):
    N, B, L, R = F(JN), F(JB), F(JL), F(JR)
    # metric components as jets: g_tt = -N^2 + L^2 B^2, g_tx = L^2 B, g_xx = L^2
    # build generic function expressions to differentiate symbolically
    Nf, Bf, Lf, Rf = [sp.Function(s)(t, x) for s in ('Nf', 'Bf', 'Lf', 'Rf')]
    g = sp.Matrix([[-Nf**2 + Lf**2*Bf**2, Lf**2*Bf], [Lf**2*Bf, Lf**2]])
    gi = g.inv()
    X = (t, x)
    Gam = [[[sum(gi[a, d]*(sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(2))/2
             for c in range(2)] for b in range(2)] for a in range(2)]
    def riem(a, b, c, d):  # R^a_{bcd}
        r = sp.diff(Gam[a][b][d], X[c]) - sp.diff(Gam[a][b][c], X[d])
        r += sum(Gam[a][c][e]*Gam[e][b][d] - Gam[a][d][e]*Gam[e][b][c] for e in range(2))
        return r
    Ric = sp.Matrix(2, 2, lambda b, d: sum(riem(a, b, a, d) for a in range(2)))
    Rs = sum(gi[a, b]*Ric[a, b] for a in range(2) for b in range(2))
    K2 = Rs/2
    dR = [sp.diff(Rf, X[a]) for a in range(2)]
    hess = sp.Matrix(2, 2, lambda a, b: sp.diff(Rf, X[a], X[b]) - sum(Gam[c][a][b]*dR[c] for c in range(2)))
    gr2 = sum(gi[a, b]*dR[a]*dR[b] for a in range(2) for b in range(2))
    psi = (1 - gr2)/Rf**2
    S = -(gi*hess)/Rf            # S^a_b
    trS = S.trace(); detS = S.det()
    if n == 1:
        Ln = 2*Rf**2*(K2 + psi + 2*trS)
    elif n == 2:
        Ln = 2*Rf**2*((4*K2*psi + 8*detS)*sp.log(Rf) + 6*K2*psi + 12*detS + 4*psi*trS - psi**2)
    else:
        Ln = -Rf**2*psi**(n - 2)*(sp.Rational(2*n, n - 2)*K2*psi + sp.Rational(4*n*(n - 1), n - 2)*detS
                                  - 4*n*psi*trS + 2*(2*n - 3)*psi**2)
    Lag = Nf*Lf*Ln               # sqrt(-gamma) = N Lambda
    # replace derivatives by jet symbols
    rep = {}
    for f, J in ((Nf, JN), (Bf, JB), (Lf, JL), (Rf, JR)):
        rep[sp.diff(f, t, t)] = J[3]; rep[sp.diff(f, t, x)] = J[4]; rep[sp.diff(f, x, x)] = J[5]
    Lag = Lag.subs(rep)
    rep = {}
    for f, J in ((Nf, JN), (Bf, JB), (Lf, JL), (Rf, JR)):
        rep[sp.diff(f, t)] = J[1]; rep[sp.diff(f, x)] = J[2]
    Lag = Lag.subs(rep)
    rep = {Nf: JN[0], Bf: JB[0], Lf: JL[0], Rf: JR[0]}
    return Lag.subs(rep)

def rand_poly(rng, c0, deg=4):
    p = sp.Rational(c0)
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            if i + j == 0: continue
            p += sp.Rational(rng.randint(-9, 9), rng.randint(7, 23))*t**i*x**j/sp.factorial(i)/sp.factorial(j)
    return p

def el(Lag, J, sub_fields, pt):
    """EL expression for the field with jet J, evaluated at pt after substituting polynomial fields"""
    def S(e):  # substitute fields
        return e.subs(sub_fields, simultaneous=True)
    e = S(sp.diff(Lag, J[0]))
    e -= sp.diff(S(sp.diff(Lag, J[1])), t) + sp.diff(S(sp.diff(Lag, J[2])), x)
    e += sp.diff(S(sp.diff(Lag, J[3])), t, 2) + sp.diff(S(sp.diff(Lag, J[4])), t, x) + sp.diff(S(sp.diff(Lag, J[5])), x, 2)
    return sp.nsimplify(e.subs(pt))

def covariant(n, Np, Lp, Rp, pt):
    """G_ab for h = psi^n on the diagonal metric (beta = 0), and the Bianchi combination"""
    g = sp.diag(-Np**2, Lp**2); gi = g.inv(); X = (t, x)
    Gam = [[[sum(gi[a, d]*(sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(2))/2
             for c in range(2)] for b in range(2)] for a in range(2)]
    dR = [sp.diff(Rp, X[a]) for a in range(2)]
    hess = sp.Matrix(2, 2, lambda a, b: sp.diff(Rp, X[a], X[b]) - sum(Gam[c][a][b]*dR[c] for c in range(2)))
    box = sum(gi[a, a]*hess[a, a] for a in range(2))
    psi = (1 - sum(gi[a, a]*dR[a]**2 for a in range(2)))/Rp**2
    h, hp = psi**n, n*psi**(n - 1)
    Gab = sp.Matrix(2, 2, lambda a, b: -(2/Rp)*hp*(hess[a, b] - g[a, b]*box) - g[a, b]*(3*h - 2*psi*hp))
    # divergence nabla^a G_ab
    def cov_d(T, c):   # nabla_c T_ab
        return sp.Matrix(2, 2, lambda a, b: sp.diff(T[a, b], X[c]) - sum(Gam[e][c][a]*T[e, b] + Gam[e][c][b]*T[a, e] for e in range(2)))
    dG = [cov_d(Gab, c) for c in range(2)]
    div = [sum(gi[c, c]*dG[c][c, b] for c in range(2)) for b in range(2)]
    upR = [gi[a, a]*dR[a] for a in range(2)]
    comb = Rp/2*sum(div[b]*upR[b] for b in range(2)) + sum(Gab[a, b]*upR[a]*upR[b] for a in range(2) for b in range(2))
    gr2 = sum(gi[a, a]*dR[a]**2 for a in range(2))
    ev = lambda e: sp.nsimplify(e.subs(pt))
    return ev(Gab[0, 0]), ev(Gab[0, 1]), ev(Gab[1, 1]), ev(comb), ev(gr2)

rng = random.Random(20261211)
res_a = []
ok_a = True
for trial in range(2):
    Np, Lp, Rp = rand_poly(rng, 1 + trial), rand_poly(rng, 2 - trial), rand_poly(rng, 3)
    pt = {t: sp.Rational(1, 7 + trial), x: sp.Rational(-1, 5)}
    def subs_for(J, p):
        return [(J[5], sp.diff(p, x, 2)), (J[4], sp.diff(p, t, x)), (J[3], sp.diff(p, t, 2)), (J[2], sp.diff(p, x)), (J[1], sp.diff(p, t)), (J[0], p)]
    sub = subs_for(JN, Np) + subs_for(JL, Lp) + subs_for(JR, Rp) + subs_for(JB, sp.Integer(0))
    ratios_by_n = []
    for n in (1, 2, 3, 4):
        Lag = lagrangian(n)
        EN, EB, EL_, ER = (el(Lag, J, sub, pt) for J in (JN, JB, JL, JR))
        Gtt, Gtx, Gxx, comb, gr2 = covariant(n, Np, Lp, Rp, pt)
        Nv, Lv, Rv = (sp.nsimplify(p.subs(pt)) for p in (Np, Lp, Rp))
        r1 = EN/(Lv*Rv**2*Gtt/Nv**2)
        r2 = EB/(Lv*Rv**2*Gtx/Nv)
        r3 = EL_/(Nv*Rv**2*Gxx/Lv**2)
        r4 = ER*gr2/(Nv*Lv*Rv*comb)
        ratios = [sp.nsimplify(r) for r in (r1, r2, r3, r4)]
        ratios_by_n.append([str(r) for r in ratios])
        print('trial', trial, 'n', n, 'ratios E_N, E_beta, E_Lambda, E_R:', ratios, flush=True)
    same = all(r == ratios_by_n[0] for r in ratios_by_n)
    ok_a &= same
    res_a.append({'trial': trial, 'ratios_by_n': ratios_by_n, 'n_independent': same})
out['EL_check'] = {'results': res_a, 'all_ratios_n_independent_exact': bool(ok_a)}

# ---------- (b) K2 on shell from Bianchi ----------
r, r0, r1, rho, p, K2s, psi = sp.symbols('r r0 r1 rho p K2 psi')   # kappa = 8 pi G = 3 (rho_c = 1, ell = 1)
kap = 3
h = psi/(1 - psi)
hp, hpp = sp.diff(h, psi), sp.diff(h, psi, 2)
W = 3*h - 2*psi*hp
Wp = sp.diff(W, psi)
eta = sp.diag(-1, 1)
T = sp.diag(rho, p)                       # T_ab in the comoving orthonormal frame
Ttr = -rho + p
H = (r/(2*hp))*(-kap*T + eta*(kap*Ttr + W))  # nabla_a nabla_b r on shell
trH = -H[0, 0] + H[1, 1]
dr = sp.Matrix([r0, r1]); dr_up = eta*dr
dpsi = sp.Matrix([-2*sum(H[a, c]*dr_up[c] for c in range(2))/r**2 - 2*psi*dr[a]/r for a in range(2)])
dpsi_up = eta*dpsi
Mx = H - eta*trH
sols = []
for b in range(2):
    div = (-2*sum((hpp*dpsi_up[a]/r - hp*dr_up[a]/r**2)*Mx[a, b] for a in range(2))
           - (2*hp/r)*K2s*dr[b] - Wp*dpsi[b])
    eq = (r/2)*div + kap*sum(T[a, b]*dr_up[a] for a in range(2)) - kap*p*dr[b]
    sol = sp.solve(eq, K2s)[0]
    # psi constraint: psi = (1 + r0^2 - r1^2)/r^2  -> eliminate r1^2
    sol = sp.simplify(sol.subs(r1, sp.sqrt(1 + r0**2 - psi*r**2)))
    sols.append(sol)
u = sp.symbols('u')
xx, yy = rho, p
eps = 1/(1 + u); s = u/(1 + u)
K2_builder = s*(1 - 9*s + 9*s**2) + sp.Rational(3, 2)*eps**2*((1 - 6*s)*(yy - xx) - 2*yy) + 9*eps**3*xx*yy
d0 = sp.simplify(sols[0].subs(psi, s) - K2_builder)
d1 = sp.simplify(sols[1].subs(psi, s) - K2_builder)
print('K2(Bianchi, b=t) - K2(builder) =', d0)
print('K2(Bianchi, b=chi) - K2(builder) =', d1)
free = sols[0].free_symbols
out['K2_check'] = {'K2_bianchi_minus_builder_t': str(d0), 'K2_bianchi_minus_builder_chi': str(d1),
                   'free_symbols_of_K2': sorted(str(f) for f in free)}
# box r / r and trace-free part
B_me = sp.simplify((trH/r).subs(psi, s))
B_builder = s*(3*eps - 2) + sp.Rational(3, 2)*eps**2*(yy - xx)
TF = H - eta*trH/2
TF2 = sp.simplify((TF[0, 0]**2 + TF[1, 1]**2).subs(psi, s))     # H_ab H^ab trace-free part (diagonal)
out['Kretschmann'] = {'B_minus_builder': str(sp.simplify(B_me - B_builder)),
                      '8 TF^2/r^2 - 9 eps^4 (x+y)^2': str(sp.simplify(8*TF2/r**2 - 9*eps**4*(xx + yy)**2))}
print(out['Kretschmann'])
# background: K2 for x = u, y = x/3 must be eps^2 x (x-1); K < 24
K2bg = sp.simplify(K2_builder.subs({rho: u, p: u/3}))
out['K2_background_minus_eps2x(x-1)'] = str(sp.simplify(K2bg - u*(u - 1)/(1 + u)**2))
Bbg = B_builder.subs({rho: u, p: u/3})
Kbg = sp.simplify(4*K2bg**2 + 9*eps**4*(u + u/3)**2 + 4*Bbg**2 + 4*s**2)
out['24-K_background'] = str(sp.factor(sp.simplify(24 - Kbg)))
print(out['K2_background_minus_eps2x(x-1)'], '| 24 - K_bg =', out['24-K_background'])
json.dump(out, open('v1_derive.json', 'w'), indent=1)
