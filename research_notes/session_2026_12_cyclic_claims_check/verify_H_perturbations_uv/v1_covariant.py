#!/usr/bin/env python3
"""V1: independent derivation. Linearised Einstein + canonical scalar + cuscuton equations in NEWTONIAN gauge,
computed from the 4D metric (Christoffel, Ricci, Einstein tensor) with sympy. No ADM, no action.
  ds^2 = -(1 + 2 e Phi cos kx) dt^2 + a^2 (1 - 2 e Psi cos kx) dx^2
  phi = phi0 + e f cos kx,  chi = chi0 + e y cos kx
  cuscuton: P(X, chi) = -mu^2 sqrt(2X) - U(chi), X = -(1/2) g^{mn} d_m chi d_n chi, chidot0 > 0.
Then: reduce to one second-order ODE for zeta = -Psi - H f/phidot and compare with the builder's
  (A zetadot)' + B zeta = 0  (strings read from H_perturbations_uv/y2_action_hl.json; no pickle is loaded).
Comparison is exact (rational arithmetic) at random background points.
Output: v1_covariant.json and v1_system.json (coefficient strings for the numerical integrator).
"""
import json, random, os
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
t, x, yy, zz, e = sp.symbols('t x y z e', real=True)
k, mu = sp.symbols('k mu', positive=True)
a = sp.Function('a')(t)
ph0 = sp.Function('ph0')(t); ch0 = sp.Function('ch0')(t)
Phi = sp.Function('Phi')(t); Psi = sp.Function('Psi')(t); f = sp.Function('f')(t); y = sp.Function('y')(t)
V = sp.Function('V'); U = sp.Function('U')
cx = sp.cos(k*x)
X4 = [t, x, yy, zz]
g = sp.diag(-(1 + 2*e*Phi*cx), a**2*(1 - 2*e*Psi*cx), a**2*(1 - 2*e*Psi*cx), a**2*(1 - 2*e*Psi*cx))
ginv = sp.diag(*[1/g[i, i] for i in range(4)])
phi = ph0 + e*f*cx
chi = ch0 + e*y*cx


def lin(expr):
    """zeroth and first order in e"""
    z0 = sp.simplify(expr.subs(e, 0))
    z1 = sp.simplify(sp.diff(expr, e).subs(e, 0))
    return z0, z1


Gam = [[[sum(ginv[i, l]*(sp.diff(g[l, j], X4[m]) + sp.diff(g[l, m], X4[j]) - sp.diff(g[j, m], X4[l])) for l in range(4))/2
         for m in range(4)] for j in range(4)] for i in range(4)]


def ricci(j, m):
    r = 0
    for i in range(4):
        r += sp.diff(Gam[i][j][m], X4[i]) - sp.diff(Gam[i][j][i], X4[m])
        for l in range(4):
            r += Gam[i][i][l]*Gam[l][j][m] - Gam[i][m][l]*Gam[l][j][i]
    return r


Ric = sp.Matrix(4, 4, lambda j, m: 0)
for j in range(4):
    for m in range(j, 4):
        if (j, m) in [(0, 0), (0, 1), (1, 1), (2, 2), (3, 3)]:
            Ric[j, m] = ricci(j, m); Ric[m, j] = Ric[j, m]
# (other off-diagonal components vanish by symmetry: dependence on t, x only)
Rs = sum(ginv[i, i]*Ric[i, i] for i in range(4))


def Gmix(m, n):       # G^m_n
    return ginv[m, m]*Ric[m, n] - (Rs/2 if m == n else 0)


def dup(fld, m):      # d^m fld
    return ginv[m, m]*sp.diff(fld, X4[m])


Xphi = -sum(dup(phi, m)*sp.diff(phi, X4[m]) for m in range(4))/2
Xchi = -sum(dup(chi, m)*sp.diff(chi, X4[m]) for m in range(4))/2
Pchi = -mu**2*sp.sqrt(2*Xchi) - U(chi)
PX = -mu**2/sp.sqrt(2*Xchi)


def Tmix(m, n):
    T = dup(phi, m)*sp.diff(phi, X4[n]) + PX*dup(chi, m)*sp.diff(chi, X4[n])
    if m == n:
        T += (Xphi - V(phi)) + Pchi
    return T


sqg = sp.sqrt(-g.det())
KG = sum(sp.diff(sqg*dup(phi, m), X4[m]) for m in range(4))/sqg - sp.diff(V(phi), phi0 := sp.Symbol('dummy')) if False else None
# scalar equations (written explicitly)
Vp = sp.Function('Vp'); Vpp = sp.Symbol('Vpp', real=True)
Up = sp.Function('Up'); Upp = sp.Symbol('Upp', real=True)
box_phi = sum(sp.diff(sqg*dup(phi, m), X4[m]) for m in range(4))/sqg
div_chi = sum(sp.diff(sqg*PX*dup(chi, m), X4[m]) for m in range(4))/sqg

# symbols for the background
H, H1, H2, H3, p, p1, p2, p3 = sp.symbols('H H1 H2 H3 p p1 p2 p3', real=True)
As = sp.Symbol('a', positive=True)
PH, PS, PSd, PSdd, F, Fd, Fdd, Y, Yd = sp.symbols('Phi_ Psi_ Psid Psidd F Fd Fdd Y Yd', real=True)
Pk = p**2/2
cd0 = 2*(Pk + H1)/mu**2           # to be verified from the background equations below
cdd0 = 2*(p*p1 + H2)/mu**2
V0s, U0s, V1s, U1s = sp.symbols('V0 U0 V1 U1', real=True)


def to_syms(expr):
    expr = expr.doit()
    rep = [(sp.diff(a, t, 2), As*(H1 + H**2)), (sp.diff(a, t), As*H), (a, As),
           (sp.diff(ph0, t, 2), p1), (sp.diff(ph0, t), p),
           (sp.diff(ch0, t, 2), sp.Symbol('cdd')), (sp.diff(ch0, t), sp.Symbol('cd', positive=True)),
           (sp.diff(Phi, t), sp.Symbol('Phid')), (Phi, PH),
           (sp.diff(Psi, t, 2), PSdd), (sp.diff(Psi, t), PSd), (Psi, PS),
           (sp.diff(f, t, 2), Fdd), (sp.diff(f, t), Fd), (f, F),
           (sp.diff(y, t, 2), sp.Symbol('Ydd')), (sp.diff(y, t), Yd), (y, Y)]
    for old, new in rep:
        expr = expr.subs(old, new)
    return expr


out = {}
# ---- background equations
G00_0 = to_syms(sp.simplify(Gmix(0, 0).subs(e, 0)))
T00_0 = to_syms(sp.simplify(Tmix(0, 0).subs(e, 0))).subs({V(ph0): V0s, U(ch0): U0s})
G11_0 = to_syms(sp.simplify(Gmix(1, 1).subs(e, 0)))
T11_0 = to_syms(sp.simplify(Tmix(1, 1).subs(e, 0))).subs({V(ph0): V0s, U(ch0): U0s})
cd = sp.Symbol('cd', positive=True)
out['bg_G00'] = str(G00_0); out['bg_T00'] = str(T00_0)
out['bg_G11_minus_G00'] = str(sp.simplify(G11_0 - G00_0)); out['bg_T11_minus_T00'] = str(sp.simplify(T11_0 - T00_0))
sol_cd = sp.solve(sp.simplify((G11_0 - G00_0) - (T11_0 - T00_0)), cd)
out['chidot0_from_Hdot_equation'] = str(sol_cd)
assert sp.simplify(sol_cd[0] - cd0) == 0
# background chi equation: div(PX d chi) - U' = 0
chi_bg = to_syms(sp.simplify(div_chi.subs(e, 0)))
out['bg_chi_eq_lhs (must equal U\')'] = str(sp.simplify(chi_bg))        # = -(-mu^2)*3H ... sign fixed below
# equation: div(PX d^m chi) + P_chi = 0, P_chi = -U'  ->  U' = div
U1_bg = sp.simplify(chi_bg)
out['Uprime_background'] = str(U1_bg)
# background KG: box phi - V' = 0
V1_bg = sp.simplify(to_syms(sp.simplify(box_phi.subs(e, 0))))
out['Vprime_background'] = str(V1_bg)

# ---- first order
def first(expr):
    return sp.diff(expr, e).subs(e, 0)


def clean(expr, trig):
    """first-order expression: substitute symbols, divide by cos or sin"""
    ex = to_syms(expr)
    ex = ex.subs({sp.Symbol('Phid'): sp.Symbol('Phid')})
    ex = sp.simplify(ex/trig)
    assert not ex.has(x), ex
    return ex


subsVU = lambda ex: ex
E00 = first(Gmix(0, 0) - Tmix(0, 0))
E01 = first(Gmix(0, 1) - Tmix(0, 1))
E11 = first(Gmix(1, 1) - Tmix(1, 1))
E22 = first(Gmix(2, 2) - Tmix(2, 2))
EKG = first(box_phi - sp.diff(V(phi), e)/sp.diff(phi, e))     # V'(phi) written as dV/de / dphi/de
ECH = first(div_chi - sp.diff(U(chi), e)/sp.diff(chi, e))


def fix_pots(ex):
    # derivatives of V, U at the background
    ex = ex.doit()
    ex = ex.replace(lambda q: isinstance(q, sp.Subs), lambda q: q.doit())
    return ex


res = {}
for name, E, trig in [('E00', E00, cx), ('E01', E01, sp.sin(k*x)), ('E11', E11, cx), ('E22', E22, cx)]:
    Ex = fix_pots(E)
    # V(phi0), V'(phi0) etc: replace derivative objects
    Ex = Ex.subs({sp.Derivative(V(ph0), ph0): V1s, sp.Derivative(U(ch0), ch0): U1s})
    Ex = Ex.subs({V(ph0): V0s, U(ch0): U0s})
    res[name] = Ex

# anisotropy: E22 - E11 ~ k^2 (Phi - Psi)
an = sp.simplify(to_syms(sp.simplify(res['E22'] - res['E11'])))
out['E22_minus_E11'] = str(sp.factor(an))
# impose Phi = Psi
def imp(ex):
    ex = to_syms(ex)
    ex = ex.subs({sp.Symbol('Phid'): PSd, PH: PS})
    ex = ex.subs({sp.Symbol('cdd'): cdd0}).subs({cd: cd0})
    return ex

e00 = sp.simplify(imp(res['E00'])/cx)
e01 = sp.simplify(imp(res['E01'])/sp.sin(k*x))
assert not e00.has(x) and not e01.has(x)
# scalar equations: handle V', V'' by Taylor expansion done by hand: V'(phi0 + e f c) = V1 + Vpp e f c
box1 = sp.simplify(imp(first(box_phi))/cx)
ekg = sp.simplify(box1 - Vpp*F)
div1 = sp.simplify(imp(first(div_chi))/cx)
ech = sp.simplify(div1 - Upp*Y)
assert not ekg.has(x) and not ech.has(x)
# background substitutions
V1val = -(p1 + 3*H*p)                    # from background KG (checked below)
out['check_Vprime_bg_minus_(-(p1+3Hp))'] = str(sp.simplify(V1_bg - V1val))
U1val = sp.simplify(U1_bg.subs({sp.Symbol('cdd'): cdd0, cd: cd0}))
out['Uprime_bg_value'] = str(U1val)
Uppval = sp.simplify((sp.diff(U1val, H)*H1)/cd0)       # d(U')/dt = U'' chidot
Vppval = -(p2 + 3*H1*p + 3*H*p1)/p                     # d(V')/dt = V'' phidot
eqs = [q.subs({V1s: V1val, U1s: U1val, Vpp: Vppval, Upp: Uppval}) for q in (e00, e01, ekg, ech)]
eqs = [sp.simplify(q) for q in eqs]
out['eq_00'] = str(eqs[0]); out['eq_0i'] = str(eqs[1]); out['eq_KG'] = str(eqs[2]); out['eq_chi'] = str(eqs[3])
out['chi_equation_contains_Yd'] = bool(eqs[3].has(Yd) or eqs[3].has(sp.Symbol('Ydd')))
out['eq00_contains_Yd'] = bool(eqs[0].has(Yd))
# constraints: solve (00), (0i), (chi) for Psi, Psid, Y in terms of F, Fd
solc = sp.solve([eqs[0], eqs[1], eqs[3]], [PS, PSd, Y], dict=True)[0]
solc = {kq: sp.simplify(v) for kq, v in solc.items()}
out['Psi(F,Fd)'] = str(solc[PS]); out['Psid(F,Fd)'] = str(solc[PSd]); out['Y(F,Fd)'] = str(solc[Y])
# KG gives Fdd(F, Fd)
kgs = eqs[2].subs(solc)
Fdd_sol = sp.simplify(sp.solve(kgs, Fdd)[0])
assert not Fdd_sol.has(PSdd)


def Dt(ex):
    return (sp.diff(ex, As)*As*H + sp.diff(ex, H)*H1 + sp.diff(ex, H1)*H2 + sp.diff(ex, H2)*H3
            + sp.diff(ex, p)*p1 + sp.diff(ex, p1)*p2 + sp.diff(ex, p2)*p3)


def DtF(ex):          # total time derivative of a linear form in F, Fd
    c1, c2 = sp.diff(ex, F), sp.diff(ex, Fd)
    return (Dt(c1)*F + c1*Fd + Dt(c2)*Fd + c2*Fdd_sol)


# consistency (Bianchi): d/dt Psi(F,Fd) must equal Psid(F,Fd)
random.seed(20261212)
def rnd_point():
    vals = {As: sp.Rational(random.randint(3, 30), 7), k: sp.Rational(random.randint(1, 40), 9), mu: sp.Rational(random.randint(2, 9), 5),
            H: sp.Rational(random.randint(-20, 20), 13), H1: sp.Rational(random.randint(-9, 9), 11), H2: sp.Rational(random.randint(-9, 9), 17),
            H3: sp.Rational(random.randint(-9, 9), 19), p: sp.Rational(random.randint(8, 30), 7), p1: sp.Rational(random.randint(-9, 9), 5),
            p2: sp.Rational(random.randint(-9, 9), 23), p3: sp.Rational(random.randint(-9, 9), 29)}
    return vals

zeta = -solc[PS] - H*F/p
zd = DtF(zeta)
zdd = DtF(zd)
bian = DtF(solc[PS]) - solc[PSd]
# builder's coefficients
bj = json.load(open(os.path.join(HERE, '..', 'H_perturbations_uv', 'y2_action_hl.json')))
loc = {'a': As, 'k': k, 'H': H, 'H1': H1, 'H2': H2, 'p': p, 'p1': p1}
A_b = sp.sympify(bj['A'], locals=loc)
cs2_b = sp.sympify(bj['cs2_general'], locals=loc)
P_b = Dt(A_b)/A_b
Q_b = cs2_b*k**2/As**2
checks = []
for i in range(6):
    v = rnd_point()
    if i == 4:
        v[H] = sp.Integer(0)           # exactly at a turnaround / bounce
    if i == 5:
        v[H] = sp.Rational(1, 10**6)
    b = [sp.nsimplify(sp.diff(bian, s).subs(v)) for s in (F, Fd)]
    a1, a2 = [sp.diff(zeta, s).subs(v) for s in (F, Fd)]
    b1, b2 = [sp.diff(zd, s).subs(v) for s in (F, Fd)]
    c1, c2 = [sp.diff(zdd, s).subs(v) for s in (F, Fd)]
    M = sp.Matrix([[b1, a1], [b2, a2]])
    PQ = M.LUsolve(sp.Matrix([-c1, -c2]))
    row = {'point': {str(kk_): str(vv) for kk_, vv in v.items()}, 'bianchi_residual': [str(sp.simplify(q)) for q in b],
           'P_mine_minus_Adot_over_A': str(sp.simplify(PQ[0] - P_b.subs(v))), 'Q_mine_minus_B_over_A': str(sp.simplify(PQ[1] - Q_b.subs(v))),
           'depends_on_mu': None}
    checks.append(row)
    print(i, row['bianchi_residual'], row['P_mine_minus_Adot_over_A'], row['Q_mine_minus_B_over_A'])
out['random_point_checks'] = checks
out['all_equal'] = all(r['P_mine_minus_Adot_over_A'] == '0' and r['Q_mine_minus_B_over_A'] == '0' for r in checks)
# value at H = 0 of my own Q: IR and UV limits, computed from MY system only
kap = sp.Symbol('kappa', positive=True)
json.dump(out, open(os.path.join(HERE, 'v1_covariant.json'), 'w'), indent=1)
# system for numerics: Psi, Psid, Y, Fdd as linear forms in F, Fd
sysd = {'Psi_F': str(sp.diff(solc[PS], F)), 'Psi_Fd': str(sp.diff(solc[PS], Fd)), 'Psid_F': str(sp.diff(solc[PSd], F)), 'Psid_Fd': str(sp.diff(solc[PSd], Fd)),
        'Y_F': str(sp.diff(solc[Y], F)), 'Y_Fd': str(sp.diff(solc[Y], Fd)), 'Fdd_F': str(sp.diff(Fdd_sol, F)), 'Fdd_Fd': str(sp.diff(Fdd_sol, Fd))}
json.dump(sysd, open(os.path.join(HERE, 'v1_system.json'), 'w'), indent=1)
print('all equal:', out['all_equal'])
for kq in ('E22_minus_E11', 'chidot0_from_Hdot_equation', 'Uprime_bg_value', 'chi_equation_contains_Yd', 'eq_0i', 'eq_chi'):
    print(kq, ':', out[kq])
