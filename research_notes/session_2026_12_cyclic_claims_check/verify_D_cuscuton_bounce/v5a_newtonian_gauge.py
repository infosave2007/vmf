#!/usr/bin/env python3
"""V5a: linear perturbations of cuscuton + canonical scalar in the NEWTONIAN gauge, from the covariant equations.

ds^2 = -(1 + 2 eps Phi) dt^2 + a^2 (1 - 2 eps Psi) dx^2,  phi = phi0(t) + eps f,  chi = chi0(t) + eps y,
all perturbations ~ amplitude(t) * cos(k x) (Phi, Psi, f, y). Einstein tensor from the metric by sympy, linearised in eps.
Output: first order system for (Phi, f, fdot), y eliminated; equation for zeta = -Phi - H f/phidot;
comparison with the builder's coefficients A, B (read from the builder json as text, parsed, not executed).
M_Pl = 1, L_chi = -mu^2 sqrt(X) - U, chidot0 > 0.
"""
import json
import random
import pickle
import sympy as sp

t, x, yy, z = sp.symbols('t x y z', real=True)
X4 = [t, x, yy, z]
eps = sp.Symbol('epsilon')
k, mu = sp.symbols('k mu', positive=True)
a = sp.Function('a', positive=True)(t)
p0 = sp.Function('phi0')(t)
c0 = sp.Function('chi0')(t)
Ph = sp.Function('Phi')(t); Ps = sp.Function('Psi')(t); F = sp.Function('f')(t); Y = sp.Function('y')(t)
V = sp.Function('V'); U = sp.Function('U')
cx = sp.cos(k*x)

g = sp.diag(-(1 + 2*eps*Ph*cx), a**2*(1 - 2*eps*Ps*cx), a**2*(1 - 2*eps*Ps*cx), a**2*(1 - 2*eps*Ps*cx))
gi = g.inv()
phi = p0 + eps*F*cx
chi = c0 + eps*Y*cx

def lin(e):
    """coefficient of eps^1"""
    return sp.diff(e, eps).subs(eps, 0)

Gam = [[[sum(gi[l, r]*(sp.diff(g[r, m], X4[n]) + sp.diff(g[r, n], X4[m]) - sp.diff(g[m, n], X4[r])) for r in range(4))/2
         for n in range(4)] for m in range(4)] for l in range(4)]

def ricci_comp(m, n):
    return (sum(sp.diff(Gam[l][m][n], X4[l]) for l in range(4)) - sum(sp.diff(Gam[l][m][l], X4[n]) for l in range(4))
            + sum(Gam[l][l][r]*Gam[r][m][n] for l in range(4) for r in range(4))
            - sum(Gam[l][n][r]*Gam[r][m][l] for l in range(4) for r in range(4)))

comps = [(0, 0), (0, 1), (1, 1), (2, 2)]
Ric = {c: ricci_comp(*c) for c in comps}
Ric[(3, 3)] = Ric[(2, 2)]
Rs = gi[0, 0]*Ric[(0, 0)] + gi[1, 1]*Ric[(1, 1)] + 2*gi[2, 2]*Ric[(2, 2)]      # metric is diagonal
dphi = [sp.diff(phi, c) for c in X4]
dchi = [sp.diff(chi, c) for c in X4]
Xphi = -sum(gi[m, m]*dphi[m]**2 for m in range(4))
Xchi = -sum(gi[m, m]*dchi[m]**2 for m in range(4))
sq = sp.sqrt(Xchi)
P = -mu**2*sq - U(chi)
PX = -mu**2/(2*sq)

def Tcomp(m, n):
    return dphi[m]*dphi[n] + g[m, n]*(Xphi/2 - V(phi)) + 2*PX*dchi[m]*dchi[n] + g[m, n]*P

sqrtg = sp.sqrt(-g.det())
E = {}
for c in comps:
    E[c] = Ric[c] - g[c[0], c[1]]*Rs/2 - Tcomp(*c)
chi_eq = -sp.diff(U(chi), eps)/sp.diff(chi, eps) if False else None
# chi equation: -U'(chi) + 2 nabla_a(P_X nabla^a chi) = 0
Upf = sp.Function('Up'); Vpf = sp.Function('Vp')
va = [gi[m, m]*dchi[m]*PX for m in range(4)]
chi_eq = -Upf(chi) + 2*sum(sp.diff(sqrtg*va[m], X4[m]) for m in range(4))/sqrtg
phi_eq = sum(sp.diff(sqrtg*gi[m, m]*dphi[m], X4[m]) for m in range(4))/sqrtg - Vpf(phi)

# background symbols
H, H1, H2, p, p1, Vpp, Upp_s = sp.symbols('H H1 H2 p p1 Vpp Upp', real=True)
a_s = sp.Symbol('a', positive=True)
cd = (2*H1 + p**2)/mu**2                     # mu^2 chidot = 2 Hdot + phidot^2 (V1)
Fh, Fd, Fdd, Yh, Phh, Phd, Phdd, Psh, Psd, Psdd, Yd = sp.symbols('f fd fdd y Phi Phid Phidd Psi Psid Psidd yd', real=True)

def bg(e):
    e = sp.sympify(e)
    cdp = sp.Symbol('cdp', positive=True)
    rep = [(sp.diff(F, t, 2), Fdd), (sp.diff(F, t), Fd), (sp.diff(Ph, t, 2), Phdd), (sp.diff(Ph, t), Phd),
           (sp.diff(Ps, t, 2), Psdd), (sp.diff(Ps, t), Psd), (sp.diff(Y, t), Yd),
           (sp.diff(a, t, 2), a*(H1 + H**2)), (sp.diff(a, t), a*H),
           (sp.diff(p0, t, 2), p1), (sp.diff(p0, t), p),
           (sp.diff(c0, t, 2), sp.Symbol('cdd')), (sp.diff(c0, t), cdp)]
    for old, new in rep:
        e = e.subs(old, new)
    e = e.subs([(F, Fh), (Y, Yh), (Ph, Phh), (Ps, Psh)])
    e = e.subs(a, a_s)
    e = sp.simplify(e)
    return e

def first_order(e):
    e1 = lin(e)
    e1 = e1.doit()
    return e1

out = {}
L = {}
for c in comps:
    L[c] = first_order(E[c])
Lchi = first_order(chi_eq)
Lphi = first_order(phi_eq)
# derivatives of U', V' at the background point
# derivatives of the potentials at the background point become symbols BEFORE any other substitution
def potsub(e):
    return (e.subs(sp.Derivative(Upf(c0), c0), Upp_s).subs(sp.Derivative(Vpf(p0), p0), Vpp)
             .subs(sp.Derivative(U(c0), c0), 3*mu**2*sp.Symbol('H', real=True)).subs(sp.Derivative(V(p0), p0), sp.Symbol('Vp_bg')))
Lchi = potsub(Lchi); Lphi = potsub(Lphi)
Lchi = bg(Lchi); Lphi = bg(Lphi)
for c in comps:
    L[c] = bg(potsub(L[c])).subs(sp.Symbol('Vp_bg'), -(p1 + 3*H*p))
for nm, e in (('chi', Lchi), ('phi', Lphi)):
    assert not e.has(sp.Subs), (nm, e)

cdp = sp.Symbol('cdp', positive=True)
bgsub = {V(p0): 3*H**2 - p**2/2 - U(c0), Vpf(p0): -(p1 + 3*H*p), Upf(c0): 3*mu**2*H, Upp_s: 3*mu**2*H1/cdp}
def fin(e):
    e = e.subs({V(p0.subs(a, a_s)): 3*H**2 - p**2/2 - U(c0)})
    e = e.subs(V(p0), 3*H**2 - p**2/2 - U(c0)).subs(Vpf(p0), -(p1 + 3*H*p)).subs(Upf(c0), 3*mu**2*H).subs(Upp_s, 3*mu**2*H1/cdp)
    e = e.subs(sp.Symbol('cdd'), (2*H2 + 2*p*p1)/mu**2).subs(cdp, cd)
    return sp.simplify(e)

# strip the cos / sin factor
def amp(e, trig):
    r = sp.simplify(e/trig)
    assert not r.has(x), r
    return r

sx = sp.sin(k*x)
Ett = fin(amp(L[(0, 0)], cx)); Etx = fin(amp(L[(0, 1)], sx)); Exx = fin(amp(L[(1, 1)], cx)); Eyy = fin(amp(L[(2, 2)], cx))
Echi = fin(amp(Lchi, cx)); Ephi = fin(amp(Lphi, cx))
aniso = sp.simplify(Exx - Eyy)
out['E_xx - E_yy (anisotropy constraint)'] = str(sp.factor(aniso))
out['E_tx'] = str(Etx)
out['E_chi'] = str(Echi)
out['E_tt'] = str(Ett)
out['E_phi'] = str(Ephi)

# set Psi = Phi
same = {Psh: Phh, Psd: Phd, Psdd: Phdd}
Ett, Etx, Eyy, Echi, Ephi = [sp.simplify(e.subs(same)) for e in (Ett, Etx, Eyy, Echi, Ephi)]
assert not Echi.has(Yd), 'chi equation contains ydot: not a constraint'
out['chi equation has no time derivative of delta chi'] = True
sol = sp.solve([Etx, Echi], [Phd, Yh], dict=True)[0]
Phd_s = sp.simplify(sol[Phd]); Y_s = sp.simplify(sol[Yh])
out['Phidot ='] = str(sp.factor(Phd_s))
out['delta chi ='] = str(sp.factor(Y_s))
Fdd_s = sp.simplify(sp.solve(Ephi, Fdd)[0].subs(Phd, Phd_s))
out['fddot ='] = str(Fdd_s)
# energy constraint: solve for fd
Ctt = sp.simplify(Ett.subs({Phd: Phd_s, Yh: Y_s}))
fd_s = sp.simplify(sp.solve(Ctt, Fd)[0])
out['constraint solved: fdot ='] = str(sp.factor(fd_s))

# time derivative operator on functions of (a, H, H1, p, p1 ; Phi, f, fd)
H3, p2 = sp.symbols('H3 p2', real=True)
p2_expr = -3*H1*p - 3*H*p1 - Vpp*p
def Dt(e, use_constraint=True):
    d = (sp.diff(e, a_s)*a_s*H + sp.diff(e, H)*H1 + sp.diff(e, H1)*H2 + sp.diff(e, H2)*H3 + sp.diff(e, p)*p1 + sp.diff(e, p1)*p2_expr
         + sp.diff(e, Phh)*Phd_s + sp.diff(e, Fh)*Fd + sp.diff(e, Fd)*Fdd_s)
    return d

# consistency: the constraint is preserved by the evolution
cons_prop = sp.simplify(Dt(Ctt).subs(Fd, fd_s))
out['d/dt(energy constraint) on the constraint surface'] = str(cons_prop)
# the remaining spatial equation E_yy must also hold
Eyy_chk = Eyy.subs(Yd, sp.Symbol('YDOT')).subs(Yh, Y_s).subs(sp.Symbol('YDOT'), Dt(Y_s))
Eyy_chk = Eyy_chk.subs(Phdd, Dt(Phd_s)).subs(Phd, Phd_s).subs(Fd, fd_s)
out['E_yy on solutions'] = str(sp.simplify(Eyy_chk))

zeta = -Phh - H*Fh/p
zd = sp.simplify(Dt(zeta).subs(Fd, fd_s))
inv = sp.solve([sp.Symbol('Z') - zeta, sp.Symbol('Zd') - zd], [Phh, Fh], dict=True)[0]
Z, Zd = sp.symbols('Z Zd')
zdd = Dt(zd).subs(Fd, fd_s)
zdd = sp.simplify(zdd.subs(inv))
c1 = sp.simplify(sp.diff(zdd, Zd)); c0_ = sp.simplify(sp.diff(zdd, Z))
out['zeta equation: zdd = c1 zd + c0 z; depends on'] = sorted(str(s) for s in (c1.free_symbols | c0_.free_symbols))
cs2_mine = sp.simplify(-c0_*a_s**2/k**2)
out['cs2 (own, Newtonian gauge route)'] = str(sp.factor(cs2_mine))
out['friction (own) = -c1'] = str(sp.factor(-c1))

# builder coefficients (text from the builder json, parsed as data)
bj = json.load(open('../D_cuscuton_bounce/d5_quadratic_action.json'))
ns = {'a': a_s, 'H': H, 'H1': H1, 'H2': H2, 'p': p, 'p1': p1, 'k': k}
A_b = sp.sympify(bj['A'], locals=ns); B_b = sp.sympify(bj['B'], locals=ns)
Adot = sp.diff(A_b, a_s)*a_s*H + sp.diff(A_b, H)*H1 + sp.diff(A_b, H1)*H2 + sp.diff(A_b, p)*p1
r1 = sp.simplify(c1 + Adot/A_b)
r0 = sp.simplify(c0_ + B_b/A_b)
assert not (c1.has(t) or c0_.has(t)), 'leftover time dependence'
out['residual c1 + Adot/A (builder A)'] = str(r1)
out['residual c0 + B/A (builder A, B)'] = str(r0)
random.seed(5)
num = []
for _ in range(6):
    sub = {a_s: random.uniform(.5, 2), H: random.uniform(-1, 1), H1: random.uniform(-.3, 1), H2: random.uniform(-1, 1), p: random.uniform(.5, 2),
           p1: random.uniform(-2, 2), k: random.uniform(.1, 5), mu: random.uniform(.5, 2), Vpp: random.uniform(-2, 2)}
    num.append([float((c1 + Adot/A_b).subs(sub)), float((c0_ + B_b/A_b).subs(sub))])
out['numeric residuals at random points [c1 + Adot/A, c0 + B/A]'] = num

# literature formulas (transcribed by me from the fetched source of arXiv:1911.06040, lines 337-358; there chi is the matter scalar)
Yt = p**2/2
kap = k/a_s
A_QY = Yt*(kap**2 + 3*Yt)/(kap**2*H**2 + Yt*(3*H**2 + H1 + Yt))
out['builder A / a^3 - QY script-A'] = str(sp.simplify(A_b/a_s**3 - A_QY))
A2 = Yt*(12*H**2 + 3*H1 + Yt) + 2*H1**2 - H*H2
A0 = Yt**2*(15*H**2 + H1 - Yt) - Yt*(12*H**2*H1 - 2*H1**2 + 3*H*H2)
B2 = Yt*(6*H**2 + H1 + Yt)
B0 = 3*Yt**2*(3*H**2 + H1 + Yt)
cs2_QY = (H**2*kap**4 + A2*kap**2 + A0)/(H**2*kap**4 + B2*kap**2 + B0)
free = {p1: -3*H*p}
out['own cs2 - QY cs2 for V = 0 (p1 = -3 H p)'] = str(sp.simplify(cs2_mine.subs(free) - cs2_QY))
A2_plus = A2 + 2*H*H2
A0_b = Yt**2*(15*H**2 - Yt + H1) - Yt*(12*H**2*H1 - 2*H1**2 + 3*H*H2)
out['own cs2 - (QY with +H Hddot in A2) for V = 0'] = str(sp.simplify(cs2_mine.subs(free) - (H**2*kap**4 + A2_plus*kap**2 + A0)/(H**2*kap**4 + B2*kap**2 + B0)) == 0)
out['cs2 UV limit, H != 0'] = str(sp.limit(cs2_mine, k, sp.oo))
out['cs2 UV limit at H = 0'] = str(sp.simplify(sp.limit(cs2_mine.subs(H, 0), k, sp.oo)))
out['cs2 IR limit at H = 0'] = str(sp.simplify(cs2_mine.subs(H, 0).subs(k, 0)))
out['cs2 IR limit general'] = str(sp.factor(sp.simplify(cs2_mine.subs(k, 0))))
out['cs2 IR limit, free scalar, H^2 and Hdot and H Hddot << p^2'] = str(sp.simplify(cs2_mine.subs(free).subs(k, 0).subs({H: 0, H1: 0, H2: 0})))
pickle.dump({'Phd': Phd_s, 'Y': Y_s, 'Fdd': Fdd_s, 'fd': fd_s, 'c1': c1, 'c0': c0_, 'cs2': cs2_mine, 'Ctt': Ctt, 'zd': zd}, open('v5a_system.pkl', 'wb'))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
