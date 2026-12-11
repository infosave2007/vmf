#!/usr/bin/env python3
"""Verifier step 4: does the scalar-tensor (Horndeski) realisation of the tower even HAVE the closed-FLRW equation
h(H^2 + k/a^2) = rho/6 (16 pi G = 1)?  Own minisuperspace reduction of the covariant Horndeski Lagrangian
(L2 = G2, L3 = -G3 box phi, L4 = G4 R + G4X[(box phi)^2 - phi_mn^2], L5 = G5 G^mn phi_mn - (1/6) G5X[...]) on
ds^2 = -N^2 dt^2 + a^2 (dchi^2 + S_k^2 dOmega^2), phi = phi(t), with the tower functions for h = z^n, z = 2X:
G4 = h', G2 = 4 z^2 h'' - 6 z h' + 6 h, G3 = -4 z h'' + 2 h', dG5/dz = -2 h''/z   (round-3 functions; sign of the odd terms
(G3, G5) fixed by requiring the flat branch phidot = +H).
Questions: (1) flat: constraint = 6 H^(2n)?  (2) k != 0: is there a real homogeneous scalar branch, and what is the constraint?
"""
import json
import sympy as sp
t, ch, th, ph = sp.symbols('t chi theta phi_a', real=True)
kq = sp.Symbol('q', positive=True)
res = {}
def reduce_L(n, Sk, sigma):
    N = sp.Function('N', positive=True)(t); a = sp.Function('a', positive=True)(t); f = sp.Function('f')(t)
    X4 = [t, ch, th, ph]
    g = sp.diag(-N**2, a**2, a**2*Sk**2, a**2*Sk**2*sp.sin(th)**2); gi = g.inv()
    Gam = [[[sum(gi[i, l]*(sp.diff(g[l, j], X4[m]) + sp.diff(g[l, m], X4[j]) - sp.diff(g[j, m], X4[l])) for l in range(4))/2
             for m in range(4)] for j in range(4)] for i in range(4)]
    def Rm(i, j, m, n_):
        return (sp.diff(Gam[i][j][n_], X4[m]) - sp.diff(Gam[i][j][m], X4[n_]) + sum(Gam[i][m][e]*Gam[e][j][n_] - Gam[i][n_][e]*Gam[e][j][m] for e in range(4)))
    Ric = sp.Matrix(4, 4, lambda j, n_: sp.simplify(sum(Rm(i, j, i, n_) for i in range(4))))
    Rs = sp.simplify(sum(gi[i, i]*Ric[i, i] for i in range(4)))
    Gmn = (Ric - g*Rs/2).applyfunc(sp.simplify)
    dphi = [sp.diff(f, t), 0, 0, 0]
    P = sp.Matrix(4, 4, lambda m, n_: sp.simplify(sp.diff(f, X4[m], X4[n_]) - sum(Gam[l][m][n_]*dphi[l] for l in range(4))))
    Pm = (gi*P).applyfunc(sp.simplify)       # phi^mu_nu
    box = sp.simplify(Pm.trace()); P2 = sp.simplify((Pm*Pm).trace()); P3 = sp.simplify((Pm*Pm*Pm).trace())
    GP = sp.simplify(sum(gi[i, i]*gi[j, j]*Gmn[i, j]*P[i, j] for i in range(4) for j in range(4)))
    z = sp.diff(f, t)**2/N**2
    zz = sp.Symbol('z', positive=True)
    h = zz**n
    G4 = sp.diff(h, zz); G2 = 4*zz**2*sp.diff(h, zz, 2) - 6*zz*sp.diff(h, zz) + 6*h; G3 = -4*zz*sp.diff(h, zz, 2) + 2*sp.diff(h, zz)
    G5p = -2*sp.diff(h, zz, 2)/zz; G5 = sp.integrate(G5p, zz)
    G4X = 2*sp.diff(G4, zz); G5X = 2*G5p
    L = (G2 - sigma*G3*box + G4*Rs + G4X*(box**2 - P2) + sigma*(G5*GP - sp.Rational(1, 6)*G5X*(box**3 - 3*box*P2 + 2*P3)))
    L = L.subs(zz, z)
    Lred = sp.simplify(N*a**3*L)      # sqrt(-g) without the angular factor
    assert not Lred.has(ch) and not Lred.has(th), 'not homogeneous'
    def EL(q):
        e = sp.diff(Lred, q) - sp.diff(sp.diff(Lred, sp.diff(q, t)), t) + sp.diff(sp.diff(Lred, sp.diff(q, t, 2)), t, 2)
        return e
    return N, a, f, EL(N), EL(f), EL(a), Lred

Hs, ks, ys = sp.symbols('H k y', real=True)
for n in (1, 2, 3):
    out = {}
    for lab, Sk, kk in (('k=0', ch, 0), ('k>0', sp.sin(kq*ch)/kq, kq**2), ('k<0', sp.sinh(kq*ch)/kq, -kq**2)):
        for sigma in (1, -1):
            N, a, f, EN, Ef, Ea, Lred = reduce_L(n, Sk, sigma)
            # gauge N = 1; put fdot = y(t) and study: (i) constraint as function of (H, y, k/a^2); (ii) scalar equation
            y = sp.Function('y')(t)
            def gauge(e):
                e = e.doit().subs(N, 1).doit()
                e = e.subs(sp.Derivative(f, (t, 3)), sp.diff(y, t, 2)).subs(sp.Derivative(f, (t, 2)), sp.diff(y, t)).subs(sp.Derivative(f, t), y)
                return sp.simplify(e)
            ENg = gauge(EN); Efg = gauge(Ef)
            adot = sp.Derivative(a, t)
            Hsym = sp.Symbol('H', real=True); Ksym = sp.Symbol('kappa', real=True)   # kappa = k/a^2
            con = sp.factor(sp.simplify((ENg/a**3).subs(adot, Hsym*a).subs(kq**2, Ksym*a**2 if kk != 0 else kq**2)))
            if lab == 'k<0':
                con = sp.factor(sp.simplify((ENg/a**3).subs(adot, Hsym*a).subs(kq**2, -Ksym*a**2)))
            # scalar equation is a total derivative d/dt(a^3 J): J from dLred/d(fdot) (shift symmetry)
            J = sp.diff(Lred, sp.diff(f, t)) - sp.diff(sp.diff(Lred, sp.diff(f, t, 2)), t)
            Jg = gauge(J)
            Jred = sp.factor(sp.simplify((Jg/a**3).subs(sp.Derivative(a, (t, 2)), sp.Symbol('addot')).subs(adot, Hsym*a).subs(kq**2, (Ksym if lab != 'k<0' else -Ksym)*a**2)))
            out[f'{lab}, sigma={sigma}'] = {'constraint E_N/a^3 (N=1; y = phidot, kappa = k/a^2)': str(con), 'scalar current J/a^3': str(Jred)}
            print(n, lab, sigma, '\n   E_N/a^3 =', con, '\n   J/a^3 =', Jred, flush=True)
    res[f'n={n}'] = out
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)

# ---- pattern check on the branch phidot = H (sigma = +1), k > 0 and k < 0, n = 1..5:  E_N/a^3 = 6 H^(2n-2) (H^2 + n kappa) ?
pat = {}
Hsym = sp.Symbol('H', real=True); Ksym = sp.Symbol('kappa', real=True)
for n in (1, 2, 3, 4, 5):
    for lab, Sk, sgn in (('k>0', sp.sin(kq*ch)/kq, 1), ('k<0', sp.sinh(kq*ch)/kq, -1)):
        N, a, f, EN, Ef, Ea, Lred = reduce_L(n, Sk, 1)
        y = sp.Function('y')(t)
        def gauge(e):
            e = e.doit().subs(N, 1).doit()
            e = e.subs(sp.Derivative(f, (t, 3)), sp.diff(y, t, 2)).subs(sp.Derivative(f, (t, 2)), sp.diff(y, t)).subs(sp.Derivative(f, t), y)
            return e
        con = sp.simplify((gauge(EN)/a**3).subs(sp.Derivative(a, t), Hsym*a).subs(kq**2, sgn*Ksym*a**2))
        J = sp.diff(Lred, sp.diff(f, t)) - sp.diff(sp.diff(Lred, sp.diff(f, t, 2)), t)
        Jr = sp.simplify((gauge(J)/a**3).subs(sp.Derivative(a, (t, 2)), sp.Symbol('addot')).subs(sp.Derivative(a, t), Hsym*a).subs(kq**2, sgn*Ksym*a**2))
        r1 = sp.simplify(con.subs(y, Hsym) - 6*Hsym**(2*n-2)*(Hsym**2 + n*Ksym))
        r2 = sp.simplify(Jr.subs(y, Hsym))
        r3 = sp.simplify(con.subs(y, Hsym) - 6*(Hsym**2 + Ksym)**n)
        pat[f'n={n}, {lab}'] = {'E_N(y=H)/a^3 - 6 H^(2n-2)(H^2 + n kappa)': str(r1), 'J(y=H)': str(r2), 'E_N(y=H)/a^3 - 6 (H^2+kappa)^n [tower]': str(sp.factor(r3))}
        print(n, lab, pat[f'n={n}, {lab}'], flush=True)
res['branch_phidot=H'] = pat
res['reading'] = ("scalar-tensor realisation, homogeneous branch phidot = H: constraint is h(H^2) + (k/a^2) h'(H^2) = 8 pi G rho/3, i.e. only the "
                  "first-order Taylor term of the tower equation h(H^2 + k/a^2) in k. For GH: H^2/(1-H^2) + kappa/(1-H^2)^2 = x (ell = 1) -> "
                  "H = 0 only at kappa = x (the GR turnaround); for a -> 0 with radiation H^2 -> 1: NO closed bounce in this realisation.")
# GH: explicit solution and absence of a bounce
xx, kap, s_ = sp.symbols('x kappa s', positive=True)
sol = sp.solve(sp.Eq(s_/(1-s_) + kap/(1-s_)**2, xx), s_)
res['GH_scalar_tensor_closed: ell^2 H^2 roots'] = [str(sp.simplify(v)) for v in sol]
import numpy as np
xr = 100.0; kk = 1.0
aa = np.geomspace(1e-3, 9.99, 2000); x = xr/aa**4; ka = kk/aa**2
sm = ((2*x+1) - np.sqrt(1 + 4*ka*(1+x)))/(2*(1+x))
res['GH_scalar_tensor_closed numeric (x_r = 100, k = 1)'] = {'min ell^2 H^2 for a < a_turn = 10': float(sm.min()), 'ell^2 H^2 at a = 1e-3': float(sm[0]),
                                                           'tower value at a = 1 (x/(1+x) - k/a^2)': 100/101 - 1.0}
print(res['GH_scalar_tensor_closed: ell^2 H^2 roots'], res['GH_scalar_tensor_closed numeric (x_r = 100, k = 1)'])
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)
