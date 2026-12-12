# Side check (not the M1 verdict): vector equation of arXiv 2508.00686 (eq:cov_VF_eqs, Supplemental Material)
#   E^mu[W] = 3 W^2 W^mu + W_a G^{mu a} + 2 W^mu div W - 2 W_a nabla^mu W^a = 0
# on ds^2 = -f dv^2 + 2 dv dr + r^2 dOmega^2 with W = w(r) dv, profiles eq:VFprofiles, metric eq:metric_sing.
import json, sympy as sp
v, r, th, ph = sp.symbols('v r theta phi')
M, qa, qb, l = sp.symbols('M q_a q_b ell', positive=True)
X = [v, r, th, ph]
def run(f, w):
    g = sp.Matrix([[-f, 1, 0, 0], [1, 0, 0, 0], [0, 0, r**2, 0], [0, 0, 0, r**2*sp.sin(th)**2]])
    gi = g.inv()
    Gam = [[[sum(gi[a, d]*(sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(4))/2
             for c in range(4)] for b in range(4)] for a in range(4)]
    def Riem(a, b, c, d):
        return sp.diff(Gam[a][b][d], X[c]) - sp.diff(Gam[a][b][c], X[d]) + sum(Gam[a][c][e]*Gam[e][b][d] - Gam[a][d][e]*Gam[e][b][c] for e in range(4))
    Ric = sp.Matrix(4, 4, lambda b, d: sp.simplify(sum(Riem(a, b, a, d) for a in range(4))))
    R = sp.simplify(sum(gi[a, b]*Ric[a, b] for a in range(4) for b in range(4)))
    G = (Ric - g*R/2)
    Gup = sp.simplify(gi*G*gi)
    Wl = [w, 0, 0, 0]
    Wu = [sum(gi[a, b]*Wl[b] for b in range(4)) for a in range(4)]
    W2 = sp.simplify(sum(Wl[a]*Wu[a] for a in range(4)))
    dW = [[sp.diff(Wu[a], X[b]) + sum(Gam[a][b][c]*Wu[c] for c in range(4)) for b in range(4)] for a in range(4)]  # nabla_b W^a
    div = sp.simplify(sum(dW[a][a] for a in range(4)))
    E = [sp.simplify(3*W2*Wu[m] + sum(Wl[a]*Gup[m, a] for a in range(4)) + 2*Wu[m]*div
                     - 2*sum(Wl[a]*sum(gi[m, b]*dW[a][b] for b in range(4)) for a in range(4))) for m in range(4)]
    return W2, div, E, Wu, G
f = 1 - (8*M*r**3 + l**2*(qa**2 - qb**2))/(4*r*(r**3 + (qa - qb)*l**2))
a = (r - r*f - qa/2)/(2*r**2); b = (r - r*f - qb/2)/(2*r**2)
out = {}
for name, w in (('A', a), ('B', b)):
    W2, div, E, Wu, G = run(f, w)
    out[name] = {'norm': str(W2), 'vector_equation_components': [str(sp.simplify(e)) for e in E], 'W^mu': [str(sp.simplify(x)) for x in Wu]}
# regular case q_b = -q_a: components of A^mu and its size
fr = sp.simplify(f.subs(qb, -qa)); ar = sp.simplify(a.subs(qb, -qa))
out['regular_case'] = {'f': str(sp.simplify(fr)), 'a': str(sp.factor(ar)),
   'a_near_0': str(sp.series(ar, r, 0, 2)), 'a_far': str(sp.series(ar, r, sp.oo, 4))}
# a mass term  -(mu^2/2) W^2 in the bracket adds  c*mu^2 W^mu to the vector equation; W^mu = (0, w, 0, 0) is not zero
# ratio of the added term to a typical surviving term of the equation, 2 W^r div W, with normalisation ell^2 L[W] - mu^2 W^2 ... (see report)
_, div, _, Wu, _ = run(fr, ar)
out['regular_case']['divA'] = str(sp.factor(sp.simplify(div)))
print(json.dumps(out, indent=1))
