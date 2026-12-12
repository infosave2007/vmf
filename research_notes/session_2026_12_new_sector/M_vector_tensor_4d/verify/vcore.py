"""Independent tensor code for the verification of task M.

Written from scratch (no import of the builder's m_core.py).
Conventions: signature (-+++), Riemann R^a_{bcd} = d_c G^a_{db} - d_d G^a_{cb} + G^a_{ce} G^e_{db} - G^a_{de} G^e_{cb},
Ricci R_{bd} = R^a_{bad}.

Action checked (arXiv 2508.00686, eq. (3)-(4), units G = c = 1, overall 1/16pi dropped):
    Lag = R + ell^2 ( L[A] - kappa L[B] ),
    L[W] = 4 G^{mu nu} W_mu W_nu + 8 W^2 nabla.W + 6 (W^2)^2 .
"""
import sympy as sp


class Geo:
    def __init__(self, g, x, simp=None):
        self.x = list(x)
        self.n = len(self.x)
        self.simp = simp if simp is not None else (lambda e: e)
        self.g = sp.Matrix(g)
        self.gi = self.g.inv().applyfunc(self.simp)
        self._christoffel()
        self._ricci()

    def _christoffel(self):
        n, x, g, gi, s = self.n, self.x, self.g, self.gi, self.simp
        dg = [[[sp.diff(g[a, b], x[c]) for c in range(n)] for b in range(n)] for a in range(n)]
        self.Gam = [[[s(sum(gi[a, d] * (dg[d][b][c] + dg[d][c][b] - dg[b][c][d]) for d in range(n)) / 2)
                      for c in range(n)] for b in range(n)] for a in range(n)]

    def _ricci(self):
        n, x, G, s = self.n, self.x, self.Gam, self.simp
        Ric = sp.zeros(n, n)
        for b in range(n):
            for d in range(b, n):
                e = 0
                for a in range(n):
                    e += sp.diff(G[a][d][b], x[a]) - sp.diff(G[a][a][b], x[d])
                    for c in range(n):
                        e += G[a][a][c] * G[c][d][b] - G[a][d][c] * G[c][a][b]
                Ric[b, d] = Ric[d, b] = s(e)
        self.Ric = Ric
        self.R = s(sum(self.gi[a, b] * Ric[a, b] for a in range(n) for b in range(n)))
        self.Gdn = (Ric - self.R * self.g / 2).applyfunc(s)          # G_{mu nu}
        self.Gup = (self.gi * self.Gdn * self.gi).applyfunc(s)       # G^{mu nu}

    # covariant derivative of a covector: (nabla_a W_b)
    def dW(self, W):
        n, x, G = self.n, self.x, self.Gam
        return sp.Matrix(n, n, lambda a, b: sp.diff(W[b], x[a]) - sum(G[c][a][b] * W[c] for c in range(n)))

    def up(self, W):
        return [sum(self.gi[a, b] * W[b] for b in range(self.n)) for a in range(self.n)]

    def sq(self, W):
        Wu = self.up(W)
        return sum(Wu[a] * W[a] for a in range(self.n))

    def div(self, W):
        D = self.dW(W)
        return sum(self.gi[a, b] * D[a, b] for a in range(self.n) for b in range(self.n))

    def LW(self, W):
        """L[W] = 4 G^{mn} W_m W_n + 8 W^2 div W + 6 W^4"""
        n = self.n
        w2 = self.sq(W)
        return (4 * sum(self.Gup[a, b] * W[a] * W[b] for a in range(n) for b in range(n))
                + 8 * w2 * self.div(W) + 6 * w2 ** 2)

    def vec_eq(self, W):
        """E^mu = 3 W^2 W^mu + W_a G^{mu a} + 2 W^mu div W - 2 W_a nabla^mu W^a  (my own variation of L[W]/8;
        coincides with SM.4 of the paper)."""
        n = self.n
        Wu = self.up(W)
        w2 = self.sq(W)
        D = self.dW(W)       # D[a,b] = nabla_a W_b
        dv = sum(self.gi[a, b] * D[a, b] for a in range(n) for b in range(n))
        out = []
        for m in range(n):
            t = 3 * w2 * Wu[m] + sum(self.Gup[m, a] * W[a] for a in range(n)) + 2 * Wu[m] * dv
            # - 2 W^a nabla^mu W_a = -2 g^{mu c} W^a D[c,a]
            t += -2 * sum(self.gi[m, c] * Wu[a] * D[c, a] for c in range(n) for a in range(n))
            out.append(self.simp(t))
        return out

    def sqrtdet_abs(self):
        return sp.sqrt(-self.g.det())


def trunc1(e, eps):
    """keep terms up to first order in eps"""
    e0 = e.subs(eps, 0)
    e1 = sp.diff(e, eps).subs(eps, 0)
    return e0 + eps * e1


class GeoLin:
    """Geometry of g0 + eps*h kept consistently to first order in eps.
    Used to obtain the metric field equations by a direct first variation of the covariant
    Lagrangian density (no symmetry reduction of the perturbation: h is a generic function of all coordinates
    placed in one chosen component)."""

    def __init__(self, g0, g0inv, h, x, eps):
        self.x = list(x)
        n = self.n = len(self.x)
        self.eps = eps
        t = lambda e: trunc1(sp.expand(e), eps)
        self.t = t
        self.g = sp.Matrix(g0) + eps * sp.Matrix(h)
        gi0 = sp.Matrix(g0inv)
        self.gi = gi0 - eps * gi0 * sp.Matrix(h) * gi0
        x = self.x
        g, gi = self.g, self.gi
        dg = [[[sp.diff(g[a, b], x[c]) for c in range(n)] for b in range(n)] for a in range(n)]
        self.Gam = [[[t(sum(gi[a, d] * (dg[d][b][c] + dg[d][c][b] - dg[b][c][d]) for d in range(n)) / 2)
                      for c in range(n)] for b in range(n)] for a in range(n)]
        G = self.Gam
        Ric = sp.zeros(n, n)
        for b in range(n):
            for d in range(b, n):
                e = 0
                for a in range(n):
                    e += sp.diff(G[a][d][b], x[a]) - sp.diff(G[a][a][b], x[d])
                    for c in range(n):
                        e += G[a][a][c] * G[c][d][b] - G[a][d][c] * G[c][a][b]
                Ric[b, d] = Ric[d, b] = t(e)
        self.Ric = Ric
        self.R = t(sum(gi[a, b] * Ric[a, b] for a in range(n) for b in range(n)))
        self.Gdn = (Ric - self.R * g / 2).applyfunc(t)
        self.Gup = (gi * self.Gdn * gi).applyfunc(t)
        # sqrt(-det) to first order: sqrt(-det g0) * (1 + eps/2 tr(g0inv h))
        self.sq_rel = 1 + eps * sum(gi0[a, b] * h[a, b] for a in range(n) for b in range(n)) / 2

    def dW(self, W):
        n, x, G = self.n, self.x, self.Gam
        return sp.Matrix(n, n, lambda a, b: sp.diff(W[b], x[a]) - sum(G[c][a][b] * W[c] for c in range(n)))

    def LW(self, W):
        n, t = self.n, self.t
        Wu = [t(sum(self.gi[a, b] * W[b] for b in range(n))) for a in range(n)]
        w2 = t(sum(Wu[a] * W[a] for a in range(n)))
        D = self.dW(W)
        dv = t(sum(self.gi[a, b] * D[a, b] for a in range(n) for b in range(n)))
        return t(4 * sum(self.Gup[a, b] * W[a] * W[b] for a in range(n) for b in range(n))
                 + 8 * w2 * dv + 6 * w2 ** 2)


def euler_lagrange_linear(L1, phi, x):
    """L1 is linear in the generic function phi(x) and its derivatives up to 2nd order.
    Returns  sum_k (-1)^|k| d_k ( dL1 / d(d_k phi) )."""
    n = len(x)
    dummies = {}
    L = L1
    # second derivatives first (otherwise the substitution of first derivatives would destroy them)
    for a in range(n):
        for b in range(a, n):
            d2 = sp.diff(phi, x[a], x[b])
            s = sp.Dummy('p_%d%d' % (a, b))
            dummies[(a, b)] = s
            L = L.subs(d2, s)
    for a in range(n):
        d1 = sp.diff(phi, x[a])
        s = sp.Dummy('p_%d' % a)
        dummies[(a,)] = s
        L = L.subs(d1, s)
    s0 = sp.Dummy('p')
    L = L.subs(phi, s0)
    # nothing of phi may be left (no third derivatives, no missed objects)
    assert not L.has(phi.func), 'unsubstituted perturbation left in L1'
    res = sp.diff(L, s0)
    for a in range(n):
        res += -sp.diff(sp.diff(L, dummies[(a,)]), x[a])
    for a in range(n):
        for b in range(a, n):
            res += sp.diff(sp.diff(L, dummies[(a, b)]), x[a], x[b])
    # L is linear in the dummies, so the coefficients do not contain them
    for s in list(dummies.values()) + [s0]:
        assert not res.has(s), 'L1 is not linear in the perturbation'
    return res
