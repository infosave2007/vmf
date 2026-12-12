"""Tensor helper for task M. Own code. Conventions: signature (-+++), R^a_{bcd} = d_c Gamma^a_{db} - ...,
R_{bd} = R^a_{bad}, G = Ric - g R/2.  Action density: sqrt(-g) [ R + ell^2 ( L[A] - kappa L[B] ) ],
L[W] = 4 G^{mu nu} W_mu W_nu + 8 W^2 div W + 6 (W^2)^2   (arXiv 2508.00686 eq. (3)-(4), read from TeX)."""
import sympy as sp


class Geo:
    def __init__(self, coords, g, simp=sp.simplify):
        self.x = list(coords)
        self.n = n = len(self.x)
        self.g = sp.Matrix(g)
        self.simp = simp
        self.gi = self.g.inv().applyfunc(simp)
        x, gi, gg = self.x, self.gi, self.g
        self.Gam = [[[simp(sum(gi[a, d] * (sp.diff(gg[d, b], x[c]) + sp.diff(gg[d, c], x[b]) - sp.diff(gg[b, c], x[d]))
                               for d in range(n)) / 2) for c in range(n)] for b in range(n)] for a in range(n)]
        G = self.Gam
        # Riemann R^a_{bcd}
        self.Riem = [[[[0] * n for _ in range(n)] for _ in range(n)] for _ in range(n)]
        for a in range(n):
            for b in range(n):
                for c in range(n):
                    for d in range(c + 1, n):
                        v = sp.diff(G[a][d][b], x[c]) - sp.diff(G[a][c][b], x[d]) + sum(
                            G[a][c][e] * G[e][d][b] - G[a][d][e] * G[e][c][b] for e in range(n))
                        v = simp(v)
                        self.Riem[a][b][c][d] = v
                        self.Riem[a][b][d][c] = -v
        self.Ric = sp.Matrix(n, n, lambda b, d: simp(sum(self.Riem[a][b][a][d] for a in range(n))))
        self.R = simp(sum(gi[b, d] * self.Ric[b, d] for b in range(n) for d in range(n)))
        self.Gdn = (self.Ric - self.g * self.R / 2).applyfunc(simp)
        self.Gup = (gi * self.Gdn * gi).applyfunc(simp)
        self.detg = simp(self.g.det())

    # covariant derivative of a covector: (nabla_a W_b)
    def dcov(self, W):
        n, x, G = self.n, self.x, self.Gam
        return sp.Matrix(n, n, lambda a, b: sp.diff(W[b], x[a]) - sum(G[c][a][b] * W[c] for c in range(n)))

    # covariant derivative of a (0,2) tensor: result[c][a][b] = nabla_c T_ab
    def dcov2(self, T):
        n, x, G = self.n, self.x, self.Gam
        return [[[sp.diff(T[a, b], x[c]) - sum(G[e][c][a] * T[e, b] + G[e][c][b] * T[a, e] for e in range(n))
                  for b in range(n)] for a in range(n)] for c in range(n)]

    def up(self, W):
        return [sum(self.gi[a, b] * W[b] for b in range(self.n)) for a in range(self.n)]

    def sq(self, W):
        Wu = self.up(W)
        return sum(Wu[a] * W[a] for a in range(self.n))

    def div(self, W):
        D = self.dcov(W)
        return sum(self.gi[a, b] * D[a, b] for a in range(self.n) for b in range(self.n))

    def LW(self, W):
        """L[W] scalar."""
        n = self.n
        W2 = self.sq(W)
        return 4 * sum(self.Gup[a, b] * W[a] * W[b] for a in range(n) for b in range(n)) + 8 * W2 * self.div(W) + 6 * W2 ** 2

    def vec_eq(self, W):
        """E^mu = 3 W^2 W^mu + W_a G^{mu a} + 2 W^mu div W - 2 W_a nabla^mu W^a  (own variation of L[W]/8; equals SM.4)."""
        n = self.n
        Wu = self.up(W)
        W2 = self.sq(W)
        D = self.dcov(W)  # D[a,b] = nabla_a W_b
        dv = self.div(W)
        out = []
        for m in range(n):
            t = 3 * W2 * Wu[m] + sum(self.Gup[m, a] * W[a] for a in range(n)) + 2 * Wu[m] * dv
            t -= 2 * sum(self.gi[m, c] * D[c, a] * Wu[a] for a in range(n) for c in range(n))
            out.append(t)
        return out

    def Tcal(self, W):
        """Paper's calT_{mu nu}[W], typed from TeX of 2508.00686 (Supplemental Material). Used as a cross-check only."""
        n, gi, g = self.n, self.gi, self.g
        Wu = self.up(W)
        W2 = self.sq(W)
        D = self.dcov(W)            # D[a,b] = nabla_a W_b
        DD = self.dcov2(D)          # DD[c][a][b] = nabla_c nabla_a W_b
        R, Ric = self.R, self.Ric
        rng = range(n)
        # helpers with raised indices
        Du = lambda a, b: sum(gi[a, c] * D[c, b] for c in rng)          # nabla^a W_b
        Dud = lambda a, b: sum(gi[b, c] * D[a, c] for c in rng)         # nabla_a W^b
        Duu = lambda a, b: sum(gi[a, c] * gi[b, d] * D[c, d] for c in rng for d in rng)  # nabla^a W^b
        dv = sum(gi[a, b] * D[a, b] for a in rng for b in rng)
        box = [sum(gi[a, b] * DD[a][b][m] for a in rng for b in rng) for m in rng]      # box W_m
        graddiv = [sum(gi[a, b] * DD[m][a][b] for a in rng for b in rng) for m in rng]   # nabla_m nabla_a W^a
        # Riemann all down
        Rd = lambda a, b, c, d: sum(g[a, e] * self.Riem[e][b][c][d] for e in rng)
        # bracket
        br = (-4 * sum(Wu[a] * Wu[b] * Ric[a, b] for a in rng for b in rng)
              + 8 * sum(Wu[a] * Wu[b] * D[b, a] for a in rng for b in rng)
              + 2 * dv * dv
              + 4 * sum(Wu[a] * gi[b, c] * DD[b][a][c] for a in rng for b in rng for c in rng)   # W^a nabla_b nabla_a W^b
              - 4 * sum(Wu[a] * box[a] for a in rng)
              + 2 * sum(D[a, b] * Duu(b, a) for a in rng for b in rng)
              - 4 * sum(D[b, a] * Duu(b, a) for a in rng for b in rng)
              - 3 * W2 * W2 + R * W2)
        T = sp.zeros(n, n)
        for m in rng:
            for v in rng:
                t = -g[m, v] * br
                t += -2 * sum(Wu[a] * Ric[m, a] for a in rng) * W[v] + 2 * W2 * Ric[m, v] - 2 * sum(Wu[a] * Ric[v, a] for a in rng) * W[m]
                t += -4 * sum(Wu[a] * Wu[b] * Rd(m, a, v, b) for a in rng for b in rng)
                t += -8 * W[m] * W[v] * dv
                t += -2 * W[v] * box[m] + 8 * sum(Wu[a] * D[m, a] for a in rng) * W[v] + 2 * W[v] * graddiv[m] - 2 * W[m] * box[v]
                t += -4 * sum(Du(a, m) * D[a, v] for a in rng) + 2 * sum(D[m, a] * Du(a, v) for a in rng) + 2 * dv * D[m, v]
                t += 2 * sum(Wu[a] * DD[m][a][v] for a in rng)
                t += 8 * sum(Wu[a] * D[v, a] for a in rng) * W[m] + 2 * sum(Du(a, m) * D[v, a] for a in rng)
                t += -4 * sum(Dud(m, a) * D[v, a] for a in rng) + 2 * dv * D[v, m] + 2 * W[m] * graddiv[v]
                t += 2 * sum(Wu[a] * DD[v][a][m] for a in rng) - 4 * sum(Wu[a] * DD[v][m][a] for a in rng)
                t += -12 * W2 * W[m] * W[v] + 2 * R * W[m] * W[v]
                T[m, v] = t
        return T
