#!/usr/bin/env python3
"""Verifier's own generic RMF code (no repo imports, no checker imports).

Route: the mean-field energy density is written down directly from the Lagrangian,
and the field values are found as the stationary point of that functional, with the
gradient taken by complex-step differentiation.  No hand-derived field equations
are used, so this is independent of the repo's solve_zero_t_state residuals.

Model class (covers NVG-Bridge8 and the FSU family):
  M* = gW*W - Phi                      (FSU family: W frozen at W0, gW*W0 = M_N)
  U_W = lamW/4 (W^2-W0^2)^2
  U_ch = c2/2 Phi^2 + c3 Phi^3 + c4 Phi^4 + c6 Phi^6
  vector: 1/2 mv2(W) V^2 + zeta/24 gv^4 V^4,  mv2 = q^2 W^2
  rho:    1/2 mr^2 b^2 + Lv gv^2 gr^2 V^2 b^2, nucleon coupling gr/2 tau3
"""
import math
import cmath
import numpy as np
from scipy.optimize import root, brentq

HC = 197.3269804
PI2 = math.pi ** 2


def _sqrt(z):
    return cmath.sqrt(z) if isinstance(z, complex) else math.sqrt(z)


def _log(z):
    return cmath.log(z) if isinstance(z, complex) else math.log(z)


def eps_kin(k, M):
    """(1/pi^2) int_0^k q^2 sqrt(q^2+M^2) dq  (one nucleon species, spin 2)."""
    if k == 0.0:
        return 0.0 * M
    E = _sqrt(k * k + M * M)
    return (k * E * (2 * k * k + M * M) - M ** 4 * _log((k + E) / M)) / (8 * PI2)


class Model:
    def __init__(self, *, MN, W0, lamW, gW, q, c2, c3, c4, c6, gv, zeta, gr, mr, Lv, freezeW=False, name=""):
        self.__dict__.update(locals())
        del self.__dict__["self"]

    @classmethod
    def nvg(cls, fp, freezeW=False):
        MN, W0 = fp["M_N_MeV"], fp["W0_MeV"]
        return cls(MN=MN, W0=W0, lamW=fp["lam_W"], gW=MN / W0, q=fp["m_omega_MeV"] / W0,
                   c2=fp["c2_MeV2"], c3=fp["b3"] * MN / 3.0, c4=fp["b4"] / 4.0, c6=fp["b6_MeV_minus2"] / 6.0,
                   gv=fp["g_omega"], zeta=fp["zeta_RMF"], gr=fp["g_rho"], mr=fp["m_rho_MeV"], Lv=fp["Lambda_v"],
                   freezeW=freezeW, name="NVG")

    @classmethod
    def fsu(cls, d, name=""):
        MN = 939.0
        W0 = 1.0
        return cls(MN=MN, W0=W0, lamW=0.0, gW=MN, q=d["m_v"], c2=d["m_s"] ** 2 / d["g_s2"], c3=d["kappa"] / 6.0,
                   c4=d["lam"] / 24.0, c6=0.0, gv=math.sqrt(d["g_v2"]), zeta=d["zeta"], gr=math.sqrt(d["g_rho2"]),
                   mr=d["m_rho"], Lv=d["Lambda_v"], freezeW=True, name=name)

    # ---- energy functional ----
    def Uch(self, P):
        return 0.5 * self.c2 * P ** 2 + self.c3 * P ** 3 + self.c4 * P ** 4 + self.c6 * P ** 6

    def energy(self, W, P, V, b, n_p, n_n):
        M = self.gW * W - P
        kp = (3 * PI2 * n_p) ** (1 / 3) if complex(n_p).real > 0 else 0.0
        kn = (3 * PI2 * n_n) ** (1 / 3) if complex(n_n).real > 0 else 0.0
        nB, n3 = n_p + n_n, n_p - n_n
        UW = 0.25 * self.lamW * (W * W - self.W0 ** 2) ** 2
        e = eps_kin(kp, M) + eps_kin(kn, M) + UW + self.Uch(P)
        e += self.gv * V * nB + 0.5 * self.gr * b * n3
        e -= 0.5 * self.q ** 2 * W * W * V * V + self.zeta / 24.0 * self.gv ** 4 * V ** 4
        e -= 0.5 * self.mr ** 2 * b * b + self.Lv * self.gv ** 2 * self.gr ** 2 * V * V * b * b
        return e

    def grad(self, x, n_p, n_n):
        g = []
        scales = (1.0, 1.0, 1.0, 1.0)
        for i in range(4):
            xc = [complex(v) for v in x]
            h = 1e-30
            xc[i] += 1j * h
            g.append(self.energy(*xc, n_p, n_n).imag / h)
        return g

    def solve(self, n_p, n_n, guess=None):
        nB = n_p + n_n
        x = nB / (0.16 * HC ** 3)
        if guess is None:
            guess = [self.W0, min(330.0 * x ** (1 / 3), 0.9 * self.MN), 22.0 * x ** 0.6, -1.0 * (n_n - n_p) / max(nB, 1e-30) * x]

        def res(y):
            W = self.W0 if self.freezeW else y[0]
            g = self.grad([W, y[1], y[2], y[3]], n_p, n_n)
            r0 = (y[0] - self.W0) if self.freezeW else g[0] / 1e6
            return [r0, g[1] / 1e6, g[2] / 1e6, g[3] / 1e6]

        sol = root(res, guess, method="hybr", tol=1e-13)
        if not sol.success or max(abs(np.array(res(sol.x)))) > 1e-7:
            sol2 = root(res, guess, method="lm", tol=1e-14)
            if max(abs(np.array(res(sol2.x)))) < max(abs(np.array(res(sol.x)))):
                sol = sol2
        W, P, V, b = sol.x
        if self.freezeW:
            W = self.W0
        resid = max(abs(np.array(res([W, P, V, b]))))
        e = self.energy(W, P, V, b, n_p, n_n)
        M = self.gW * W - P
        kp = (3 * PI2 * n_p) ** (1 / 3) if n_p > 0 else 0.0
        kn = (3 * PI2 * n_n) ** (1 / 3) if n_n > 0 else 0.0
        mu_p = math.sqrt(kp * kp + M * M) + self.gv * V + 0.5 * self.gr * b
        mu_n = math.sqrt(kn * kn + M * M) + self.gv * V - 0.5 * self.gr * b
        prs = mu_p * n_p + mu_n * n_n - e
        return dict(W=W, Phi=P, V=V, b=b, M=M, eps=e, prs=prs, mu_p=mu_p, mu_n=mu_n, resid=resid, x=[W, P, V, b])

    # ---- bulk properties ----
    def snm(self, n_fm3, guess=None):
        n = n_fm3 * HC ** 3
        return self.solve(0.5 * n, 0.5 * n, guess)

    def e_per_a(self, n_fm3, delta=0.0):
        n = n_fm3 * HC ** 3
        s = self.solve(0.5 * n * (1 - delta), 0.5 * n * (1 + delta))
        return s["eps"] / n - self.MN

    def saturation(self):
        f = lambda n: self.snm(n)["prs"]
        n0 = brentq(f, 0.12, 0.19, xtol=1e-12)
        s0 = self.snm(n0)
        ea = s0["eps"] / (n0 * HC ** 3) - self.MN
        h = 1e-3 * n0
        K = 9.0 * (self.snm(n0 + h)["prs"] - self.snm(n0 - h)["prs"]) / (2 * h * HC ** 3)
        d = 0.02

        def S(n):
            return (self.e_per_a(n, d) - self.e_per_a(n, 0.0)) / d ** 2

        J = S(n0)
        hh = 0.01 * n0
        L = 3 * n0 * (S(n0 + hh) - S(n0 - hh)) / (2 * hh)
        return dict(n0=n0, EA=ea, K=K, J=J, L=L, Mstar=s0["M"] / self.MN, W_over_W0=s0["W"] / self.W0)

    # ---- beta equilibrium (n, p, e, mu) ----
    def beta(self, n_fm3, guess_xp=None):
        n = n_fm3 * HC ** 3
        me, mmu = 0.511, 105.658

        def lep_n(mu, m):
            return (mu * mu - m * m) ** 1.5 / (3 * PI2) if mu > m else 0.0

        def f(xp):
            s = self.solve(xp * n, (1 - xp) * n)
            mue = s["mu_n"] - s["mu_p"]
            return lep_n(mue, me) + lep_n(mue, mmu) - xp * n, s, mue

        xp = brentq(lambda x: f(x)[0], 1e-4, 0.45, xtol=1e-12)
        _, s, mue = f(xp)

        def lep_e(mu, m):
            if mu <= m:
                return 0.0, 0.0
            k = math.sqrt(mu * mu - m * m)
            e = (k * mu * (2 * k * k + m * m) - m ** 4 * math.log((k + mu) / m)) / (8 * PI2)
            return e, mu * k ** 3 / (3 * PI2) - e

        ee, pe = lep_e(mue, me)
        em, pm = lep_e(mue, mmu)
        return dict(n=n_fm3, xp=xp, eps=(s["eps"] + ee + em) / HC ** 3, prs=(s["prs"] + pe + pm) / HC ** 3,
                    mu_n=s["mu_n"], mue=mue, W=s["W"], M=s["M"])
