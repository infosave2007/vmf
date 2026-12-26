#!/usr/bin/env python3
"""Surrogate of the residual vector: R(q,t,r)=G(t,r)+J(t,r)(q-CEN), from cached exact points.

G is the Chebyshev interpolant of exact vectors, J a plane through three exact Jacobians.
Only used to propose minima and to draw profiles; quoted chi2 are exact.
"""
import numpy as np

import h1lib as H
from run_grid import D0, JPTS, R, T, bary, cms
from run_local import GRID, cm_local


def load(q, c, r, d, lc=False):
    f = H.WORK / "cache" / (H.key(np.array(q), 0 if lc else c, 0 if lc else r, 0 if lc else d, "lcdm" if lc else "cusc") + ".npz")
    if not f.exists():
        return None
    z = np.load(f)
    return np.concatenate([z["v"], z["der"]])


def data_part(sz):
    """Whitened data of the blocks that scale with 1/calibration^2: plik, low TT."""
    P = H.mc.likelihood.PLANCK
    return np.concatenate([P["W_plik"] @ P["plik_X_data"], P["lowl_X_data"][:2] / P["lowl_X_sig"][:2]])


def cal_column(base, cal, sz, WX):
    n = sz[0] + sz[1]
    col = np.zeros(len(base))
    col[:n] = 2 * (WX - base[:n]) / cal
    k = sz[:5].sum() - 1
    col[k] = 1 / 0.0025
    return col


def jac_at(c, r, d, sz, WX, lc=False):
    cols = []
    for i in range(6):
        a = []
        for sg in (-0.7, 0.7):
            q = H.CEN.copy(); q[i] += sg * H.SIG[i]
            a.append(load(tuple(q), c, r, d, lc))
        cols.append((a[1] - a[0]) / (1.4 * H.SIG[i]))
    base = load(tuple(H.CEN), c, r, d, lc)
    return np.column_stack([*cols, cal_column(base, H.CEN[6], sz, WX)])


class Sur:
    def __init__(self, d, sz, local=False):
        self.d, self.sz, self.nv, self.local = d, sz, int(sz.sum()), local
        self.T, self.R = GRID[d] if local else (T, R)
        self.C = None if local else cms()[d]
        self.WX = data_part(sz)
        G = [[load(tuple(H.CEN), t * self.cm(r), r, d) for r in self.R] for t in self.T]
        self.bad = [(i, j) for i in range(len(self.T)) for j in range(len(self.R)) if G[i][j] is None]
        good = next(g for row in G for g in row if g is not None)
        self.G = np.array([[g if g is not None else np.full(len(good), np.nan) for g in row] for row in G])
        A = np.array([[1, t, r] for t, r in JPTS])
        try:
            J = np.array([jac_at(t * self.cm(r), r, d, sz, self.WX) for t, r in JPTS])
        except TypeError:  # not computed for this delta0: take those of delta0=1 at the same (t, r)
            C1 = cms()[1.0]
            J = np.array([jac_at(t * float(bary(R, r) @ C1), r, 1.0, sz, self.WX) for t, r in JPTS])
        self.Jp = np.einsum("ij,jkl->ikl", np.linalg.inv(A), J)

    def cm(self, r):
        if self.local:
            return cm_local(self.d, r)
        i = np.flatnonzero(np.abs(R - r) < 1e-13)
        return self.C[i[0]] if len(i) else float(bary(R, r) @ self.C)

    def vec(self, t, r):
        """residuals + (h, Om, sigma8, s, Vf) at q=CEN"""
        wt, wr = bary(self.T, t), bary(self.R, r)
        use = np.outer(wt, wr)
        return np.einsum("ij,ijk->k", use, self.G)

    def jac(self, t, r):
        return self.Jp[0] + t * self.Jp[1] + r * self.Jp[2]

    def best_q(self, t, r, m):
        """Minimise over the 7 standard parameters; m masks residuals. Returns chi2, dq, derived, cov."""
        v, J = self.vec(t, r), self.jac(t, r)
        a, b = J[:self.nv][m], v[:self.nv][m]
        F = a.T @ a
        dq = -np.linalg.solve(F, a.T @ b)
        res = b + a @ dq
        return float(res @ res), dq, v[self.nv:] + J[self.nv:] @ dq, np.linalg.inv(F)
