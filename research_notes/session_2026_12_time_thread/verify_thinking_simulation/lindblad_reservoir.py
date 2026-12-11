#!/usr/bin/env python3
"""Independent re-implementation of the single-atom reservoir (simulation lens).

Physics built from scratch: H = -Delta |e><e| + (Omega/2)(|e><g| + |g><e|),  L = sqrt(Gamma) |g><e|,
vectorised Lindblad superoperator, exact propagator per node via expm.  Units: Gamma_ref = 1.
Readout/scoring: own pipeline (ridge with lambda chosen by K-fold CV on the training block only,
single untouched test block).  Nothing imported from thinking_atom_reservoir.py.
"""
from __future__ import annotations
import json, sys
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp

I2 = np.eye(2)
SM = np.array([[0, 1], [0, 0]], complex)        # |g><e|, basis (g, e)
PE = np.array([[0, 0], [0, 1]], complex)


def liouvillian(om, gam, delta, gphi=0.0):
    H = -delta * PE + 0.5 * om * (SM + SM.conj().T)
    L = -1j * (np.kron(I2, H) - np.kron(H.T, I2))
    for c, r in ((SM, gam), (np.diag([1, -1]).astype(complex), gphi / 2.0)):
        if r:
            cd = c.conj().T @ c
            L += r * (np.kron(c.conj(), c) - 0.5 * np.kron(I2, cd) - 0.5 * np.kron(cd.T, I2))
    return L                                        # column-stacked vec(rho)


def run(u, mask, gam=1.0, om0=2.0, delta=0.5, theta=0.1, bias=0.2, gphi=0.0, full=False):
    rho = np.zeros(4, complex); rho[0] = 1.0       # ground state
    cache = {}
    nf = 3 if full else 1
    F = np.empty((len(u), len(mask) * nf))
    for k, uk in enumerate(u):
        for i, mi in enumerate(mask):
            om = om0 * (bias + mi * uk)
            key = round(om, 12)
            P = cache.get(key)
            if P is None:
                P = cache[key] = expm(liouvillian(om, gam, delta, gphi) * theta)
            rho = P @ rho
            if full:   # Bloch components x=2Re rho_eg, y=2Im rho_eg, z=rho_ee-rho_gg
                F[k, 3 * i] = 2 * rho[1].real; F[k, 3 * i + 1] = 2 * rho[1].imag
                F[k, 3 * i + 2] = (rho[3] - rho[0]).real
            else:
                F[k, i] = rho[3].real
    return F


def ridge_cv(Xtr, ytr, lams=10.0 ** np.arange(-10, 3), folds=5):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-15
    Z = (Xtr - mu) / sd
    n = len(Z); idx = np.array_split(np.arange(n), folds)
    best = None
    for lam in lams:
        e = 0.0
        for f in idx:
            m = np.ones(n, bool); m[f] = False
            w = fit(Z[m], ytr[m], lam)
            e += np.mean((pred(Z[f], w) - ytr[f]) ** 2)
        if best is None or e < best[0]:
            best = (e, lam)
    w = fit(Z, ytr, best[1])
    return lambda X: pred((X - mu) / sd, w), best[1]


def fit(Z, y, lam):
    Z1 = np.c_[Z, np.ones(len(Z))]
    R = lam * np.eye(Z1.shape[1]); R[-1, -1] = 0
    return np.linalg.lstsq(Z1.T @ Z1 + R, Z1.T @ y, rcond=None)[0]


def pred(Z, w):
    return np.c_[Z, np.ones(len(Z))] @ w


WASH, NTR, NTE = 300, 3500, 1500


def score(F, y, binary=False):
    a, b = WASH, WASH + NTR
    f, lam = ridge_cv(F[a:b], y[a:b])
    p, t = f(F[b:b + NTE]), y[b:b + NTE]
    if binary:
        return float(np.mean((p > 0.5) == (t > 0.5)))
    return float(max(0.0, 1 - np.mean((p - t) ** 2) / np.var(t)))


def targets(u, bits):
    n = len(u)
    y = np.zeros(n)
    for k in range(2, n):
        y[k] = 0.4 * y[k - 1] + 0.4 * y[k - 1] * y[k - 2] + 0.6 * u[k] ** 3 + 0.1
    return {"prod": np.r_[0.0, u[1:] * u[:-1]],
            "xor": np.r_[0.0, np.logical_xor(bits[1:], bits[:-1]).astype(float)],
            "narma2": y}


def evaluate(Fc, Fb, uc, bits, dmax=8):
    ub = 0.5 * bits
    mc = [score(Fc, np.r_[np.zeros(d), uc[:-d]]) for d in range(1, dmax + 1)]
    tc, tb = targets(uc, bits), targets(ub, bits)
    return {"MC_d1..": round(sum(mc), 3), "recall": [round(x, 3) for x in mc[:4]],
            "prod_c": round(score(Fc, tc["prod"]), 4), "xor_b": round(score(Fb, tb["xor"], True), 4),
            "narma2_c": round(score(Fc, tc["narma2"]), 4), "narma2_b": round(score(Fb, tb["narma2"]), 4)}


def inputs(seed, n=WASH + NTR + NTE, nodes=30):
    r = np.random.default_rng(seed)
    bits = r.integers(0, 2, n)
    uc = r.uniform(0, 0.5, n)
    mask = r.choice([-1.0, 1.0], nodes) * r.uniform(0.5, 1.0, nodes)
    return bits, uc, mask
