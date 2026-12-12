#!/usr/bin/env python3
"""L2, independent route. Does a delay-coordinate map create dimension or reconstruct it?
(a) k incommensurate sinusoids (flow on a k-torus): numerical rank of the delay matrix versus number of delays m.
(b) Henon map: correlation dimension of delay vectors versus m (Grassberger-Procaccia).
(c) Linear delay loop x'(t) = -a x(t - tau): number of unstable modes versus loop length tau (Lambert W).
"""
import json, math, os
import numpy as np
from scipy.special import lambertw
from scipy.spatial.distance import pdist

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(12345)
out = {}

# (a)
ra = {}
t = np.arange(6000) * 0.37
for k in (1, 2, 3):
    w = np.array([1.0, math.sqrt(2), math.sqrt(5)])[:k]
    x = sum(np.sin(wi * t + 0.3 * i) for i, wi in enumerate(w))
    ranks = {}
    for m in (1, 2, 3, 4, 6, 8, 12, 16):
        X = np.stack([x[i:len(x) - 16 + i] for i in range(m)], axis=1)
        s = np.linalg.svd(X - 0 * X.mean(0), compute_uv=False)
        ranks[m] = int((s > 1e-9 * s[0]).sum())
    ra["k=%d sinusoids (state space dimension 2k=%d as a linear system)" % (k, 2 * k)] = ranks
out["a_rank_of_delay_matrix"] = ra

# (b) Henon
N = 6000
x = np.empty(N + 200); y = 0.1; x[0] = 0.1
xx, yy = 0.1, 0.1
for i in range(N + 200):
    xx, yy = 1 - 1.4 * xx * xx + yy, 0.3 * xx
    x[i] = xx
x = x[200:]
rb = {}
for m in (1, 2, 3, 4, 5, 6):
    X = np.stack([x[i:N - 6 + i] for i in range(m)], axis=1)[::2]
    d = pdist(X, 'chebyshev')
    r1, r2 = 0.01, 0.1
    c1, c2 = (d < r1).mean(), (d < r2).mean()
    rb[m] = math.log(c2 / c1) / math.log(r2 / r1)
out["b_henon_correlation_dimension_vs_m"] = rb

# (c)
rc = {}
a = 1.0
for tau in (0.2, 1, 5, 20, 80, 320):
    unstable = 0
    for kbr in range(-4000, 4001):
        s = lambertw(-a * tau, kbr) / tau
        if s.real > 0:
            unstable += 1
    rc[tau] = dict(unstable_modes=unstable, tau_over_pi=tau / math.pi)
out["c_linear_delay_loop_modes_vs_tau"] = rc
out["reading"] = ("(a),(b): the dimension seen in delay coordinates saturates at the dimension of the source system; "
                  "adding delays does not create dimension. (c): a physical delay loop is itself an infinite-dimensional system; "
                  "the number of unstable modes grows about linearly (about tau/pi) with the loop length. This is the state space of the loop, not physical space.")
json.dump(out, open(os.path.join(HERE, "v_takens.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
