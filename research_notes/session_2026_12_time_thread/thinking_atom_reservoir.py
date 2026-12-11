#!/usr/bin/env python3
"""Can a single atom 'think'?  A driven two-level atom as a reservoir-computing node.

Fiber ring of the Embryo page:  S_t = F(gamma * S_{t-1} + u_t)
  - gamma < 1  : fading memory
  - F          : nonlinearity
  - u_t        : input,  photodiode: readout
Atom (optical Bloch equations, hydrogen 2p-1s, Gamma = 6.27e8 1/s):
  - spontaneous emission  -> gamma < 1 (fading memory)
  - saturation of a driven transition -> F (nonlinearity)
  - laser Rabi frequency carries the input u_k (time-multiplexed with a random mask, as in
    the single-node delay reservoir of Appeltant et al. 2011)
  - fluorescence (excited population) is the readout, with optional photon shot noise
Tasks: linear memory capacity, product u_k*u_{k-1}, XOR of the last two bits, NARMA2.
Controls: a closed atom (Gamma = 0, no forgetting) and a purely linear readout of the raw
input window (no nonlinearity).  Output: thinking_atom_reservoir.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import expm

RNG = np.random.default_rng(20261211)
GAMMA_H2P = 1.0 / 1.5961e-9           # 1/s
N_NODES = 30
THETA = 0.1                            # node duration in units of 1/Gamma
OMEGA0 = 2.0                           # Rabi scale in units of Gamma
DETUNING = 0.5
K_TRAIN, K_VAL, K_TEST, WASH = 3000, 1000, 1500, 200


def bloch_generator(omega, gamma, delta):
    """d/dt [u, v, w, 1] = M [u, v, w, 1] for the two-level optical Bloch equations."""
    g2 = gamma / 2.0
    return np.array([
        [-g2, delta, 0.0, 0.0],
        [-delta, -g2, -omega, 0.0],
        [0.0, omega, -gamma, -gamma],
        [0.0, 0.0, 0.0, 0.0],
    ])


def run_reservoir(u, gamma, mask, omega0=OMEGA0, delta=DETUNING, theta=THETA):
    """Drive the atom with omega = omega0 * (0.2 + mask_i * u_k); sample p_e after each node."""
    state = np.array([0.0, 0.0, -1.0, 1.0])
    feats = np.empty((len(u), len(mask)))
    cache = {}
    for k, uk in enumerate(u):
        for i, mi in enumerate(mask):
            om = omega0 * (0.2 + mi * uk)
            key = round(om, 12)
            if key not in cache:
                cache[key] = expm(bloch_generator(om, gamma, delta) * theta)
            state = cache[key] @ state
            feats[k, i] = 0.5 * (1.0 + state[2])          # excited-state population
    return feats


def ridge_fit(x, y, lam):
    x1 = np.hstack([x, np.ones((len(x), 1))])
    w = np.linalg.solve(x1.T @ x1 + lam * np.eye(x1.shape[1]), x1.T @ y)
    return w


def predict(x, w):
    return np.hstack([x, np.ones((len(x), 1))]) @ w


def score(feats, target, binary=False):
    """Choose ridge lambda on validation, report test r^2 (or accuracy for binary)."""
    a, b, c = WASH, WASH + K_TRAIN, WASH + K_TRAIN + K_VAL
    best = None
    for lam in 10.0 ** np.arange(-9, 2):
        w = ridge_fit(feats[a:b], target[a:b], lam)
        p = predict(feats[b:c], w)
        err = np.mean((p - target[b:c]) ** 2)
        if best is None or err < best[0]:
            best = (err, lam)
    w = ridge_fit(feats[a:c], target[a:c], best[1])
    p = predict(feats[c:], w)
    t = target[c:]
    if binary:
        return float(np.mean((p > 0.5) == (t > 0.5)))
    return float(max(0.0, 1.0 - np.mean((p - t) ** 2) / np.var(t)))


def tasks(u, bits):
    n = len(u)
    out = {}
    out["product_u_k_u_k-1"] = (np.r_[0.0, u[1:] * u[:-1]], False)
    out["XOR_b_k_b_k-1"] = (np.r_[0.0, np.logical_xor(bits[1:], bits[:-1]).astype(float)], True)
    y = np.zeros(n)
    for k in range(2, n):   # NARMA2
        y[k] = 0.4 * y[k - 1] + 0.4 * y[k - 1] * y[k - 2] + 0.6 * u[k] ** 3 + 0.1
    out["NARMA2"] = (y, False)
    return out


def memory_capacity(feats, u, dmax=15):
    caps = []
    for d in range(1, dmax + 1):
        caps.append(score(feats, np.r_[np.zeros(d), u[:-d]]))
    return float(sum(caps)), caps


def evaluate(feats, u, bits):
    res = {"memory_capacity": None}
    mc, caps = memory_capacity(feats, u)
    res["memory_capacity"] = mc
    res["recall_r2_by_delay_1_to_5"] = [round(c, 3) for c in caps[:5]]
    for name, (target, binary) in tasks(u, bits).items():
        res[name] = score(feats, target, binary)
    return res


n_total = WASH + K_TRAIN + K_VAL + K_TEST
bits = RNG.integers(0, 2, n_total)
u_cont = RNG.uniform(0.0, 0.5, n_total)
mask = RNG.choice([-1.0, 1.0], N_NODES) * RNG.uniform(0.5, 1.0, N_NODES)

out: dict = {"setup": {
    "nodes_per_input": N_NODES, "node_time_over_lifetime": THETA,
    "input_step_ns": N_NODES * THETA / GAMMA_H2P * 1e9,
    "inputs_per_second_single_atom": GAMMA_H2P / (N_NODES * THETA),
    "fiber_ring_cells_per_second": 1e10,
}}

configs = {
    "open_atom_with_spontaneous_emission": GAMMA_H2P / GAMMA_H2P,
    "closed_atom_no_forgetting": 0.0,
}
for label, gamma in configs.items():
    res = {}
    for in_name, u_in in (("continuous_inputs", u_cont), ("binary_inputs", 0.5 * bits)):
        feats = run_reservoir(u_in, gamma, mask)
        res[in_name] = evaluate(feats, u_in if in_name == "continuous_inputs" else 0.5 * bits, bits)
    out[label] = res

# control without nonlinearity: linear readout of the last 15 raw inputs
def window(u, w=15):
    return np.stack([np.r_[np.zeros(d), u[:-d]] if d else u for d in range(w)], axis=1)

out["linear_window_control"] = {
    "continuous_inputs": evaluate(window(u_cont), u_cont, bits),
    "binary_inputs": evaluate(window(0.5 * bits), 0.5 * bits, bits),
}

# photon shot noise on the fluorescence readout (open atom, binary XOR and NARMA2)
feats_c = run_reservoir(u_cont, 1.0, mask)
feats_b = run_reservoir(0.5 * bits, 1.0, mask)
noise = {}
for shots in (1, 10, 100, 1000, 10000):
    def noisy(f):
        return f + RNG.normal(0.0, 1.0, f.shape) * np.sqrt(np.clip(f * (1 - f), 1e-12, None) / shots)
    nb, nc = noisy(feats_b), noisy(feats_c)
    t = tasks(u_cont, bits)
    noise[f"shots={shots}"] = {"XOR_accuracy": score(nb, t["XOR_b_k_b_k-1"][0], True),
                               "NARMA2_r2": score(nc, t["NARMA2"][0])}
out["shot_noise_open_atom"] = noise

path = Path(__file__).with_suffix(".json")
path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=1))
