#!/usr/bin/env python3
"""Single-atom (and M-atom ensemble) photon-click readout via Monte-Carlo wave functions.

Each atom: pure state, non-Hermitian evolution H_eff = H - i Gamma/2 |e><e| over sub-steps dt,
emission (jump to |g>) with probability 1 - ||psi||^2; each emitted photon detected with prob eta.
Features = detected clicks per node summed over M atoms driven by the same input (M=1 = one atom,
one pass, real time).  Compare with the author's Gaussian 'shots' model (no back-action).
"""
import json, sys
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, '.')
import lindblad_reservoir as L

L.WASH, L.NTR, L.NTE = 300, 3500, 1500
SUB = 10
DT = 0.1 / SUB


def heff(om, delta=0.5):
    return np.array([[0, om / 2], [om / 2, -delta - 0.5j]], complex)


def clicks(x, mask, M, eta, rng):
    psi = np.zeros((M, 2), complex); psi[:, 0] = 1
    U = {}
    F = np.zeros((len(x), len(mask)))
    emitted = 0
    for k, xk in enumerate(x):
        for i, mi in enumerate(mask):
            om = 2.0 * (0.2 + mi * xk)
            key = round(om, 12)
            if key not in U:
                U[key] = expm(-1j * heff(om) * DT).T
            Uk = U[key]
            c = 0
            for _ in range(SUB):
                psi = psi @ Uk
                nrm = (np.abs(psi) ** 2).sum(1)
                jump = rng.random(M) > nrm
                nj = jump.sum()
                if nj:
                    emitted += nj
                    c += rng.binomial(nj, eta)
                    psi[jump] = (1, 0)
                psi[~jump] /= np.sqrt(nrm[~jump])[:, None]
            F[k, i] = c / M
    return F, emitted / (M * len(x) * len(mask))


bits, u, mask = L.inputs(11)
from sweeps_lite import score  # noqa: E402
res = {}
for M, eta in ((1, 1.0), (1, 0.1), (10, 1.0), (100, 1.0), (100, 0.1), (1000, 1.0)):
    rng = np.random.default_rng(M * 7 + int(eta * 10))
    Fb, epn = clicks(.5 * bits, mask, M, eta, rng)
    Fc, _ = clicks(u, mask, M, eta, rng)
    xor = score(Fb, L.targets(.5 * bits, bits)["xor"], True)
    # step-level features (sum of clicks over the 30 nodes) as an even coarser readout
    na = score(Fc, L.targets(u, bits)["narma2"])
    res[f"M={M},eta={eta}"] = {"emitted_photons_per_node_per_atom": round(epn, 4), "XOR_acc": xor,
                              "NARMA2_r2": na, "mean_detected_clicks_per_input_step": float(Fb.sum(1).mean())}
    print(M, eta, res[f"M={M},eta={eta}"], flush=True)
json.dump(res, open("trajectories.json", "w"), indent=1)
