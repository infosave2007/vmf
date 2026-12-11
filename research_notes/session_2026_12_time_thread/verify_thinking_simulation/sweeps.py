#!/usr/bin/env python3
"""Leakage checks, parameter sweeps, closed-atom variants and baselines (own pipeline)."""
import json, sys
import numpy as np
sys.path.insert(0, '.')
import lindblad_reservoir as L

L.WASH, L.NTR, L.NTE = 300, 3500, 1500
LAMS = 10.0 ** np.arange(-10, 3, 2)


def score(F, y, binary=False, oracle=False):
    a, b = L.WASH, L.WASH + L.NTR
    if oracle:      # deliberately leaky: lambda picked on the test block
        best = None
        mu, sd = F[a:b].mean(0), F[a:b].std(0) + 1e-15
        for lam in 10.0 ** np.arange(-10, 3):
            w = L.fit((F[a:b] - mu) / sd, y[a:b], lam)
            p = L.pred((F[b:] - mu) / sd, w)
            s = np.mean((p > .5) == (y[b:] > .5)) if binary else 1 - np.mean((p - y[b:]) ** 2) / np.var(y[b:])
            best = s if best is None else max(best, s)
        return round(float(max(best, 0)), 4)
    f, _ = L.ridge_cv(F[a:b], y[a:b], lams=LAMS, folds=3)
    p, t = f(F[b:]), y[b:]
    if binary:
        return round(float(np.mean((p > .5) == (t > .5))), 4)
    return round(float(max(0.0, 1 - np.mean((p - t) ** 2) / np.var(t))), 4)


def quick(Fc, Fb, u, bits, dmax=6):
    T, Tb = L.targets(u, bits), L.targets(.5 * bits, bits)
    mc = [score(Fc, np.r_[np.zeros(d), u[:-d]]) for d in range(1, dmax + 1)]
    return {"MC": round(sum(mc), 3), "r1,r2,r3": mc[:3], "prod": score(Fc, T["prod"]),
            "xor": score(Fb, Tb["xor"], True), "narma2": score(Fc, T["narma2"])}


out = {}
bits, u, mask = L.inputs(11)
n = len(u)
Fc, Fb = L.run(u, mask), L.run(.5 * bits, mask)

# ---- leakage / alignment checks
T = L.targets(u, bits)
out["leak"] = {
    "future_u_k+1_r2": score(Fc, np.r_[u[1:], 0.0]),
    "current_u_k_r2": score(Fc, u),
    "time_shuffled_narma2_r2": score(Fc, np.random.default_rng(0).permutation(T["narma2"])),
    "narma2_cv_vs_oracle_lambda": [score(Fc, T["narma2"]), score(Fc, T["narma2"], oracle=True)],
    "xor_cv_vs_oracle": [score(Fb, L.targets(.5 * bits, bits)["xor"], True),
                         score(Fb, L.targets(.5 * bits, bits)["xor"], True, oracle=True)],
}
L.WASH = 0
out["leak"]["narma2_no_washout"] = score(Fc, T["narma2"])
L.WASH = 300
print(out["leak"], flush=True)

# ---- baselines on the same streams
def window(x, w=15):
    return np.stack([np.r_[np.zeros(d), x[:-d]] if d else x for d in range(w)], axis=1)
def quad(x, w=4):
    W = window(x, w)
    return np.c_[W, np.stack([W[:, i] * W[:, j] for i in range(w) for j in range(i, w)], 1)]
out["baseline_linear_window15"] = quick(window(u), window(.5 * bits), u, bits)
out["baseline_quadratic_window4"] = quick(quad(u), quad(.5 * bits), u, bits)
out["open_atom_seed11"] = quick(Fc, Fb, u, bits)
print(out["baseline_linear_window15"], out["baseline_quadratic_window4"], out["open_atom_seed11"], flush=True)

# ---- parameter sweeps (one at a time around the default)
sw = {}
for key, vals in (("om0", [0.25, 0.5, 1, 2, 4, 8, 16]), ("delta", [0, 0.5, 2, 5]),
                  ("theta", [0.01, 0.03, 0.1, 0.3, 1.0]), ("bias", [0.0, 0.2, 1.0])):
    for v in vals:
        kw = {key: v}
        r = quick(L.run(u, mask, **kw), L.run(.5 * bits, mask, **kw), u, bits)
        sw[f"{key}={v}"] = r; print(key, v, r, flush=True)
for nodes in (3, 5, 10, 60):
    m2 = np.random.default_rng(5).choice([-1., 1.], nodes) * np.random.default_rng(6).uniform(.5, 1, nodes)
    r = quick(L.run(u, m2), L.run(.5 * bits, m2), u, bits); sw[f"nodes={nodes}"] = r; print(nodes, r, flush=True)
m3 = np.random.default_rng(7).choice([-1., 1.], 30)        # pure binary mask
r = quick(L.run(u, m3), L.run(.5 * bits, m3), u, bits); sw["binary_mask"] = r; print("bm", r, flush=True)
m4 = np.random.default_rng(8).uniform(0.5, 1.0, 30)         # all-positive mask
r = quick(L.run(u, m4), L.run(.5 * bits, m4), u, bits); sw["positive_mask"] = r; print("pm", r, flush=True)
out["sweeps"] = sw

# ---- closed atom variants
cl = {}
cl["closed_pe"] = quick(L.run(u, mask, gam=0), L.run(.5 * bits, mask, gam=0), u, bits)
cl["closed_full_bloch_xyz"] = quick(L.run(u, mask, gam=0, full=True), L.run(.5 * bits, mask, gam=0, full=True), u, bits)
cl["closed_full_bloch_xyz_plus_quadratic"] = None
Fx, Fxb = L.run(u, mask, gam=0, full=True), L.run(.5 * bits, mask, gam=0, full=True)
def addq(F):
    G = F[:, ::3][:, :10]; return np.c_[F, np.stack([G[:, i] * G[:, j] for i in range(10) for j in range(i, 10)], 1)]
cl["closed_full_bloch_xyz_plus_quadratic"] = quick(addq(Fx), addq(Fxb), u, bits)
for g in (0.001, 0.01, 0.1, 0.3):
    cl[f"gamma={g}"] = quick(L.run(u, mask, gam=g), L.run(.5 * bits, mask, gam=g), u, bits)
cl["no_decay_dephasing_only_gphi=1"] = quick(L.run(u, mask, gam=0, gphi=1.0), L.run(.5 * bits, mask, gam=0, gphi=1.0), u, bits)
print(cl, flush=True)
out["closed_variants"] = cl

# closed atom reset each input step (projective reset = dissipation by hand): memory zero by construction
def run_reset(x):
    return np.vstack([L.run(np.array([xk]), mask, gam=0) for xk in x])
out["closed_reset_each_step"] = quick(run_reset(u), run_reset(.5 * bits), u, bits)
# closed atom reset every 2 steps with readout over the pair
print(out["closed_reset_each_step"], flush=True)

# ---- sensitivity of closed atom to initial state (echo-state test)
def final_dist(gam):
    rng = np.random.default_rng(3)
    s = []
    for _ in range(2):
        v = rng.normal(size=3); v /= np.linalg.norm(v)
        rho0 = 0.5 * np.array([1 - v[2], v[0] + 1j * v[1], v[0] - 1j * v[1], 1 + v[2]])  # vec col-stack: (gg, eg, ge, ee)
        rho = rho0.astype(complex)
        P = {}
        traj = []
        for uk in u[:400]:
            for mi in mask:
                om = 2 * (0.2 + mi * uk)
                if om not in P:
                    from scipy.linalg import expm
                    P[om] = expm(L.liouvillian(om, gam, .5) * .1)
                rho = P[om] @ rho
            traj.append(rho[3].real)
        s.append(np.array(traj))
    d = np.abs(s[0] - s[1])
    return {"|dp_e| at step 1,10,50,400": [float(d[0]), float(d[9]), float(d[49]), float(d[-1])]}
out["echo_state_two_initial_states"] = {"open": final_dist(1.0), "closed": final_dist(0.0)}
print(out["echo_state_two_initial_states"], flush=True)

# ---- photon budget
pe = Fc.mean(); peb = Fb.mean()
out["photons"] = {"mean_pe_cont": float(pe), "mean_pe_bin": float(peb), "max_pe": float(Fc.max()),
                  "emitted_per_node": float(0.1 * pe), "emitted_per_input_step": float(3.0 * pe)}
json.dump(out, open("sweeps.json", "w"), indent=1)
print(out["photons"])
