"""A5 and A6_refit: independent Gauss-Newton minimisation of the exact likelihood from displaced starts.

Usage: v5_fit.py CASE...   CASE = data:model:seed, model = lcdm | ss (delta0=1) | mod (delta0=1 with the V7 source).
seed 0 starts at the recorded point, seed 9 at c_de=1.0, x_s=0.5 x_0, seeds 1,2 at a displacement of 2 posterior sigma in a random direction.
SCRATCH = folder with data/ and work_verify_audit/classy_own (own build: one line sets the initial field value V_U_INI*curvature_ini).
Every CLASS vector is cached on disk. Fits of 7 or 9 parameters.
"""
import sys, os, json, math, hashlib, time
from pathlib import Path
S = Path(os.environ["SCRATCH"]); W = S / "work_verify_audit"
sys.path[:0] = [str(W / "classy_own"), "/home/user/infosave2007/cuscuton-cycles/verification/likelihood"]
import numpy as np
import mcmc_v9 as m
U = 4 * 1.2247448
rec = json.load(open("/home/user/infosave2007/cuscuton-cycles/verification/data/v9_class_posteriors.json"))["posteriors"]
CACHE = W / "cache"; CACHE.mkdir(exist_ok=True)
SIG = np.r_[m.WIDTH, 0.15, 0.4]
OBS = (225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658)      # Planck D_l, l=2-10, as in the author's V7
def swap(v, D):
    """LOWL=W: replace the two Gaussian low-l bins by the full-sky gamma likelihood of l=2-10 with f_sky=0.86."""
    if os.environ.get("LOWL") == "W":
        l = np.arange(2, 11); x = np.array(OBS) / D[2:11]
        v = {**v, "low_TT": np.sign(1 - x) * np.sqrt(np.maximum(0.86 * (2 * l + 1) * (x - 1 - np.log(x)), 0))}
    return v
def vec(q, model):
    p = np.zeros(10); p[:len(q)] = q; p[9] = 1.0
    key = CACHE / (hashlib.sha1((model + ",".join(f"{v:.12g}" for v in p)).encode()).hexdigest() + ".npz")
    if key.exists():
        z = np.load(key); return swap({b: z[b] for b in m.BLOCKS}, z["D"]), z["d"], z["D"]
    os.environ["V_U_INI"] = repr(U) if model == "mod" else "0"
    v, d, o = m.exact(p, "lcdm" if model == "lcdm" else "strong_screening", observables=True)
    np.savez(key, d=d, D=np.array(o["D_l_TT"]), **v); return swap(v, np.array(o["D_l_TT"])), d, np.array(o["D_l_TT"])
def start(data, model, seed):
    r = next(r for r in rec if r["data"] == data and (r["model"] == "lcdm" if model == "lcdm" else r["delta0"] == 1.0))
    q = np.array([r["best"][n] for n in m.NAMES[:7 if model == "lcdm" else 9]])
    if seed == 9: q[7:] = 1.0, 0.5            # third start for the source fits: weak-screening side
    elif seed:
        e = np.random.default_rng(seed).normal(size=len(q)); q = q + 2 * SIG[:len(q)] * e / np.linalg.norm(e) * math.sqrt(len(q)) / 1.5
        if len(q) > 7: q[7:] = np.clip(q[7:], 0.1, [2.2, 6])
    return q, r["chi2_min"]
def fit(data, model, seed, maxit=7):
    q, ref = start(data, model, seed); blocks = m.used_blocks(data); n = len(q); sg = SIG[:n]
    full = lambda q: np.concatenate([vec(q, model)[0][b] for b in blocks])
    r = full(q); c0 = c = r @ r; lam = 1e-3; tr = [float(c)]
    for it in range(maxit):
        J = np.empty((len(r), n))
        for i in range(n):
            h = 0.25 * sg[i]; e = np.zeros(n); e[i] = h
            if i > 6 and q[i] - h < 0.01: J[:, i] = (full(q + e) - r) / h * sg[i]
            elif i > 6: J[:, i] = (full(q + e) - full(q - e)) / (2 * h) * sg[i]
            else: J[:, i] = (full(q + e) - r) / h * sg[i]
        A, g = J.T @ J, J.T @ r; ok = False
        for _ in range(6):
            dx = -np.linalg.solve(A + lam * np.diag(np.diag(A)), g); qn = q + dx * sg
            if n > 7: qn[7] = min(max(qn[7], 0.02), 2.39); qn[8] = min(max(qn[8], 0.002), 6.99)
            try: rn = full(qn); cn = rn @ rn
            except Exception as err: cn = np.inf
            if cn < c: ok = True; break
            lam = max(lam, 1e-3) * 10
        if not ok: break
        gain = c - cn; q, r, c = qn, rn, cn; lam /= 10; tr.append(float(c))
        print(data, model, seed, it, round(c, 3), np.round(q[7:], 3), flush=True)
        if gain < 0.02: break
    v, d, D = vec(q, model)
    return {"data": data, "model": model, "seed": seed, "chi2": float(c), "recorded": ref, "start_chi2": float(c0), "trace": tr, "q": q.tolist(),
            "parts": {b: float(v[b] @ v[b]) for b in blocks}, "h_om_s8": d.tolist(), "D_l_2_10": D[2:11].tolist()}
if __name__ == "__main__":
    os.chdir(W); m.prepare(S / "data", W)
    for a in sys.argv[1:]:
        data, model, seed = a.split(":"); f = Path(__file__).parent / ("v5_fits_W.json" if os.environ.get("LOWL") == "W" else "v5_fits.json")
        t = time.time(); r = fit(data, model, int(seed)); r["seconds"] = time.time() - t
        import fcntl
        with open(W / "lock", "w") as L:
            fcntl.flock(L, fcntl.LOCK_EX)
            all_ = json.load(open(f)) if f.exists() else []
            all_ = [x for x in all_ if (x["data"], x["model"], x["seed"]) != (r["data"], r["model"], r["seed"])] + [r]
            json.dump(all_, open(f, "w"), indent=1)
        print("DONE", a, r["chi2"], r["recorded"], round(r["seconds"]), flush=True)
