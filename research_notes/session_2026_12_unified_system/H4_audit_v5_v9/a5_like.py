"""A5. Exact CLASS likelihood (author's exact() of mcmc_v9.py) at the recorded best points.

Adds what the author does not tabulate: age, S8, f sigma8, the sign of the inferred dark-energy density,
local-ladder and S8 tensions, and the dependence of Delta chi2 on the nonlinear recipe.
Usage: a5_like.py main | nonlinear
"""
import json, sys, os, math
from pathlib import Path
from multiprocessing import Pool
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
CC = Path("/home/user/infosave2007/cuscuton-cycles/verification")
SC = Path(os.environ["AUDIT_SCRATCH"])   # folder with data/ and work_audit/
sys.dont_write_bytecode = True
sys.path[:0] = [str(CC), str(CC / "likelihood")]
import mcmc_v9 as m
WORK = SC / "work_audit"
rec = json.loads((CC / "data/v9_class_posteriors.json").read_text())["posteriors"]

def init():
    m.prepare(SC / "data", WORK)

def pvec(r):
    b = r["best"]
    p = np.zeros(10)
    for i, n in enumerate(m.NAMES[:9]):
        p[i] = b.get(n, 0.0)
    p[9] = r["delta0"] or 1.0
    return p

def late_extra(p, model, h, om):
    """age in Gyr, redshift where the inferred rho_de changes sign, Omega_de(z)."""
    or_ = m.v8.OMEGA_R_H2 / h**2
    N = np.linspace(-7, 0, 2001)
    fl = om * np.exp(-3 * N) + or_ * np.exp(-4 * N)
    if model == "lcdm":
        x = fl + 1 - om - or_
        sign = None; low = None
    else:
        N, x, col = m.late_table(om, h, p[7], max(p[8], 1e-3), p[9])
        rho = x - om * np.exp(-3 * N) - or_ * np.exp(-4 * N)
        neg = np.nonzero(rho < 0)[0]
        sign = float(math.expm1(-N[neg[-1]])) if len(neg) else None
        f = rho / x
        low = [float(f.min()), float(math.expm1(-N[f.argmin()])), float(rho[0])]
    age = np.trapezoid(1 / np.sqrt(x), N) + math.exp(1.5 * N[0]) / math.sqrt(om) * 2 / 3
    return {"age_Gyr": float(age * 977.792 / (100 * h)), "z_below_which_rho_de_positive": sign, "min_rho_de_over_3H2_at_z_and_plateau": low}

def run(job):
    i, extra = job
    r = rec[i]; p = pvec(r)
    v, d = m.exact(p, r["model"], extra=extra)
    use = m.used_blocks(r["data"])
    parts = {b: float(v[b] @ v[b]) for b in use}
    h, om, s8 = map(float, d)
    out = {"i": i, "model": r["model"], "delta0": r["delta0"], "data": r["data"], "chi2": sum(parts.values()), "recorded": r["chi2_min"], "parts": parts,
           "all_blocks": {b: float(v[b] @ v[b]) for b in m.BLOCKS},
           "h": h, "omega_m": om, "sigma8": s8, "S8": s8 * math.sqrt(om / 0.3), "extra": extra}
    out.update(late_extra(p, r["model"], h, om))
    print(i, r["model"], r["delta0"], r["data"], round(out["chi2"], 3), round(out["recorded"], 3), flush=True)
    return out

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "main":
        jobs = [(i, None) for i in range(len(rec))]
        name = "a5_like_main.json"
    else:
        idx = [i for i, r in enumerate(rec) if r["data"] in ("planck_desi", "planck_desi_desy5")]
        jobs = [(i, {"non_linear": nl}) for i in idx for nl in ("halofit", "none")]
        name = "a5_like_nonlinear.json"
    with Pool(2, init) as pool:
        res = pool.map(run, jobs, chunksize=1)
    json.dump(res, open(name, "w"), indent=1)
