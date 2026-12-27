"""Q6. Strong screening fits of V8 (Planck 2018 + DESI DR2 + supernovae, CAMB, author's code) with the frozen value of phi of the new point.
Usage: c1_fits.py phi_frozen"""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
CC = Path(os.environ.get("CUSCUTON_VERIF", "/home/user/infosave2007/cuscuton-cycles/verification"))
sys.path[:0] = [str(CC), str(CC / "likelihood")]
import math  # noqa: E402
import numpy as np  # noqa: E402
import fit_v8 as f  # noqa: E402

PHI = float(sys.argv[1])
OLD = f.v8.PHI_FREEZE
data = Path(os.environ["UNI_SCRATCH"]) / "data"
f.load_planck(data / next(iter(f.SOURCES)))
f.load_supernovae(data)
rec = json.loads((CC / "data/v8_likelihood_fits.json").read_text())["fits"]
out = {"phi_frozen_old": OLD, "phi_frozen_new": PHI, "rows": []}
sc = np.array([*f.STEP, 0.15, 0.15])
for d0, data_name in [(d, n) for d in (1.0, 0.3) for n in f.COMBINATIONS]:
    r = next(x for x in rec if x["data"] == data_name and x["model"] == "strong_screening" and x["delta0"] == d0)
    base = next(x for x in rec if x["data"] == data_name and x["model"] == "lcdm")
    x0 = np.array([100 * r["h"], r["omega_b_h2"], r["omega_c_h2"], r["n_s"], r["A_s_1e9"], r["tau"], 1.0, r["c_de"], math.log(r["x_s_over_x0"])])
    res = lambda u: f.residuals(x0 + u * sc, "strong_screening", data_name, d0)  # noqa: E731
    jac = lambda u: np.column_stack([(res(u + 0.15 * e) - res(u - 0.15 * e)) / 0.3 for e in np.eye(9)])  # noqa: E731
    f.v8.PHI_FREEZE = OLD
    v = res(np.zeros(9))
    control = float(v @ v)
    f.v8.PHI_FREEZE = PHI
    v = res(np.zeros(9))
    same = float(v @ v)
    # start: the slope of ln V at the frozen value is kept
    slope = lambda p: (lambda V: V[1] / V[0])(f.v8.v4.make_periodic_hbb_potential(V_DE=1.0, c_de=1.0)(p))  # noqa: E731
    u0 = np.zeros(9)
    u0[7] = x0[7] * (slope(OLD) / slope(PHI) - 1) / sc[7]
    u, nfev = u0, 0
    r_ = res(u)
    for _ in range(3):   # Gauss-Newton, the Jacobian is renewed at most three times
        J, start = jac(u), float(r_ @ r_)
        nfev += 18
        for _ in range(4):
            step = -np.linalg.lstsq(J, r_, rcond=None)[0]
            new = res(u + step)
            nfev += 1
            if float(new @ new) > float(r_ @ r_) - 1e-3:
                break
            u, r_ = u + step, new
        if start - float(r_ @ r_) < 0.05:
            break
    p = x0 + u * sc
    late = f.late_solution("strong_screening", p, d0)
    w = lambda z: float(np.interp(-math.log1p(z), late["N"], late["w"]))  # noqa: E731
    row = {"data": data_name, "delta0": d0, "chi2_recorded": r["chi2"], "chi2_old_phi_control": control, "chi2_new_phi_old_parameters": same, "chi2_new_phi_refitted": float(r_ @ r_),
           "delta_chi2_vs_lcdm_old": r["chi2"] - base["chi2"], "delta_chi2_vs_lcdm_new": float(r_ @ r_) - base["chi2"], "c_de": [r["c_de"], float(abs(p[7]))], "x_s_over_x0": [r["x_s_over_x0"], float(math.exp(p[8]))],
           "h": [r["h"], float(p[0] / 100)], "omega_m": [r["omega_m"], float((p[1] + p[2] + f.M_NU / 93.14) / (p[0] / 100)**2)], "w0_new": w(0), "w1_new": w(1), "nfev": nfev}
    out["rows"].append(row)
    print(json.dumps(row), flush=True)
    Path(__file__).with_name("c1_fits.json").write_text(json.dumps(out, indent=1))
