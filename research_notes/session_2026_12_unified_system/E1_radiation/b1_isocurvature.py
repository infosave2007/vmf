"""Extra check: quanta are not modulated by chi, the thermal radiation is. Fit of Planck 2018 + DESI DR2 (likelihood code of V8/V9, CLASS)
with Delta N_eff of free-streaming quanta, without and with the isocurvature that modulated reheating leaves in them.

zeta_gamma = zeta_nu = zeta_m = delta ln c/4, zeta_quanta = 0 (flat slicing after reheating). Hence for all free-streaming radiation
S_nu,gamma = 3 (zeta_nu,eff - zeta_gamma) = -3 zeta_gamma dN/N_tot, zeta = zeta_gamma (1 - f_q), and S_m,gamma = 0.
CLASS: curvature R = -zeta; mode nid has delta_nu = A, delta_gamma = -A R_nu/R_gamma, matter not perturbed, so S_nu,gamma = 3 A/(4 R_gamma)
and matter needs cdi = bi = -(3/4) A R_nu/R_gamma to stay adiabatic with photons. All modes fully correlated, same tilt.
Usage: b1_isocurvature.py  (UNI_SCRATCH/data, W for temporary files)
"""
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
CC = Path(os.environ.get("CUSCUTON_VERIF", "/home/user/infosave2007/cuscuton-cycles/verification"))
sys.path[:0] = [str(CC), str(CC / "likelihood")]
import numpy as np  # noqa: E402
import mcmc_v9 as m  # noqa: E402

m.prepare(Path(os.environ["UNI_SCRATCH"]) / "data", Path(os.environ["W"]))
USE = ("plik", "low_TT", "lensing", "desi_dr2", "priors")
STD = 3.044


def modes(dN, sign, ns):
    s = {"N_ur": 2.0308 + dN}
    if sign:
        n = STD + dN
        r = 0.22711 * n
        R_nu, R_g, f_q = r / (1 + r), 1 / (1 + r), 0.22711 * dN / (1 + r)
        S = 3 * dN / n / (1 - f_q)
        A = 4 / 3 * R_g * S
        cm = 0.75 * A * R_nu / R_g
        s.update({"ic": "ad,bi,cdi,nid", "f_nid": A, "f_cdi": cm, "f_bi": cm, "n_nid": ns, "n_cdi": ns, "n_bi": ns,
                  "c_ad_nid": sign, "c_ad_cdi": -sign, "c_ad_bi": -sign, "c_bi_cdi": 1.0, "c_bi_nid": -1.0, "c_cdi_nid": -1.0})
    return s


def residual(u, dN, sign, tail):
    p = np.zeros(10)
    p[:7] = m.CENTRE + u * m.WIDTH
    p[7:7 + len(tail)] = tail
    v, d = m.exact(p, "strong_screening" if tail else "lcdm", extra=modes(dN, sign, p[3]))
    return v, d


stack = lambda v: np.concatenate([v[b] for b in USE])  # noqa: E731


def fit(dN, sign, J, u, tail=()):
    """Gauss-Newton with one Jacobian; the chi2 quoted is that of the last exact point, the last step says how far from the minimum it can be."""
    v, d = residual(u, dN, sign, tail)
    best = None
    for _ in range(6):
        r = stack(v)
        chi = float(r @ r)
        step = -np.linalg.lstsq(J, r, rcond=None)[0]
        gain = float(r @ r - (r + J @ step) @ (r + J @ step))
        if best is None or chi < best[0]:
            best = (chi, u, v, d, gain)
        if gain < 0.01:
            break
        u = u + step
        v, d = residual(u, dN, sign, tail)
    chi, u, v, d, gain = best
    return {"dN": dN, "isocurvature_sign": sign, "chi2": chi, "expected_further_gain": gain, "parts": {b: float(v[b] @ v[b]) for b in USE}, "h": float(d[0]), "omega_m": float(d[1]),
            "n_s": float(m.CENTRE[3] + u[3] * m.WIDTH[3]), "u": u.tolist()}


if __name__ == "__main__":
    out = []
    u = np.zeros(7)
    J = np.column_stack([(stack(residual(0.5 * e, 0.0, 0, ())[0]) - stack(residual(-0.5 * e, 0.0, 0, ())[0])) for e in np.eye(7)])
    extra = [float(x) for x in sys.argv[1:]]   # further values, written to a second file
    todo = [(x, q) for x in extra for q in (0, 1)] or ((0.0, 0), (0.025, 0), (0.025, 1), (0.076, 0), (0.076, 1), (0.076, -1), (0.17, 0), (0.17, 1), (0.3, 0), (0.3, 1))
    for dN, sign in todo:
        r = fit(dN, sign, J, u)
        u = np.array(r["u"])
        out.append(r)
        print({k: v for k, v in r.items() if k != "u"}, flush=True)
        (Path(__file__).with_name("b1_isocurvature_more.json" if extra else "b1_isocurvature.json")).write_text(json.dumps(out, indent=1))
