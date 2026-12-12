#!/usr/bin/env python3
"""B6 6.6 extra: (a) accuracy of the v0.3.1 k-space CSL quadrature for large dx/r_c and R/r_c;
(b) all components of the Johnson gradient-noise tensor from direct Biot-Savart integration.
Usage: python -B q2_qdeco_extra.py <src-dir>"""
import json, math, sys, warnings
from pathlib import Path
import numpy as np
from scipy.integrate import quad
sys.path.insert(0, sys.argv[1])
from qdeco_bench import decoherence as D
MN = 1.67262192369e-27; rc = 1e-7
def F_own(R, d, rc):
    a2 = 1 / (4 * rc * rc)
    pdf = lambda s: 3 * (s / R) ** 2 * (1 - 0.75 * s / R + (s / R) ** 3 / 16) / R
    def K(s):
        x = 2 * s * d * a2
        ang = math.exp(-(s * s + d * d) * a2) * (1 + x * x / 6) if x < 1e-6 else (math.exp(-((s - d) ** 2) * a2) - math.exp(-((s + d) ** 2) * a2)) / (2 * x)
        return math.exp(-s * s * a2) - ang
    brk = sorted({p for p in (5 * rc, 12 * rc, d - 12 * rc, d - 5 * rc, d, d + 5 * rc, d + 12 * rc) if 0 < p < 2 * R})
    kn = [0.0] + brk + [2 * R]
    return sum(quad(lambda s: pdf(s) * K(s), lo, hi, epsrel=1e-11, epsabs=0, limit=400)[0] for lo, hi in zip(kn, kn[1:]))
rows = []
for alpha in (1.0, 10.0, 100.0, 1e3, 1e4):
    for beta in (10.0, 1e2, 1e3, 1e4, 1e5, 1e6):
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            pkg = D.csl_rate_hz(MN, alpha * rc, beta * rc, lam_s=1.0, r_c=rc)
        own = F_own(alpha * rc, beta * rc, rc)
        rows.append({"R/rc": alpha, "dx/rc": beta, "R_m": alpha * rc, "dx_m": beta * rc, "F_pkg": pkg, "F_own": own, "rel_diff": pkg / own - 1, "scipy_warning": bool(wl)})
out = {"csl_scan": rows, "csl_max_abs_rel_diff": max(abs(r["rel_diff"]) for r in rows), "csl_n_warn": sum(r["scipy_warning"] for r in rows), "csl_n": len(rows)}
# (b) gradient-noise tensor above a conducting half-space, one-sided PSD in units of mu0^2 sigma kT / (pi d^3).
# B_z is produced only by in-plane source currents and is not changed by the conduction return currents
# (their Biot-Savart field is a surface term n x grad(1/R) with n = z), so derivatives of B_z follow from direct
# Biot-Savart integration of white Johnson currents (S_J = 4 kT sigma, one-sided).  Outside the metal B is curl- and
# divergence-free, <Phi Phi'> = c [Z ln(Z + r) - r] with Z = z + z', which fixes the remaining components analytically.
def comp(name):
    def inner(z):
        def f(rho):
            R2 = rho * rho + z * z
            e = {"dBz/dx": 2 / R2**3 - 6 * rho**2 / R2**4 + 9 * rho**4 / R2**5,
                 "dBz/dz": 18 * z * z * rho * rho / R2**5}[name]
            return rho * math.pi * e
        return quad(f, 0, np.inf, epsrel=1e-10)[0]
    g = quad(inner, 1.0, np.inf, epsrel=1e-10)[0]      # d = 1
    return 4 * g / (16 * math.pi**2) * math.pi
# field noise check against Varpula-Poutanen / Henkel: S_Bz(one-sided) = mu0^2 sigma kT / (8 pi d)
bz = quad(lambda z: quad(lambda rho: rho * 2 * math.pi * rho * rho / (rho * rho + z * z) ** 3, 0, np.inf)[0], 1.0, np.inf)[0]
comps = {"dBz/dx (numeric Biot-Savart)": comp("dBz/dx"), "dBz/dz (numeric Biot-Savart)": comp("dBz/dz"),
         "dBx/dz (= dBz/dx, curl-free)": 1 / 32, "dBx/dx (harmonic structure)": 3 / 128, "dBx/dy (harmonic structure)": 1 / 128}
out["S_Bz_one_sided_coeff_in_mu0^2_sigma_kT/(pi d)"] = {"numeric": 4 * bz / (16 * math.pi**2) * math.pi, "literature_1/8": 0.125}
out["gradient_one_sided_coeff_in_mu0^2_sigma_kT/(pi d^3)"] = comps
out["frobenius_sum_all_9_components"] = 1 / 16 + 4 / 32 + 2 * 3 / 128 + 2 / 128
out["v0.3.1_coeff_one_sided (two-sided 3/16)"] = 3 / 8
out["v0.3.1_over_dBz/dx"] = (3 / 8) / (1 / 32)
out["v0.3.1_over_largest_single_component"] = (3 / 8) / (1 / 16)
out["v0.3.1_over_frobenius_sum"] = (3 / 8) / out["frobenius_sum_all_9_components"]
Path(__file__).with_name("q2_qdeco_extra.json").write_text(json.dumps(out, indent=2) + "\n")
for r in rows: print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items() if k in ("R/rc", "dx/rc", "F_pkg", "F_own", "rel_diff", "scipy_warning")})
print(json.dumps({k: out[k] for k in out if k != "csl_scan"}, indent=2))
