#!/usr/bin/env python3
"""Verifier step 2: the kinetic-mixing criterion Z = 8 kappa f'^2 GB, by routes the builder did not use.

(A) Kantowski-Sachs minisuperspace = the exact Schwarzschild INTERIOR (the builder used Bianchi I / Kasner):
    velocity Hessian of (A, B, W), Schur complement for W, evaluated on the Schwarzschild interior.
(B) Static spherically symmetric reduction with r as the evolution variable, evaluated on the Schwarzschild
    EXTERIOR: coefficient of W'^2 after eliminating the metric 'velocities' (radial-gradient coefficient).
(C) Numbers: eps_kin, Z table, growth times, thresholds (own constants).
(D) Literature sanity check from memory: Z = 1 at a horizon in the Ripley-Pretorius normalisation.
"""
import json
import math
from pathlib import Path
import sympy as sp

res = {}
tau, x, th, ph, r, t = sp.symbols("tau x theta phi r t", real=True)
kap = sp.symbols("kappa", positive=True)
Mm = sp.symbols("M", positive=True)


def curv_scalars(g, X):
    n = len(X)
    gi = g.inv()
    Gam = [[[sp.simplify(sum(gi[a, d] * (g[d, b].diff(X[c]) + g[d, c].diff(X[b]) - g[b, c].diff(X[d])) for d in range(n)) / 2)
             for c in range(n)] for b in range(n)] for a in range(n)]
    R = sp.MutableDenseNDimArray.zeros(n, n, n, n)
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(c + 1, n):
                    e = sp.simplify(Gam[a][b][d].diff(X[c]) - Gam[a][b][c].diff(X[d]) + sum(Gam[a][c][k] * Gam[k][b][d] - Gam[a][d][k] * Gam[k][b][c] for k in range(n)))
                    R[a, b, c, d] = e
                    R[a, b, d, c] = -e
    Ric = sp.Matrix(n, n, lambda b, d: sum(R[a, b, a, d] for a in range(n)))
    Rs = sp.simplify(sum(gi[b, d] * Ric[b, d] for b in range(n) for d in range(n)))
    # diagonal metrics only below
    K = sum((g[a, a] * R[a, b, c, d]) ** 2 / (g[a, a] * g[b, b] * g[c, c] * g[d, d]) for a in range(n) for b in range(n) for c in range(n) for d in range(n))
    Ric2 = sum(Ric[a, b] ** 2 / (g[a, a] * g[b, b]) for a in range(n) for b in range(n))
    return sp.simplify(Rs ** 2 - 4 * Ric2 + K), Rs


# ------------------------------------------------------------------ (A) Kantowski-Sachs
N = sp.Function("N")(tau)
A = sp.Function("A")(tau)
B = sp.Function("B")(tau)
gKS = sp.diag(-N ** 2, A ** 2, B ** 2, B ** 2 * sp.sin(th) ** 2)
GB, Rs = curv_scalars(gKS, [tau, x, th, ph])
vol = N * A * B ** 2
Lam_GB = 8 * A.diff(tau) * (B.diff(tau) ** 2 / N ** 2 + 1) / N
res["KS: N A B^2 GB == d/dtau[8 Adot (Bdot^2/N^2 + 1)/N]"] = bool(sp.simplify(vol * GB - Lam_GB.diff(tau)) == 0)
L_EH = -2 * (2 * A.diff(tau) * B * B.diff(tau) + A * B.diff(tau) ** 2) / N + 2 * N * A
bd = 2 * (A.diff(tau) * B ** 2 + 2 * A * B * B.diff(tau)) / N
res["KS: N A B^2 R == L_EH + d/dtau(boundary)"] = bool(sp.simplify(vol * Rs - L_EH - bd.diff(tau)) == 0)

vA, vB, vW, a_, b_, n_, fp = sp.symbols("vA vB vW A B N fprime", real=True)
L = (-2 * (2 * vA * b_ * vB + a_ * vB ** 2) / n_ + 2 * n_ * a_) / (2 * kap) + a_ * b_ ** 2 * vW ** 2 / (2 * n_) - fp * vW * 8 * vA * (vB ** 2 / n_ ** 2 + 1) / n_
vel = [vA, vB, vW]
Hs = sp.Matrix(3, 3, lambda i, j: sp.diff(L, vel[i], vel[j]))
G2 = Hs[:2, :2]
mv = Hs[:2, 2]
Veff = sp.simplify(Hs[2, 2] - (mv.T * G2.inv() * mv)[0, 0])
# Schwarzschild interior: tau = T in (0, 2M): N^2 = 1/(2M/T - 1), A^2 = 2M/T - 1, B = T, W const (vW = 0)
T = sp.symbols("T", positive=True)
h = 2 * Mm / T - 1
sub = {n_: 1 / sp.sqrt(h), a_: sp.sqrt(h), b_: T, vA: sp.diff(sp.sqrt(h), T), vB: 1, vW: 0}
ratio = sp.simplify((Veff / (a_ * b_ ** 2 / n_)).subs(sub))
Zint = sp.simplify(1 - ratio)
res["KS Schwarzschild interior: V_eff/canonical"] = str(sp.factor(ratio))
res["KS interior: Z / (8 kappa f'^2 * 48 M^2/T^6)"] = str(sp.simplify(Zint / (8 * kap * fp ** 2 * 48 * Mm ** 2 / T ** 6)))

# ------------------------------------------------------------------ (B) static reduction, r as evolution variable
af = sp.Function("a")(r)
bf = sp.Function("b")(r)
cf = sp.Function("c")(r)
gS = sp.diag(-af ** 2, bf ** 2, cf ** 2, cf ** 2 * sp.sin(th) ** 2)
GBs, Rss = curv_scalars(gS, [t, r, th, ph])
vol_s = af * bf * cf ** 2
Lam_s = 8 * af.diff(r) * (cf.diff(r) ** 2 / bf ** 2 - 1) / bf
sgn = None
if sp.simplify(vol_s * GBs - Lam_s.diff(r)) == 0:
    sgn = +1
elif sp.simplify(vol_s * GBs + Lam_s.diff(r)) == 0:
    sgn = -1
res["static: a b c^2 GB == sgn * d/dr[8 a'(c'^2/b^2 - 1)/b], sgn"] = sgn
L_EH_s = 2 * (af * bf + af * cf.diff(r) ** 2 / bf + 2 * cf * af.diff(r) * cf.diff(r) / bf)
bd_s = -2 * (af.diff(r) * cf ** 2 + 2 * af * cf * cf.diff(r)) / bf
res["static: a b c^2 R == L_EH + d/dr(boundary)"] = bool(sp.simplify(vol_s * Rss - L_EH_s - bd_s.diff(r)) == 0)
pa, pc, pW, a0, b0, c0 = sp.symbols("pa pc pW a b c", real=True)
# static action density: sqrt(-g)[R/(2k) - W'^2/(2 b^2) - U + f GB]; f GB -> - f' W' * sgn * Lam_s
Ls = (2 * (a0 * b0 + a0 * pc ** 2 / b0 + 2 * c0 * pa * pc / b0)) / (2 * kap) - a0 * c0 ** 2 * pW ** 2 / (2 * b0) - sgn * fp * pW * 8 * pa * (pc ** 2 / b0 ** 2 - 1) / b0
vel = [pa, pc, pW]
Hs2 = sp.Matrix(3, 3, lambda i, j: sp.diff(Ls, vel[i], vel[j]))
G2 = Hs2[:2, :2]
mv = Hs2[:2, 2]
Veff_s = sp.simplify(Hs2[2, 2] - (mv.T * G2.inv() * mv)[0, 0])
Af = 1 - 2 * Mm / r
sub = {a0: sp.sqrt(Af), b0: 1 / sp.sqrt(Af), c0: r, pa: sp.diff(sp.sqrt(Af), r), pc: 1, pW: 0}
ratio_s = sp.simplify((Veff_s / (-a0 * c0 ** 2 / b0)).subs(sub))
res["static Schwarzschild exterior: radial-gradient coefficient / canonical"] = str(sp.factor(ratio_s))
res["static exterior: Z / (8 kappa f'^2 * 48 M^2/r^6)"] = str(sp.simplify((1 - ratio_s) / (8 * kap * fp ** 2 * 48 * Mm ** 2 / r ** 6)))

# ------------------------------------------------------------------ (C) numbers
HBARC = 197.3269804e-15  # MeV m
Gn, c = 6.67430e-11, 2.99792458e8
MSUN = 1.98847e30
W0, lam = 859.0, 1.05
rho_c = lam * W0 ** 4 / 4 * 1.602176634e-13 / HBARC ** 3      # J/m^3
kappa = 8 * math.pi * Gn / c ** 4
ell = math.sqrt(3 / (kappa * rho_c))
eps = 4 / (lam * (W0 / HBARC) ** 2 * ell ** 2)
mW = math.sqrt(2 * lam) * W0
num = {"ell_km": ell / 1e3, "eps_kin": eps, "m_W_MeV": mW, "u(Z=1), s=1": math.sqrt(eps / 8)}
# sqrt(xi) in metres for s = 1: xi = lam W0^2 ell^4/24 with W0 in 1/m
num["sqrt(xi)_m"] = math.sqrt(lam * (W0 / HBARC) ** 2 * ell ** 4 / 24)
num["sqrt(xi)_kpc"] = num["sqrt(xi)_m"] / 3.0857e19
# independent evaluation of Z directly in SI (no use of the u-shortcut): Z = 8 kappa f'^2 GB, f' = xi W0 (energy^(1/2) units)
# kappa [1/(J/m)] ; f'^2 = xi^2 W0^2 with W0^2 in J/m: W0^2 [MeV^2] -> (W0/HBARC)^2 [1/m^2] * (hbar c) [J m]
hbarc_J = 1.602176634e-13 * HBARC
xi_m2 = lam * (W0 / HBARC) ** 2 * ell ** 4 / 24                      # m^2
W0sq_Jm = (W0 / HBARC) ** 2 * hbarc_J                                # J/m
places = {"Earth surface": (5.9722e24, 6.371e6), "LAGEOS-II": (5.9722e24, 12.163e6), "Moon orbit": (5.9722e24, 3.844e8),
          "Sun surface": (MSUN, 6.957e8), "NS surface 1.4/12km": (1.4 * MSUN, 12e3),
          "horizon 3": (3 * MSUN, None), "horizon 10": (10 * MSUN, None), "horizon 1e6": (1e6 * MSUN, None), "horizon M87* 6.5e9": (6.5e9 * MSUN, None)}
tab = {}
for name, (Mk, rm) in places.items():
    rs = 2 * Gn * Mk / c ** 2
    if rm is None:
        rm = rs
    GBv = 12 * rs ** 2 / rm ** 6                 # = 48 (GM/c^2)^2/r^6
    Z = 8 * kappa * xi_m2 ** 2 * W0sq_Jm * GBv
    u = ell ** 2 * rs / rm ** 3
    Zu = 8 * u ** 2 / eps
    gt = 6.582119569e-22 / (mW / math.sqrt(Z - 1)) if Z > 1 else None
    tab[name] = {"u": u, "Z_direct_SI": Z, "Z_via_u": Zu, "growth_time_s": gt, "static shift 1-w^2 = u^2/2": u ** 2 / 2}
num["Z_table_s=1"] = tab
num["r(Z=1) Earth km"] = (ell ** 2 * 2 * Gn * 5.9722e24 / c ** 2 / math.sqrt(eps / 8)) ** (1 / 3) / 1e3
num["r(Z=1) Sun AU"] = (ell ** 2 * 2 * Gn * MSUN / c ** 2 / math.sqrt(eps / 8)) ** (1 / 3) / 1.496e11
# melt radii (decoupling) and thresholds
melt = {}
for s in (0.5, 1, 2, 4):
    um = math.sqrt(2 / s)
    row = {}
    for Ms in (3, 10, 1e6):
        rs = 2 * Gn * Ms * MSUN / c ** 2
        row[str(Ms)] = (ell ** 2 * rs / um) ** (1 / 3) / 1e3
    row["M_min_melt_inside_horizon_Msun"] = (ell / um ** 0.5) * c ** 2 / (2 * Gn) / MSUN
    row["M'/M (naive Misner-Sharp junction)"] = 1 - 1 / um
    melt[f"s={s}"] = row
num["melt_radius_km"] = melt
num["Hayward M_crit Msun (3 sqrt3/4 ell)"] = 3 * math.sqrt(3) / 4 * ell * c ** 2 / Gn / MSUN
res["numbers"] = num

# ------------------------------------------------------------------ (D) literature normalisation check (from memory)
# Ripley-Pretorius (shift-symmetric EdGB): S = int sqrt(-g) [R/2 - (dphi)^2/2 + 2 lambda phi GB], 8 pi G = 1  -> kappa = 1, f' = 2 lambda.
# Z at the horizon r = 2 m: 8 * (2 lambda)^2 * 48 m^2/(2m)^6 = 24 lambda^2/m^4 -> Z = 1 at lambda/m^2 = 0.204.
res["Z=1 at horizon in Ripley-Pretorius units: lambda/m^2"] = 1 / math.sqrt(24)
res["literature_note"] = ("from memory (arXiv not reachable): loss of hyperbolicity / no regular horizon in shift-symmetric EdGB sets in at lambda/m^2 ~ 0.2-0.3 "
                          "in these units; the criterion Z = 1 at the horizon gives 0.204. Not verified against the papers.")
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
