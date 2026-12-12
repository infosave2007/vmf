#!/usr/bin/env python3
"""Own core-crust spinodal for the NVG-Bridge8 winner: numeric-Jacobian linear response (no repo imports).
K_ij(k) = dmu_i/dn_j at fixed fields + dmu_i/dX * dX/dn_j, dX/dn = -(J + k^2 D)^-1 dF/dn; + screened Coulomb on pp."""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import brentq
import own_rmf as o
fp = json.load(open(os.path.join(HERE, "c11_w_field.json")))["winner_params_recomputed"]
state = o.nvg_state_factory(fp)
ALPHA = 1 / 137.035999084
W0, lamW, gW, q = fp["W0_MeV"], fp["lam_W"], fp["g_W"], fp["q_phi"]
c2, b3, b4, b6 = fp["c2_MeV2"], fp["b3"], fp["b4"], fp["b6_MeV_minus2"]
gom, grho, zg, Lv, mrho, gs = fp["g_omega"], fp["g_rho"], fp["zeta_g"], fp["Lambda_v"], fp["m_rho_MeV"], fp["g_s_ch"]
cLV = 2 * Lv * gom**2 * grho**2; zA = zg * q**4
MN = o.MN

def F(X, n):
    W, P, A, r = X; n_p, n_n = n
    M = gW * W - P
    kp = (3 * math.pi**2 * n_p) ** (1 / 3); kn = (3 * math.pi**2 * n_n) ** (1 / 3)
    ns = o.kin(kp, M)[2] + o.kin(kn, M)[2]
    return np.array([lamW * W * (W * W - W0 * W0) + gW * ns - q * q * W * A * A,
                     c2 * P + b3 * MN * P**2 + b4 * P**3 + b6 * P**5 - ns,
                     (q * q * W * W + zA * A * A + cLV * r * r) * A - gom * (n_p + n_n),
                     (mrho**2 + cLV * A * A) * r - 0.5 * grho * (n_p - n_n)])
def MU(X, n):
    W, P, A, r = X; n_p, n_n = n
    M = gW * W - P
    kp = (3 * math.pi**2 * n_p) ** (1 / 3); kn = (3 * math.pi**2 * n_n) ** (1 / 3)
    return np.array([math.hypot(kp, M) + gom * A + 0.5 * grho * r, math.hypot(kn, M) + gom * A - 0.5 * grho * r])
def jac(f, x, rel=1e-6):
    x = np.array(x, float); cols = []
    for i in range(len(x)):
        h = rel * max(abs(x[i]), 1e-3); xp = x.copy(); xm = x.copy(); xp[i] += h; xm[i] -= h
        cols.append((f(xp) - f(xm)) / (2 * h))
    return np.array(cols).T
D = np.diag([1.0, 1.0 / gs**2, 1.0, 1.0])

def analyse(nf, ks=np.linspace(5, 140, 136)):
    b = o.beta_point(state, nf); n = nf * o.HC3
    npn = np.array([b["xp"] * n, (1 - b["xp"]) * n])
    st = state(npn[0], npn[1])
    X = np.array([st["W"], st["Phi"], st["A0"], st["rho0"]])
    assert np.max(np.abs(F(X, npn)) / np.array([1e8, 1e7, 1e8, 1e8])) < 1e-8
    J = jac(lambda x: F(x, npn), X); Fn = jac(lambda nn: F(X, nn), npn)
    muX = jac(lambda x: MU(x, npn), X); mun = jac(lambda nn: MU(X, nn), npn)
    def K(k):
        dX = -np.linalg.solve(J + k * k * D, Fn)
        Km = mun + muX @ dX
        return 0.5 * (Km + Km.T)
    ke = (3 * math.pi**2 * npn[0]) ** (1 / 3); mue = math.hypot(ke, o.ME)
    # electrons only screening, as in repo (muons absent below ~0.128 fm^-3)
    kTF2 = 4 * ALPHA / math.pi * ke * mue
    K0 = K(0.0)
    # cross-check K0 against direct finite differences of mu from full re-solved states
    def mu_full(nn):
        s = state(nn[0], nn[1], guess=list(X[:3])); return np.array([s["mu_p"], s["mu_n"]])
    Kfd = jac(mu_full, npn, rel=1e-4)
    lam_nuc = float(np.min(np.linalg.eigvalsh(K0)))
    Kth = K0.copy(); Kth[0, 0] += math.pi**2 / (ke * mue)          # + dmu_e/dn_e (charge-neutral thermodynamic method)
    lam_ther_e = float(np.min(np.linalg.eigvalsh(Kth)))
    eig = []
    for k in ks:
        Kk = K(k); Kk[0, 0] += 4 * math.pi * ALPHA / (k * k + kTF2); eig.append(float(np.min(np.linalg.eigvalsh(Kk))))
    i = int(np.argmin(eig))
    return dict(n=nf, xp=b["xp"], P=b["P"], lam_nucleon_only=lam_nuc, lam_thermo_with_electrons=lam_ther_e, lam_dyn=eig[i], k_opt=float(ks[i]),
                K0_vs_fd=float(np.max(np.abs(K0 - 0.5 * (Kfd + Kfd.T))) / np.max(np.abs(Kfd))))
OUT = {}
grid = [analyse(float(nf)) for nf in np.linspace(0.02, 0.13, 23)]
OUT["grid"] = grid
for g in grid: print({k: (round(float(v), 7)) for k, v in g.items()})
for key in ("lam_nucleon_only", "lam_thermo_with_electrons", "lam_dyn"):
    # uppermost sign change (unstable below, stable above) = core-crust transition from the core side
    br = None
    for a, b_ in zip(grid[:-1], grid[1:]):
        if a[key] < 0 <= b_[key]: br = (a["n"], b_["n"])
    if br is None:
        OUT[key] = {"no_upper_sign_change_in_0.02_0.13": True}; print(key, "no sign change"); continue
    nt = brentq(lambda nf: analyse(nf)[key], br[0], br[1], xtol=1e-6)
    OUT[key] = analyse(nt)
    print(key, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in OUT[key].items()})
OUT["repo_values"] = {"n_t_ther_repo_nucleon_only": 0.08901577, "n_t_dyn_repo": 0.07847775, "k_opt_repo_MeV": 62.0, "P_t_dyn_repo": 0.455128}
json.dump(OUT, open(os.path.join(HERE, "c14_spinodal_own.json"), "w"), indent=1, default=float)
