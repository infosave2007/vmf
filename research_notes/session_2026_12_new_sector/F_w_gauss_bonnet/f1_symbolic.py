#!/usr/bin/env python3
"""F_w_gauss_bonnet step 1: symbolic identities of the W-Gauss-Bonnet sector (sympy).

Conventions (declared.json): signature (-,+,+,+), kappa = 8 pi G,
  L = R/(2 kappa) - (1/2)(dW)^2 - U(W) + f(W) GB,   f(W) = -(xi/2) W^2,   U = lambda (W^2 - W0^2)^2/4.
"""
from __future__ import annotations

import json
from pathlib import Path

import sympy as sp

OUT = Path(__file__).with_suffix(".json")
res: dict = {}


# ----------------------------------------------------------------------------- curvature helper
def curvature(g, X):
    n = len(X)
    gi = g.inv()
    Gam = [[[sum(gi[a, d] * (sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(n)) / 2
             for c in range(n)] for b in range(n)] for a in range(n)]
    Gam = [[[sp.simplify(Gam[a][b][c]) for c in range(n)] for b in range(n)] for a in range(n)]

    def riem(a, b, c, d):  # R^a_{bcd}
        e = sp.diff(Gam[a][b][d], X[c]) - sp.diff(Gam[a][b][c], X[d])
        e += sum(Gam[a][c][k] * Gam[k][b][d] - Gam[a][d][k] * Gam[k][b][c] for k in range(n))
        return e

    Rup = [[[[sp.simplify(riem(a, b, c, d)) for d in range(n)] for c in range(n)] for b in range(n)] for a in range(n)]
    Rdn = [[[[sp.simplify(sum(g[a, k] * Rup[k][b][c][d] for k in range(n))) for d in range(n)] for c in range(n)] for b in range(n)] for a in range(n)]
    Ric = sp.Matrix(n, n, lambda b, d: sp.simplify(sum(Rup[a][b][a][d] for a in range(n))))
    Rs = sp.simplify(sum(gi[b, d] * Ric[b, d] for b in range(n) for d in range(n)))
    return Gam, Rup, Rdn, Ric, Rs


def invariants_diag(g, X):
    """GB, Kretschmann, Ricci^2, R for a DIAGONAL metric (fast contraction)."""
    n = len(X)
    Gam, Rup, Rdn, Ric, Rs = curvature(g, X)
    gi = [1 / g[i, i] for i in range(n)]
    K = sum(Rdn[a][b][c][d] ** 2 * gi[a] * gi[b] * gi[c] * gi[d] for a in range(n) for b in range(n) for c in range(n) for d in range(n))
    R2 = sum(Ric[a, b] ** 2 * gi[a] * gi[b] for a in range(n) for b in range(n))
    GB = sp.simplify(Rs ** 2 - 4 * R2 + K)
    return GB, sp.simplify(K), sp.simplify(R2), Rs, (Gam, Rup, Rdn, Ric)


t, r, th, ph = sp.symbols("t r theta phi", positive=True)
M, ell, kap = sp.symbols("M ell kappa", positive=True)

# 1. de Sitter (flat slicing), H = 1/ell
a_dS = sp.exp(t / ell)
g = sp.diag(-1, a_dS ** 2, a_dS ** 2, a_dS ** 2)
xx, yy, zz = sp.symbols("x y z")
GB, K, R2, Rs, _ = invariants_diag(g, [t, xx, yy, zz])
res["GB_deSitter"] = str(GB)
assert sp.simplify(GB - 24 / ell ** 4) == 0
res["K_deSitter"] = str(K)

# 2. Schwarzschild and Schwarzschild-de Sitter
for name, A in (("Schwarzschild", 1 - 2 * M / r), ("SdS", 1 - 2 * M / r - r ** 2 / ell ** 2)):
    g = sp.diag(-A, 1 / A, r ** 2, r ** 2 * sp.sin(th) ** 2)
    GB, K, R2, Rs, _ = invariants_diag(g, [t, r, th, ph])
    res[f"GB_{name}"] = str(sp.factor(GB))
    res[f"K_{name}"] = str(sp.factor(K))
    if name == "Schwarzschild":
        u = ell ** 2 * 2 * M / r ** 3
        assert sp.simplify(GB * ell ** 4 / 12 - u ** 2) == 0
        res["identity_GB_ell4_over_12_equals_u2_on_Schwarzschild"] = True
    else:
        assert sp.simplify(GB - (48 * M ** 2 / r ** 6 + 24 / ell ** 4)) == 0
        res["GB_SdS_equals_48M2_r6_plus_24_ell4"] = True

# 3. FLRW
a = sp.Function("a")(t)
g = sp.diag(-1, a ** 2, a ** 2, a ** 2)
GB, K, R2, Rs, _ = invariants_diag(g, [t, xx, yy, zz])
H = sp.diff(a, t) / a
assert sp.simplify(GB - 24 * H ** 2 * (sp.diff(H, t) + H ** 2)) == 0
res["GB_FLRW"] = "24 H^2 (Hdot + H^2)"

# 4. static perfect-fluid sphere: GB in terms of m(r), rho, p (TOV used for Phi', p')
Phi = sp.Function("Phi")(r)
m = sp.Function("m")(r)
rho = sp.Function("rho")(r)
p = sp.Function("p")(r)
g = sp.diag(-sp.exp(2 * Phi), 1 / (1 - 2 * m / r), r ** 2, r ** 2 * sp.sin(th) ** 2)
GB, K, R2, Rs, _ = invariants_diag(g, [t, r, th, ph])
dPhi = (m + 4 * sp.pi * r ** 3 * p) / (r * (r - 2 * m))
dm = 4 * sp.pi * r ** 2 * rho
dp = -(rho + p) * dPhi
rules = [(sp.Derivative(Phi, (r, 2)), sp.diff(dPhi, r)), (sp.Derivative(Phi, r), dPhi), (sp.Derivative(m, r), dm), (sp.Derivative(p, r), dp)]


def on_shell(e):
    for _ in range(3):
        for lhs, rhs in rules:
            e = e.subs(lhs, rhs)
        e = e.doit()
    return sp.simplify(e)


GBs = on_shell(GB)
mm, rr_, pp = sp.symbols("m_ rho_ p_")
GBs_sym = sp.simplify(GBs.subs({m: mm, rho: rr_, p: pp}))
cand = 48 * (mm - sp.Rational(4, 3) * sp.pi * r ** 3 * rr_) ** 2 / r ** 6 - sp.Rational(4, 3) * (8 * sp.pi) ** 2 * rr_ * (rr_ + 3 * pp)
res["GB_static_fluid_sphere"] = str(sp.factor(GBs_sym))
res["GB_static_fluid_equals_Weyl2_minus_(4/3)k2_rho(rho+3p)"] = bool(sp.simplify(GBs_sym - cand) == 0)
if not res["GB_static_fluid_equals_Weyl2_minus_(4/3)k2_rho(rho+3p)"]:
    res["GB_static_fluid_minus_candidate"] = str(sp.factor(sp.simplify(GBs_sym - cand)))
# centre: m = 4 pi r^3 rho/3
cen = sp.simplify(GBs_sym.subs(mm, sp.Rational(4, 3) * sp.pi * r ** 3 * rr_))
res["GB_centre"] = str(sp.factor(cen))
assert sp.simplify(cen + sp.Rational(4, 3) * (8 * sp.pi) ** 2 * rr_ * (rr_ + 3 * pp)) == 0
res["GB_centre_equals_minus_4over3_kappa2_rho_(rho+3p)"] = True

# ----------------------------------------------------------------------------- 5. scalar equation, bootstrap, F(GB)
W, W0, lam, xi, Gs = sp.symbols("W W0 lambda xi G", real=True)
U = lam * (W ** 2 - W0 ** 2) ** 2 / 4
f = -xi * W ** 2 / 2
Veff = U - f * Gs  # static homogeneous: L = -U + f G
m2_0 = sp.simplify(sp.diff(Veff, W, 2).subs(W, 0))
res["m_eff2_at_W0=0"] = str(m2_0)
assert sp.simplify(m2_0 - (-lam * W0 ** 2 + xi * Gs)) == 0
res["eta_equals_2_xi_for_Phi=W/sqrt2"] = True  # -(eta/2)|Phi|^2 G = -(eta/4) W^2 G = -(xi/2) W^2 G
s = sp.symbols("s", positive=True)
xi_boot = s * lam * W0 ** 2 * ell ** 4 / 24
res["xi_bootstrap"] = "xi = s lambda W0^2 ell^4/24; s >= 1 from m_eff^2(W=0) >= 0 at GB_dS = 24/ell^4; s = 1 marginal"
assert sp.simplify((m2_0.subs({xi: xi_boot, Gs: 24 / ell ** 4})) - lam * W0 ** 2 * (s - 1)) == 0
# tracking minimum
Wstar2 = sp.solve(sp.diff(Veff, W) / W, W ** 2)[0]
gsym = sp.symbols("g", real=True)
q_track = sp.simplify(Wstar2.subs(xi, xi_boot).subs(Gs, 24 * gsym / (s * ell ** 4)) / W0 ** 2)
res["tracking_w2"] = str(q_track)  # 1 - g
rho_c = lam * W0 ** 4 / 4
F_eff = sp.simplify((-Veff).subs(W, sp.sqrt(Wstar2)).subs(xi, xi_boot).subs(Gs, 24 * gsym / (s * ell ** 4)) / rho_c)
res["F_of_GB_over_rho_c_unmelted(g<1)"] = str(sp.expand(F_eff))  # g^2 - 2 g
assert sp.simplify(F_eff - (gsym ** 2 - 2 * gsym)) == 0
res["F_of_GB_over_rho_c_melted(g>=1)"] = "-1"
# de Sitter points of R/(2k)+F(G): 3H^2/kappa = G F_G - F (units ell = 1, rho_c = 1, kappa = 3): H^2 = g F_g - F
Hh = sp.symbols("H", positive=True)
eq_unmelted = sp.Eq(Hh ** 2, (gsym * sp.diff(gsym ** 2 - 2 * gsym, gsym) - (gsym ** 2 - 2 * gsym)).subs(gsym, s * Hh ** 4))
solH = sp.solve(eq_unmelted, Hh)
res["dS_points_unmelted_branch"] = {"H_ell": [str(x) for x in solH], "g": "s^(-1/3) (exists only for s >= 1; coincides with the melted point g = 1 at s = 1)"}
res["dS_melted_branch"] = "H ell = 1, g = s (self-consistent only for s >= 1)"
res["bootstrap_summary"] = ("s < 1: no de Sitter core exists (melted point has m^2 < 0; unmelted branch needs g > 1); s = 1: exactly one, marginal (m^2 = 0);"
                            " s > 1: two de Sitter states (melted H = 1/ell, and partially melted H = s^(-1/3)/ell with w^2 = 1 - s^(-1/3))")

# ----------------------------------------------------------------------------- 6. reduced Lagrangians
# static: ds^2 = -a(r)^2 dt^2 + b(r)^2 dr^2 + c(r)^2 dOmega^2
af = sp.Function("a")(r)
bf = sp.Function("b")(r)
cf = sp.Function("c")(r)
g = sp.diag(-af ** 2, bf ** 2, cf ** 2, cf ** 2 * sp.sin(th) ** 2)
GB, K, R2, Rs, _ = invariants_diag(g, [t, r, th, ph])
sqrtg = af * bf * cf ** 2
Lam_static = 8 * sp.diff(af, r) * (sp.diff(cf, r) ** 2 / bf ** 2 - 1) / bf
chk = sp.simplify(sqrtg * GB - sp.diff(Lam_static, r))
res["static_sqrtg_GB_is_d/dr_of_8a'(c'^2/b^2-1)/b"] = bool(chk == 0)
if chk != 0:
    chk2 = sp.simplify(sqrtg * GB + sp.diff(Lam_static, r))
    res["static_sign_flipped"] = bool(chk2 == 0)
# EH reduced: sqrtg R = L_EH + total derivative, L_EH = 2 [ a b + a c'^2/b + 2 c a' c'/b ]
L_EH_static = 2 * (af * bf + af * sp.diff(cf, r) ** 2 / bf + 2 * cf * sp.diff(af, r) * sp.diff(cf, r) / bf)
tot = sp.simplify(sqrtg * Rs - L_EH_static)
# should be a total derivative: d/dr[-2 (a' c^2 + 2 a c c')/b]
td = sp.diff(-2 * (sp.diff(af, r) * cf ** 2 + 2 * af * cf * sp.diff(cf, r)) / bf, r)
res["static_EH_reduction_ok"] = bool(sp.simplify(tot - td) == 0)

# Bianchi I: ds^2 = -N^2 dt^2 + sum a_i^2 dx_i^2
N = sp.Function("N")(t)
a1, a2, a3 = [sp.Function(f"a{i}")(t) for i in (1, 2, 3)]
g = sp.diag(-N ** 2, a1 ** 2, a2 ** 2, a3 ** 2)
GB, K, R2, Rs, _ = invariants_diag(g, [t, xx, yy, zz])
sqrtg = N * a1 * a2 * a3
Lam_B = 8 * sp.diff(a1, t) * sp.diff(a2, t) * sp.diff(a3, t) / N ** 3
res["BianchiI_sqrtg_GB_is_d/dt_of_8 a1' a2' a3'/N^3"] = bool(sp.simplify(sqrtg * GB - sp.diff(Lam_B, t)) == 0)
L_EH_B = -2 * (sp.diff(a1, t) * sp.diff(a2, t) * a3 + sp.diff(a2, t) * sp.diff(a3, t) * a1 + sp.diff(a3, t) * sp.diff(a1, t) * a2) / N
td = sp.diff(2 * (sp.diff(a1, t) * a2 * a3 + a1 * sp.diff(a2, t) * a3 + a1 * a2 * sp.diff(a3, t)) / N, t)
res["BianchiI_EH_reduction_ok"] = bool(sp.simplify(sqrtg * Rs - L_EH_B - td) == 0)

# ----------------------------------------------------------------------------- 7. FLRW constraint: no bounce
# L = (1/kappa)(-3 a adot^2/N) + a^3 (Wdot^2/(2N) - N U) - f'(W) Wdot 8 adot^3/N^3 - N a^3 rho_m
Nn, A_, Ad, Wd, Wv, rhom, Uv, fp = sp.symbols("N a adot Wdot W rho_m U fprime", real=True)
L_F = (-3 * A_ * Ad ** 2 / Nn) / kap + A_ ** 3 * (Wd ** 2 / (2 * Nn) - Nn * Uv) - fp * Wd * 8 * Ad ** 3 / Nn ** 3 - Nn * A_ ** 3 * rhom
cons = sp.simplify(sp.diff(L_F, Nn).subs(Nn, 1) / A_ ** 3)
Hs = sp.symbols("H", real=True)
cons = sp.simplify(cons.subs(Ad, Hs * A_))
res["FLRW_constraint"] = str(sp.Eq(sp.expand(cons), 0)) + "   i.e. 3H^2/kappa = rho_m + Wdot^2/2 + U - 24 H^3 fdot  (fdot = f' Wdot)"
at_H0 = sp.simplify(cons.subs(Hs, 0))
res["FLRW_constraint_at_H=0"] = str(sp.Eq(at_H0, 0))
res["no_bounce_identity"] = ("at H = 0 the Gauss-Bonnet term drops out (it enters as H^3 fdot): 0 = rho_m + Wdot^2/2 + U(W) with every term >= 0,"
                             " so H = 0 is impossible at any positive density. No flat-FLRW bounce for any f(W) and any s.")

# ----------------------------------------------------------------------------- 8. kinetic (velocity-Hessian) matrix, Bianchi I + W
v1, v2, v3, vW = sp.symbols("p1 p2 p3 Wdot", real=True)
b1, b2, b3 = sp.symbols("a1 a2 a3", positive=True)
epsc = sp.symbols("epsilon_c", positive=True)  # canonical kinetic coefficient (=1 physically)
L_B = -(v1 * v2 * b3 + v2 * v3 * b1 + v3 * v1 * b2) / kap + b1 * b2 * b3 * epsc * vW ** 2 / 2 - 8 * fp * vW * v1 * v2 * v3
vel = [v1, v2, v3, vW]
Hess = sp.Matrix(4, 4, lambda i, j: sp.diff(L_B, vel[i], vel[j]))
Hess1 = Hess.subs({b1: 1, b2: 1, b3: 1})
grav = Hess1[:3, :3]
mvec = Hess1[:3, 3]
Veff_kin = sp.simplify(Hess1[3, 3] - (mvec.T * grav.inv() * mvec)[0, 0])
res["BianchiI_effective_W_kinetic_coefficient"] = str(sp.factor(Veff_kin))
# vacuum Kasner constraint p1p2+p2p3+p3p1 = 0 ; FLRW p1=p2=p3=H
V_FLRW = sp.simplify(Veff_kin.subs({v1: Hs, v2: Hs, v3: Hs}))
res["FLRW_effective_W_kinetic_coefficient"] = str(V_FLRW)
beta_ = sp.symbols("beta")
res["FLRW_effective_W_kinetic_coefficient_in_beta=8 kappa H fdot"] = str(sp.simplify(V_FLRW.subs(vW, beta_ / (8 * kap * Hs * fp))))  # eps + 96 kappa f'^2 H^4 (enhanced, healthy)
p3_vac = sp.solve(v1 * v2 + v2 * v3 + v3 * v1, v3)[0]
V_Kasner = sp.simplify(Veff_kin.subs(vW, 0).subs(v3, p3_vac))
EE = sp.simplify((v1 * v2) ** 2 + (v2 * v3) ** 2 + (v3 * v1) ** 2).subs(v3, p3_vac)
res["Kasner_effective_W_kinetic_coefficient_minus_(eps-64 kappa f'^2 E_ij E_ij)"] = str(sp.simplify(V_Kasner - (epsc - 64 * kap * fp ** 2 * EE)))
res["general_formula"] = "V_eff = eps_c + 64 kappa f'^2 [ (kappa rho)^2/6 - E_ij E^ij ]  (rho from the constraint sum p_i p_j = kappa rho; E_ij = anisotropic (Weyl) part)"
gen = epsc + 64 * kap * fp ** 2 * (sp.Rational(1, 2) * (v1 * v2 + v2 * v3 + v3 * v1) ** 2 - ((v1 * v2) ** 2 + (v2 * v3) ** 2 + (v3 * v1) ** 2))
assert sp.simplify(Veff_kin.subs(vW, 0) - gen) == 0
res["V_eff_for_fdot->0"] = "eps_c + 64 kappa f'^2 [ (1/2)(sum_{i<j} p_i p_j)^2 - sum_{i<j} (p_i p_j)^2 ]  (exact when 8 kappa fdot p_i << 1; the exact expression is BianchiI_effective_W_kinetic_coefficient)"
res["det_Hessian_sign"] = str(sp.factor(sp.simplify(Hess1.det())))

# ----------------------------------------------------------------------------- 9. WKB mixing on Schwarzschild
# orthonormal frame components of Riemann for Schwarzschild: E = (M/r^3) diag(-2, 1, 1) (r, theta, phi), B = 0
e = sp.symbols("e", positive=True)  # M/r^3
om, q1, q2, q3 = sp.symbols("omega q_r q_theta q_phi", real=True)
E = sp.diag(-2 * e, e, e)
eta = sp.diag(-1, 1, 1, 1)
Rf = sp.MutableDenseNDimArray.zeros(4, 4, 4, 4)
for i in range(3):
    for j in range(3):
        Rf[0, i + 1, 0, j + 1] = E[i, j]
        Rf[i + 1, 0, j + 1, 0] = E[i, j]
        Rf[0, i + 1, j + 1, 0] = -E[i, j]
        Rf[i + 1, 0, 0, j + 1] = -E[i, j]
for i in range(3):
    for j in range(3):
        for k in range(3):
            for l in range(3):
                val = 0
                for mI in range(3):
                    for nI in range(3):
                        val += -sp.LeviCivita(i, j, mI) * sp.LeviCivita(k, l, nI) * E[mI, nI]
                Rf[i + 1, j + 1, k + 1, l + 1] = val
# check Ricci-flat and Kretschmann = 48 e^2
Ricf = sp.Matrix(4, 4, lambda b, d: sum(eta[a_, a_] * Rf[a_, b, a_, d] for a_ in range(4)))
assert Ricf == sp.zeros(4, 4)
Kf = sum(Rf[a_, b_, c_, d_] ** 2 * eta[a_, a_] * eta[b_, b_] * eta[c_, c_] * eta[d_, d_] for a_ in range(4) for b_ in range(4) for c_ in range(4) for d_ in range(4))
assert sp.simplify(Kf - 48 * e ** 2) == 0
kup = [om, q1, q2, q3]  # contravariant components k^a (k^0 = omega)
S = sp.Matrix(4, 4, lambda mu, nu: sum(Rf[mu, al, nu, be] * kup[al] * kup[be] for al in range(4) for be in range(4)))
SS = sp.factor(sp.simplify(sum(S[mu, nu] ** 2 * eta[mu, mu] * eta[nu, nu] for mu in range(4) for nu in range(4))))
k2 = -om ** 2 + q1 ** 2 + q2 ** 2 + q3 ** 2
res["WKB_S.S_general"] = str(SS)
SS_rad = sp.factor(SS.subs({q2: 0, q3: 0}))
SS_tan = sp.factor(SS.subs({q1: 0, q3: 0}))
res["WKB_S.S_radial_k"] = str(SS_rad)
res["WKB_S.S_tangential_k"] = str(SS_tan)
assert sp.simplify(SS_rad - 6 * e ** 2 * (om ** 2 - q1 ** 2) ** 2) == 0
assert sp.simplify(SS_tan - 6 * e ** 2 * (om ** 4 + om ** 2 * q2 ** 2 + q2 ** 4)) == 0
res["WKB_dispersion"] = ("delta W after integrating out the graviton (de Donder, L_mix = f' dW 4 S^{mn} h_mn, S_mn = Rbar_{m a n b} k^a k^b):"
                         " (k^2)^2 + m^2 k^2 - 64 kappa f'^2 S.S = 0.  At rest: omega^2 (1 - Z) = m^2 with Z = 64 kappa f'^2 E_ij E^ij = 8 kappa f'^2 GB"
                         " (same as the Bianchi-I Hessian). Radial k: k^2 (1 - Z) + m^2 = 0. Tangential k, Z >> 1:"
                         " omega^4 + omega^2 q^2 + q^4 = (m^2/Z)(q^2 - omega^2) -> omega^2 = q^2 exp(+-2 pi i/3) at large q: complex, growth rate (sqrt3/2) q.")
# tangential roots, numeric illustration for Z = 1e6 (units m = 1)
Zs, msq, Om, qq = sp.symbols("Z m2 Omega q", real=True)
disp_tan = (qq ** 2 - Om) ** 2 + msq * (qq ** 2 - Om) - Zs * (Om ** 2 + Om * qq ** 2 + qq ** 4)
roots = sp.solve(disp_tan, Om)
ill = {}
for qv in (0.0, 1e-4, 1e-3, 1e-2, 1.0):
    ill[str(qv)] = [str(sp.N(rt.subs({Zs: 1e6, msq: 1.0, qq: qv}), 6)) for rt in roots]
res["WKB_tangential_omega2_roots_Z=1e6_m=1"] = ill
disp_rad = sp.solve((qq ** 2 - Om) * (1 - Zs) + msq, Om)
res["WKB_radial_omega2"] = str(disp_rad)

OUT.write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, "=", v)
