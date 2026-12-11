#!/usr/bin/env python3
"""Task L, check 1 (COMPUTED_HERE): compare the 2D spherical Lagrangians of candidate G with the reduced Lagrangians
printed in the literature.

Sources (formulas typed in by hand from the TeX sources, nothing is imported from the downloaded files):
  [BCHM] arXiv:2509.19016, eq. label eq:znhorn  (Z_(n)^2d), eq:z1horn..eq:z5horn, eom_psi (h = psi + sum (2-n) alpha_n psi^n)
  [BCR]  arXiv:2602.16773, eq. labels eq:SHorndeskiSubclass, eq:HiFuncH, eq:BuildingBlocksnf, Sec. 4.1 (Hayward H_i)
  [G]    research_notes/session_2026_12_new_sector/G_nonpolynomial_gravity/g_engine2d.py, function L_density (core part)

Dictionary between notations (derived here):
  K2 (Gaussian curvature of the 2D metric) = R2d/2
  trS  = -eta,            eta = box(phi)/phi
  detS = (eta^2 - tau)/2, tau = (nabla nabla phi)^2/phi^2,   t_phi/phi^2 = (tau - eta^2)/2
  psi  = (1 - chi)/phi^2, chi = (d phi)^2
"""
import json
import math

import sympy as sp

K2, psi, trS, detS, p, R = sp.symbols("K2 psi trS detS p R", real=True)
R2d, eta, tau, chi, l = sp.symbols("R2d eta tau chi l", real=True)
out = {}


def G_core(n):
    """Core of g_engine2d.L_density(n) without sqrt(-gamma): copied formula."""
    P = 2 + p
    Ln = sp.ff(P, 2 * n - 2) * (2 * n * K2 * psi ** (n - 1) + (4 * n * (n - 1) * detS * psi ** (n - 2) if n >= 2 else 0)
                                + 2 * n * (P - 2 * n + 2) * trS * psi ** (n - 1) + (P - 2 * n + 2) * (P - 2 * n + 1) * psi ** n)
    dens = R ** (2 + p) * Ln
    return dens.subs(p, 0) if n == 1 else sp.diff(dens, p).subs(p, 0) / math.factorial(2 * n - 4)


def Z2d_BCHM(n):
    """arXiv:2509.19016 eq:znhorn with t_phi/phi^2 = (tau - eta^2)/2."""
    t = (tau - eta ** 2) / 2
    return ((2 * n - 4) * (2 * n - 3) * psi ** n + 2 * n * (2 * n - 4) * psi ** (n - 1) * eta
            + n * psi ** (n - 1) * R2d - 4 * n * (n - 1) * psi ** (n - 2) * t)


to_paper = {K2: R2d / 2, trS: -eta, detS: (eta ** 2 - tau) / 2}

# (a) n = 1 and n >= 3: G's L_n versus R^2 Z_(n)^2d / (2 - n)
res = {}
for n in [1, 3, 4, 5, 6, 7, 8]:
    g = sp.expand(G_core(n).subs(to_paper))
    b = sp.expand(R ** 2 * Z2d_BCHM(n) / (2 - n))
    res[n] = str(sp.simplify(g - b))
out["a_G_Ln_minus_R2_Z2d_over_(2-n)"] = res

# explicit eq:z3horn..z5horn of the paper against eq:znhorn (typing check)
t_ = (tau - eta ** 2) / 2
expl = {3: 6 * psi ** 3 + 12 * psi ** 2 * eta + 3 * psi ** 2 * R2d - 24 * psi * t_,
        4: 20 * psi ** 4 + 32 * psi ** 3 * eta + 4 * psi ** 3 * R2d - 48 * psi ** 2 * t_,
        5: 42 * psi ** 5 + 60 * psi ** 4 * eta + 5 * psi ** 4 * R2d - 80 * psi ** 3 * t_}
out["a2_znhorn_vs_explicit_z3_z4_z5"] = {n: str(sp.expand(expl[n] - Z2d_BCHM(n))) for n in expl}

# (b) n = 2: BCHM density is Gauss-Bonnet/2, its 2D reduction is 2 psi R2d - 8 t_phi/phi^2 (total derivative in 2D)
out["b_BCHM_Z2_2d"] = str(sp.expand(Z2d_BCHM(2)))

# BCR one-function theory with H = 6 psi^n:  H3 = (2/3)H', H2 = H - (2/3) psi H', H4 = -(1/6) psi Int H'/psi^2
def BCR_L(H):
    H3 = sp.Rational(2, 3) * sp.diff(H, psi)
    H2 = H - sp.Rational(2, 3) * psi * sp.diff(H, psi)
    H4 = -sp.Rational(1, 6) * psi * sp.integrate(sp.diff(H, psi) / psi ** 2, psi)
    return H2 - H3 * eta + H4 * R2d + 2 * sp.diff(H4, psi) * (eta ** 2 - tau), (H2, H3, H4)

res = {}
for n in [1, 3, 4, 5, 6]:
    Lb, _ = BCR_L(6 * psi ** n)
    g = sp.expand(G_core(n).subs(to_paper))
    res[n] = str(sp.simplify(g - sp.expand(R ** 2 * Lb)))
out["c_G_Ln_minus_R2_BCR_L(H=6psi^n)"] = res

# n = 2: BCR has H4 = -2 psi ln psi; G has ln R.  psi = (1 - chi)/R^2.
psi_pos = sp.Symbol("psi", positive=True)
Lb2, (H2_2, H3_2, H4_2) = BCR_L(6 * psi ** 2)
g2 = sp.expand(G_core(2).subs(to_paper))
Rp, chip = sp.symbols("R chi", positive=True)
diff2 = sp.expand((g2 - R ** 2 * Lb2).subs(R, Rp))
diff2 = diff2.subs(sp.log(psi), sp.log(1 - chip) - 2 * sp.log(Rp))
diff2 = sp.simplify(sp.expand(diff2))
# claim: diff2 = R^2 [ h4(chi)/R^2 * R2d - 2 h4'(chi) (eta^2 - tau) ]  with h4 = (1-chi)(6 + 2 ln(1-chi)), psi = (1-chi)/R^2
h4 = (1 - chip) * (6 + 2 * sp.log(1 - chip))
claim = h4 * R2d - 2 * sp.diff(h4, chip) * Rp ** 2 * (eta ** 2 - tau)
resid = sp.simplify(sp.expand(diff2.subs(psi, (1 - chip) / Rp ** 2) - claim))
out["d_n2_G_minus_BCR_equals_h4(chi)_Horndeski_term_residual"] = str(resid)
out["d_n2_BCR_H2_H3_H4"] = [str(H2_2), str(H3_2), str(sp.simplify(H4_2))]
out["d_n2_note"] = ("a Horndeski term with h2 = h3 = 0 and h4 = h4(chi) has alpha = beta = 0 in the notation of "
                    "arXiv:2602.16773 eqs. eq:Alpha, eq:Beta, i.e. it does not contribute to the field equations")

# (e) direct Euler-Lagrange check that the term  sqrt(-q) [h4(chi) R2d - 2 h4'(chi)((box phi)^2 - (nabla nabla phi)^2)]
#     is trivial on static configurations q = -N(r)^2 f(r) dt^2 + dr^2/f(r), phi = phi(r)  (three free functions)
r = sp.Symbol("r", positive=True)
N = sp.Function("N")(r)
f = sp.Function("f")(r)
ph = sp.Function("phi")(r)
gtt, grr = -N ** 2 * f, 1 / f
sq = N  # sqrt(-q)
# 2D Ricci scalar of -A dt^2 + B dr^2 with A = N^2 f, B = 1/f
A_, B_ = N ** 2 * f, 1 / f
R2 = sp.simplify(-(1 / sp.sqrt(A_ * B_)) * sp.diff(sp.diff(A_, r) / sp.sqrt(A_ * B_), r))
# Hessian of phi(r): nabla_r nabla_r phi = phi'' - Gamma^r_rr phi', nabla_t nabla_t phi = -Gamma^r_tt phi'
Grrr = sp.diff(grr, r) / (2 * grr)
Grtt = -sp.diff(gtt, r) / (2 * grr)
Hrr = sp.diff(ph, r, 2) - Grrr * sp.diff(ph, r)
Htt = -Grtt * sp.diff(ph, r)
Mtt, Mrr = Htt / gtt, Hrr / grr  # mixed components
box = Mtt + Mrr
hess2 = Mtt ** 2 + Mrr ** 2
ch = f * sp.diff(ph, r) ** 2
h4f = (1 - ch) * (6 + 2 * sp.log(1 - ch))
h4p = sp.diff((1 - chip) * (6 + 2 * sp.log(1 - chip)), chip).subs(chip, ch)
Ltriv = sq * (h4f * R2 - 2 * h4p * (box ** 2 - hess2))


def EL(L, q):
    e = sp.diff(L, q) - sp.diff(sp.diff(L, sp.diff(q, r)), r) + sp.diff(sp.diff(L, sp.diff(q, r, 2)), r, 2)
    return sp.simplify(e)


out["e_EL_of_h4(chi)_term_static_N_f_phi"] = {str(q.func): str(EL(Ltriv, q)) for q in (N, f, ph)}

# sanity of the 2D Ricci scalar formula against arXiv:2602.16773 eq:BuildingBlocksnf (phi = r)
R2_paper = -sp.diff(f, r, 2) - (2 * f * sp.diff(N, r, 2) + 3 * sp.diff(f, r) * sp.diff(N, r)) / N
out["e_R2d_formula_minus_paper"] = str(sp.simplify(R2 - R2_paper))
eta_paper = (N * sp.diff(f, r) + f * sp.diff(N, r)) / (r * N)
tau_paper = (sp.diff(f, r) ** 2 * N ** 2 + 2 * f * sp.diff(f, r) * N * sp.diff(N, r) + 2 * f ** 2 * sp.diff(N, r) ** 2) / (2 * r ** 2 * N ** 2)
sub_r = {sp.Derivative(ph, (r, 2)): 0, sp.Derivative(ph, r): 1, ph: r}
out["e_eta_minus_paper"] = str(sp.simplify((box / ph).subs(sub_r).doit() - eta_paper))
out["e_tau_minus_paper"] = str(sp.simplify((hess2 / ph ** 2).subs(sub_r).doit() - tau_paper))

# (f) Hayward functions of arXiv:2602.16773 Sec. 4.1 and their expansion in l^2: order l^(2(n-1)) must be H = 6 psi^n
Hh = 6 * psi_pos / (1 - l ** 2 * psi_pos)
H3h = sp.simplify(sp.Rational(2, 3) * sp.diff(Hh, psi_pos))
H2h = sp.simplify(Hh - sp.Rational(2, 3) * psi_pos * sp.diff(Hh, psi_pos))
H4_paper = 1 - l ** 2 * psi_pos / (1 - l ** 2 * psi_pos) + 2 * l ** 2 * psi_pos * sp.log((1 - l ** 2 * psi_pos) / psi_pos)
# defining ODE: H3 = 4 H4 - 4 psi H4'
out["f_Hayward_H2_minus_paper"] = str(sp.simplify(H2h - 2 * psi_pos * (1 - 3 * l ** 2 * psi_pos) / (1 - l ** 2 * psi_pos) ** 2))
out["f_Hayward_H3_minus_paper"] = str(sp.simplify(H3h - 4 / (1 - l ** 2 * psi_pos) ** 2))
out["f_Hayward_H4_ODE_residual"] = str(sp.simplify(H3h - 4 * H4_paper + 4 * psi_pos * sp.diff(H4_paper, psi_pos)))
ser = sp.series(H4_paper + 2 * l ** 2 * psi_pos * sp.log(psi_pos), l, 0, 12).removeO()
coef = {}
for n in range(2, 7):
    c = sp.simplify(ser.coeff(l, 2 * (n - 1)) / psi_pos ** (n - 1))
    coef[n] = str(c)
out["f_Hayward_H4_series_coeff_of_(l^2 psi)^(n-1)_without_log"] = coef
out["f_expected"] = "n >= 3: -n/(n-2) (same as tower term H = 6 psi^n); n = 2: -1 (a term prop. to psi, i.e. pure Gauss-Bonnet) plus -2 l^2 psi ln psi"

# (g) zero-over-zero by inspection, using arXiv:2602.16773 eq:IRTraceless3 and the denominator
#     I_C2 I_R2C + 2 I_Rhat2 I_C3 on warped products; Omega = R2d + 2 eta + 2 psi
Om = R2d + 2 * eta + 2 * psi
Sig = R2d ** 2 / 4 - R2d * psi - 2 * eta ** 2 + 4 * tau + psi ** 2
I_C2, I_C3 = Om ** 2 / 3, Om ** 3 / 18
I_R2C = -Om * ((eta ** 2 - 2 * tau) + Sig / 3)
I_R3 = -sp.Rational(3, 2) * R2d * eta ** 2 + 3 * R2d * tau + 3 * eta ** 2 * psi - 6 * tau * psi
den = sp.factor(sp.expand(I_C2 * I_R2C + 2 * Sig * I_C3))
out["g_denominator_factorized"] = str(den)
out["g_I_Rhat3_factorized"] = str(sp.factor(I_R3))
out["g_on_single_function_static(tau=eta^2/2)"] = {"denominator": str(sp.simplify(den.subs(tau, eta ** 2 / 2))),
                                                    "I_Rhat3": str(sp.simplify(I_R3.subs(tau, eta ** 2 / 2)))}
# FLRW: q = -dT^2 + a^2 dx^2/(1-k x^2), phi = a x :  Omega must vanish (conformally flat)
T, x, k = sp.symbols("T x k", real=True)
a = sp.Function("a")(T)
gTT, gxx = -1, a ** 2 / (1 - k * x ** 2)
phi_F = a * x
coords = (T, x)
gm = sp.diag(gTT, gxx)
gi = gm.inv()
Gam = [[[sum(gi[i, m] * (sp.diff(gm[m, j], coords[kk]) + sp.diff(gm[m, kk], coords[j]) - sp.diff(gm[j, kk], coords[m]))
             for m in range(2)) / 2 for kk in range(2)] for j in range(2)] for i in range(2)]
Hess = sp.Matrix(2, 2, lambda i, j: sp.diff(phi_F, coords[i], coords[j]) - sum(Gam[m][i][j] * sp.diff(phi_F, coords[m]) for m in range(2)))
Mix = gi * Hess
eta_F = sp.simplify(Mix.trace() / phi_F)
tau_F = sp.simplify((Mix * Mix).trace() / phi_F ** 2)
chi_F = sp.simplify(sum(gi[i, i] * sp.diff(phi_F, coords[i]) ** 2 for i in range(2)))
psi_F = sp.simplify((1 - chi_F) / phi_F ** 2)
R2_F = sp.simplify(2 * sp.diff(a, T, 2) / a)  # Ricci scalar of -dT^2 + a^2 dy^2 (x-part is a reparametrization)
out["g_FLRW"] = {"psi": str(psi_F), "eta": str(eta_F), "tau": str(tau_F), "R2d": str(R2_F),
                 "Omega": str(sp.simplify(R2_F + 2 * eta_F + 2 * psi_F)),
                 "eta^2-2tau": str(sp.factor(sp.simplify(eta_F ** 2 - 2 * tau_F)))}

with open(__file__.replace(".py", ".json"), "w") as fh:
    json.dump(out, fh, indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
