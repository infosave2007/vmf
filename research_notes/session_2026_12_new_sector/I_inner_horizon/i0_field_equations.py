#!/usr/bin/env python3
"""I step 0: field equations of the curvature tower in double-null gauge, with matter.

Gauge: ds^2 = -e^{2 s} du dv + r^2 dOmega^2.  psi = (1 + 4 e^{-2s} r_u r_v)/r^2.
Claim (derived here, then checked against the Euler-Lagrange expressions of the 2D action of G, g_engine2d.py):

  curly-G_ab := -(2/r) h'(psi) (nabla_a nabla_b r - gamma_ab box r) - gamma_ab (3 h - 2 psi h')        (2D block)
  uu:  -(2/r) h' (r_uu - 2 s_u r_u) = 8 pi G T_uu
  vv:  -(2/r) h' (r_vv - 2 s_v r_v) = 8 pi G T_vv
  uv:   (2/r) h' r_uv + (e^{2s}/2)(3 h - 2 psi h') = 8 pi G T_uv
  angular: curly-G^theta_theta = 8 pi G T^theta_theta, with curly-G^theta_theta fixed by the 2D Bianchi identity
           nabla_a (r^2 curly-G^a_b) = 2 r r_b curly-G^theta_theta.

Checks are EXACT (rational arithmetic) on arbitrary off-shell polynomial r(u,v), s(u,v), for single orders h = psi^n, n = 1..NMAX.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "G_nonpolynomial_gravity"))
from g_engine2d import euler_lagrange_2d  # read-only reuse

T0 = time.time()
NMAX = 5
u, v = sp.symbols("u v")
res = {}

# ---------------------------------------------------------------- arbitrary off-shell background (rational polynomials)
R = sp.Rational
r_bg = R(13, 10) - R(3, 10) * u - R(2, 10) * v + R(1, 20) * u * v + R(7, 100) * u ** 2 - R(3, 100) * v ** 2 + R(1, 50) * u ** 2 * v
s_bg = R(1, 10) + R(3, 20) * u - R(1, 10) * v + R(1, 25) * u * v - R(1, 20) * u ** 2 + R(3, 50) * v ** 2 + R(1, 100) * u * v ** 2
E2 = 1 + 2 * s_bg + 2 * s_bg ** 2 + R(4, 3) * s_bg ** 3        # stands for e^{2s}: any positive function; s_u := E2_u/(2 E2) below
pt = {u: R(1, 3), v: R(1, 7)}


def candidates(hfun, rr, EE):
    """closed-form candidate tensors for a given h, on background r, e^{2s} = EE.  Returns dict of expressions."""
    su, sv = sp.diff(EE, u) / (2 * EE), sp.diff(EE, v) / (2 * EE)
    ru, rv = sp.diff(rr, u), sp.diff(rr, v)
    psi = (1 + 4 * ru * rv / EE) / rr ** 2
    x = sp.Symbol("x")
    h, hp = hfun(x), sp.diff(hfun(x), x)
    H, Hp = h.subs(x, psi), hp.subs(x, psi)
    Guu = -(2 / rr) * Hp * (sp.diff(rr, u, 2) - 2 * su * ru)
    Gvv = -(2 / rr) * Hp * (sp.diff(rr, v, 2) - 2 * sv * rv)
    Guv = (2 / rr) * Hp * sp.diff(rr, u, v) + EE / 2 * (3 * H - 2 * psi * Hp)
    # mixed components X^a_b = r^2 G^a_b, gamma^{uv} = -2/EE
    Xu_u = rr ** 2 * (-2 / EE) * Guv
    Xv_u = rr ** 2 * (-2 / EE) * Guu
    div_u = sp.diff(Xu_u, u) + sp.diff(Xv_u, v) + 2 * sv * Xv_u
    Gthth = div_u / (2 * rr * ru)
    Xv_v = rr ** 2 * (-2 / EE) * Guv
    Xu_v = rr ** 2 * (-2 / EE) * Gvv
    div_v = sp.diff(Xv_v, v) + sp.diff(Xu_v, u) + 2 * su * Xu_v
    Gthth2 = div_v / (2 * rr * rv)
    return {"uu": Guu, "vv": Gvv, "uv": Guv, "thth_from_b=u": Gthth, "thth_from_b=v": Gthth2, "psi": psi}


chk = {}
for n in range(1, NMAX + 1):
    bg = {"A": sp.Integer(0), "B": -E2 / 2, "C": sp.Integer(0), "R": r_bg}
    E = euler_lagrange_2d(n, bg, lambda e: sp.diff(e, u), lambda e: sp.diff(e, v), simp=lambda e: e)
    Ev = {k: sp.nsimplify(val.subs(pt)) for k, val in E.items()}
    c = candidates(lambda x: x ** n, r_bg, E2)
    cv = {k: sp.nsimplify(val.subs(pt)) for k, val in c.items()}
    EEv, rv_ = E2.subs(pt), r_bg.subs(pt)
    out = {
        "E_A/(r^2 e^{-2s} G_vv)": str(sp.nsimplify(Ev["A"] / (rv_ ** 2 / EEv * cv["vv"]))),
        "E_C/(r^2 e^{-2s} G_uu)": str(sp.nsimplify(Ev["C"] / (rv_ ** 2 / EEv * cv["uu"]))),
        "E_B/(r^2 e^{-2s} G_uv)": str(sp.nsimplify(Ev["B"] / (rv_ ** 2 / EEv * cv["uv"]))),
        "E_R/(r e^{2s} G^th_th[b=u])": str(sp.nsimplify(Ev["R"] / (rv_ * EEv * cv["thth_from_b=u"]))),
        "E_R/(r e^{2s} G^th_th[b=v])": str(sp.nsimplify(Ev["R"] / (rv_ * EEv * cv["thth_from_b=v"]))),
    }
    chk[n] = out
    print(n, out, round(time.time() - T0, 1), flush=True)
res["check_vs_g_engine2d (exact rational ratios, must be n-independent constants)"] = chk
res["check_statement"] = ("E_A = 2 r^2 e^{-2s} G_vv, E_C = 2 r^2 e^{-2s} G_uu, E_B = -4 r^2 e^{-2s} G_uv, E_R = 2 r e^{2s} G^theta_theta expected "
                          "(n-independent). The two Bianchi evaluations (b = u, b = v) of G^theta_theta must agree off shell.")

# ---------------------------------------------------------------- closed form of the angular equation, general h, on generic jets
# jet calculus: symbols r, s and their derivatives; h, h1, h2, h3 = h and its psi-derivatives
Q = sp.Symbol("Q")                                              # Q := 4 pi G
Duu, Dvv, Tuu, Tvv, Tth = sp.symbols("D_uu D_vv T_uu T_vv Tth")  # D_uu := r_uu - 2 s_u r_u ; Tth := T^theta_theta
J = {}


def jv(name, i, j):
    key = (name, i, j)
    if key not in J:
        J[key] = sp.Symbol(name + ("_" + "u" * i + "v" * j if i + j else ""))
    return J[key]


for nm in ("r", "s"):
    for i in range(4):
        for j in range(4):
            jv(nm, i, j)
rr, ss = jv("r", 0, 0), jv("s", 0, 0)
ru, rv, ruu, rvv, ruv = jv("r", 1, 0), jv("r", 0, 1), jv("r", 2, 0), jv("r", 0, 2), jv("r", 1, 1)
su, sv, suv = jv("s", 1, 0), jv("s", 0, 1), jv("s", 1, 1)
H0, H1, H2, H3 = sp.symbols("h h1 h2 h3")
P = sp.Symbol("psi")
psi_j = (1 + 4 * sp.exp(-2 * ss) * ru * rv) / rr ** 2


def Dtot(e, d):
    out = 0
    items = list(J.items())
    for (nm, i, j), sym in items:
        if e.has(sym):
            out += sp.diff(e, sym) * (jv(nm, i + 1, j) if d == 0 else jv(nm, i, j + 1))
    dpsi = sum(sp.diff(psi_j, sym) * (jv(nm, i + 1, j) if d == 0 else jv(nm, i, j + 1)) for (nm, i, j), sym in items if psi_j.has(sym))
    out += (sp.diff(e, H0) * H1 + sp.diff(e, H1) * H2 + sp.diff(e, H2) * H3) * dpsi
    return out


EEj = sp.exp(2 * ss)
Guu_j = -(2 / rr) * H1 * (ruu - 2 * su * ru)
Gvv_j = -(2 / rr) * H1 * (rvv - 2 * sv * rv)
Guv_j = (2 / rr) * H1 * ruv + EEj / 2 * (3 * H0 - 2 * psi_j * H1)
Xu_u, Xv_u = rr ** 2 * (-2 / EEj) * Guv_j, rr ** 2 * (-2 / EEj) * Guu_j
th_u = (Dtot(Xu_u, 0) + Dtot(Xv_u, 1) + 2 * sv * Xv_u) / (2 * rr * ru)
Xv_v, Xu_v = rr ** 2 * (-2 / EEj) * Guv_j, rr ** 2 * (-2 / EEj) * Gvv_j
th_v = (Dtot(Xv_v, 1) + Dtot(Xu_v, 0) + 2 * su * Xu_v) / (2 * rr * rv)
res["angular: Bianchi b=u minus b=v (0 = consistent, general h)"] = str(sp.simplify(th_u - th_v))
th_s = sp.simplify(th_u.subs({ruu: Duu + 2 * su * ru, rvv: Dvv + 2 * sv * rv}))
res["angular_Gthth_general_h"] = str(th_s)
print("G^th_th =", th_s, flush=True)
trial = (4 * sp.exp(-2 * ss) / rr) * H1 * (ruv + rr * suv) + (8 * sp.exp(-4 * ss) / rr ** 3) * H2 * (Duu * Dvv - ruv ** 2) \
        - 4 * sp.exp(-2 * ss) * H2 * psi_j * ruv / rr * 2 + (3 * H0 - 2 * psi_j * H1) * 0
res["angular_trial_residual (informative only)"] = str(sp.simplify(th_s - trial))

# solve the angular equation for s_uv:  G^th_th = 8 pi G T^th_th = 2 Q Tth
sol = sp.solve(sp.Eq(th_s, 2 * Q * Tth), suv)
assert len(sol) == 1
suv_gen = sp.simplify(sol[0])
res["s_uv_general_h_off_shell"] = str(suv_gen)
# on shell (T_uv = 0): D_uu = -Q r T_uu/h1, D_vv = -Q r T_vv/h1, r_uv = -(r e^{2s}/4)(3h - 2 psi h1)/h1
ruv_on = -(rr * sp.exp(2 * ss) / 4) * (3 * H0 - 2 * P * H1) / H1
on = {Duu: -Q * rr * Tuu / H1, Dvv: -Q * rr * Tvv / H1, ruv: ruv_on}
suv_on = sp.simplify(suv_gen.subs(on))
res["s_uv_on_shell_general_h"] = str(suv_on)
ell = sp.Symbol("ell", positive=True)
gh = {H0: P / (1 - ell ** 2 * P), H1: 1 / (1 - ell ** 2 * P) ** 2, H2: 2 * ell ** 2 / (1 - ell ** 2 * P) ** 3}
suv_GH = suv_on.subs(gh)
# eliminate r_u r_v in favour of psi:  r_u = (psi r^2 - 1) e^{2s}/(4 r_v)
suv_GH_psi = sp.simplify(suv_GH.subs(ru, (P * rr ** 2 - 1) * sp.exp(2 * ss) / (4 * rv)))
res["s_uv_GH_on_shell"] = str(suv_GH_psi)
print("s_uv (GH, on shell) =", suv_GH_psi, flush=True)
eps = 1 - ell ** 2 * P
claim = sp.exp(2 * ss) * (1 / (4 * rr ** 2) - P * (1 - 6 * ell ** 2 * P + 3 * ell ** 4 * P ** 2) / 4 + P * (1 - 3 * ell ** 2 * P) / 4 * 0) \
        + ru * rv / rr ** 2 * 0 + Q * Tth * sp.exp(2 * ss) * eps ** 2 / 2 + 4 * Q ** 2 * ell ** 2 * sp.exp(-2 * ss) * eps ** 3 * Tuu * Tvv
res["s_uv_GH minus trial closed form (informative)"] = str(sp.simplify(suv_GH_psi - claim))
suv_GR = sp.simplify(suv_on.subs({H0: P, H1: 1, H2: 0}).subs(P, psi_j))
gr_known = sp.exp(2 * ss) / (4 * rr ** 2) + ru * rv / rr ** 2 - Q * Tth * sp.exp(2 * ss) / 2   # scalar: Tth = 2 e^{-2s} phi_u phi_v, i.e. -4 pi G phi_u phi_v
res["s_uv_GR_limit"] = str(suv_GR)
res["s_uv_GR_limit_minus_textbook (0 expected)"] = str(sp.simplify(suv_GR - gr_known))
res["GH flux-flux coefficient d^2 s_uv/dT_uu dT_vv"] = str(sp.simplify(sp.diff(suv_GH_psi, Tuu, Tvv)))
res["GH s_uv at T = 0"] = str(sp.factor(sp.simplify(suv_GH_psi.subs({Tuu: 0, Tvv: 0, Tth: 0}))))
res["GH s_uv coefficient of Tth"] = str(sp.simplify(sp.diff(suv_GH_psi, Tth)))
res["GH r_uv on shell"] = str(sp.simplify(ruv_on.subs(gh)))

# ---------------------------------------------------------------- mass equation
Mv = Dtot(rr ** 3 * H0 / 2, 1)
Mv_on = sp.simplify(Mv.subs({rvv: Dvv + 2 * sv * rv}).subs({Dvv: -Q * rr * Tvv / H1, ruv: -(rr * sp.exp(2 * ss) / 4) * (3 * H0 - 2 * psi_j * H1) / H1}))
res["mass_equation M_v on shell (T_uv = 0)"] = str(Mv_on)
res["mass_equation expected"] = "-2 Q r^2 e^{-2s} T_vv r_u  (Q = 4 pi G), i.e. dM/dv = -8 pi G r^2 e^{-2s} T_vv r_u; same with u <-> v"
res["mass_equation residual"] = str(sp.simplify(Mv_on + 2 * Q * rr ** 2 * sp.exp(-2 * ss) * Tvv * ru))

# ---------------------------------------------------------------- curvature invariants of the 4D metric in terms of 2D data
# sectional curvatures: K2 (2D Gauss curvature; R_2D = 2 K2), psi (angular), and the mixed block S^a_b = -nabla^a nabla_b r / r.
# Riemann^2 = 4 K2^2 + 4 psi^2 + 8 S^a_b S^b_a ;  Ricci: R_ab = K2 gamma_ab + 2 S_ab,  R^th_th = psi + tr S.
K2 = 4 * sp.exp(-2 * ss) * suv                      # Gaussian curvature of -e^{2s} du dv
S_uu, S_vv, S_uv = -Duu / rr, -Dvv / rr, -ruv / rr
SS = 2 * (4 * sp.exp(-4 * ss)) * (S_uu * S_vv + S_uv ** 2)     # S^a_b S^b_a = 2 (g^{uv})^2 (S_uu S_vv + S_uv^2), g^{uv} = -2 e^{-2s}
trS = 2 * (-2 * sp.exp(-2 * ss)) * S_uv
Kret = 4 * K2 ** 2 + 4 * psi_j ** 2 + 8 * SS
Ric2 = 2 * K2 ** 2 + 4 * K2 * trS + 4 * SS + 2 * (psi_j + trS) ** 2
Rsc = 2 * K2 + 4 * trS + 2 * psi_j
res["invariants_formulas"] = {"K2": "4 e^{-2s} s_uv", "tr S": "4 e^{-2s} r_uv / r", "S^a_b S^b_a": "8 e^{-4s} (D_uu D_vv + r_uv^2)/r^2",
                              "Kretschmann": "4 K2^2 + 4 psi^2 + 8 S.S", "R_mn R^mn": "2 K2^2 + 4 K2 trS + 4 S.S + 2 (psi + trS)^2", "R": "2 K2 + 4 trS + 2 psi"}
# check on static GH vacuum against the known Hayward Kretschmann: use f(r) = 1 - r^2 psi(r): K = f''^2 + 4 f'^2/r^2 + 4 (1-f)^2/r^4
rs, Ms = sp.symbols("r_s M_s", positive=True)
psiH = (2 * Ms / rs ** 3) / (1 + 2 * Ms * ell ** 2 / rs ** 3)
fH = 1 - rs ** 2 * psiH
K_static = sp.diff(fH, rs, 2) ** 2 + 4 * sp.diff(fH, rs) ** 2 / rs ** 2 + 4 * (1 - fH) ** 2 / rs ** 4
# in the static solution: K2 = -f''/2, trS = -f'/r, S.S = f'^2/(2 r^2)
K_mine = 4 * (sp.diff(fH, rs, 2) / 2) ** 2 + 4 * psiH ** 2 + 8 * sp.diff(fH, rs) ** 2 / (2 * rs ** 2)
res["static check: K formula minus textbook"] = str(sp.simplify(K_static - K_mine))
uu_ = sp.Symbol("u_", positive=True)
Ku = sp.simplify((K_static * ell ** 4).subs(Ms, uu_ * rs ** 3 / (2 * ell ** 2)))
res["GH static: ell^4 K as function of u"] = str(sp.factor(Ku))
res["GH static: ell^4 K at u -> infinity"] = str(sp.limit(Ku, uu_, sp.oo))
res["runtime_s"] = round(time.time() - T0, 1)
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in res if not k.startswith("check_vs")}, indent=1))
