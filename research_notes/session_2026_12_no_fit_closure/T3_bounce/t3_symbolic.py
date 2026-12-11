#!/usr/bin/env python3
"""T3 symbolic part: M1 (minisuperspace), M2 (covariant NEC), M3 (k-essence reduction).

Own code; no import from verification/.  Signature (+---).  Writes t3_symbolic.json.
"""
import json
from pathlib import Path

import sympy as sp

OUT = Path(__file__).resolve().parent / "t3_symbolic.json"
res = {}

# ---------------------------------------------------------------- M1
t = sp.symbols("t", real=True)
M, q, gw, gs, lam, W0, k = sp.symbols("M q_phi g_omega g_s lambda W0 k", real=True)
N = sp.Function("N")(t)
a = sp.Function("a")(t)
W = sp.Function("W")(t)
th = sp.Function("theta")(t)
A0 = sp.Function("A0")(t)
nB0 = sp.symbols("nB0", positive=True)          # comoving baryon number: n_B = nB0/a^3
rhof = sp.Function("rho_f")                      # adiabatic fluid energy rho_f(a, W) (radiation + nucleons)

U = lam*(W**2 - W0**2)**2/4
g0 = sp.diff(th, t) - q*A0
# sqrt(-g) = N a^3 ; g^00 = 1/N^2 ; R-term for FLRW with curvature k
L = (3*M**2*(-a*sp.diff(a, t)**2/N + k*N*a)
     + a**3*N*(sp.diff(W, t)**2/(2*N**2) + W**2*g0**2/(2*N**2) - U)
     - N*a**3*rhof(a, W)
     - gw*A0*nB0)                                 # sqrt(-g)(-g_omega A_0 J^0), J^0 = n_B/N, a^3 n_B = nB0

def EL(f):
    return sp.simplify(sp.diff(L, f) - sp.diff(sp.diff(L, sp.diff(f, t)), t))

EN, Ea, EW, Eth, EA = (EL(f) for f in (N, a, W, th, A0))
sub1 = {N: 1}
def on_lapse1(e):
    return sp.simplify(e.subs(sp.Derivative(N, t), 0).subs(N, 1).doit())

EN1, Ea1, EW1, EA1 = map(on_lapse1, (EN, Ea, EW, EA))
H = sp.diff(a, t)/a
Wd = sp.diff(W, t)
g0s = sp.symbols("g0")
rho_bos = Wd**2/2 + W**2*g0**2/2 + U
# Friedmann from lapse variation: EN1 = 0  <=>  3M^2(H^2 + k/a^2) = rho_tot
rho_tot = rho_bos + rhof(a, W)
fried_res = sp.simplify(EN1 - a**3*(3*M**2*(H**2 + k/a**2) - rho_tot))
# fluid pressure at fixed W: p_f = -d(a^3 rho_f)/d(a^3)
aa, ww = sp.symbols("aa ww", positive=True)
rf = rhof(aa, ww)
p_f = -(sp.diff(aa**3*rf, aa)/(3*aa**2))
rho_plus_p_f = sp.simplify(rf + p_f)               # = -(a/3) d rho_f/da
# Raychaudhuri: solve E_a for a'' and form dH/dt
add = sp.diff(a, t, 2)
add_sol = sp.solve(sp.Eq(Ea1, 0), add)[0]
Hdot = sp.simplify(add_sol/a - (sp.diff(a, t)/a)**2)
# eliminate H^2 with Friedmann (solve for a'^2)
ad2 = sp.solve(sp.Eq(3*M**2*(sp.Symbol("Hs") + k/a**2), rho_tot), sp.Symbol("Hs"))[0]*a**2
Hdot_on = sp.simplify(Hdot.subs(sp.diff(a, t)**2, ad2))
claimed = -(Wd**2 + W**2*g0**2 + rho_plus_p_f.subs({aa: a, ww: W}))/(2*M**2) + k/a**2
ray_res = sp.simplify(Hdot_on - claimed)
# Gauss constraint (A0 is auxiliary): q W^2 g0 = -g_omega n_B
gauss = sp.simplify(EA1)
res["M1_minisuperspace"] = {
    "Friedmann_residual": str(fried_res),
    "Raychaudhuri_residual_vs_claim": str(sp.simplify(ray_res)),
    "claim": "dH/dt = -(Wdot^2 + W^2 g0^2 + (rho+p)_fluid)/(2 M^2) + k/a^2",
    "fluid_rho_plus_p": str(rho_plus_p_f) + "  (= -(a/3) d rho_f/da at fixed comoving entropy and baryon number = T s + mu n >= 0)",
    "Gauss_constraint_EL_A0": str(gauss) + " = 0  ->  q_phi W^2 g0 = -g_omega n_B",
    "rho_total": "Wdot^2/2 + W^2 g0^2/2 + lambda(W^2-W0^2)^2/4 + rho_f >= 0 (every term non-negative)",
    "passed": bool(sp.simplify(ray_res) == 0 and fried_res == 0),
}
print("M1 Raychaudhuri residual:", sp.simplify(ray_res), "  Friedmann residual:", fried_res)

# ---------------------------------------------------------------- M2 covariant NEC
eta = sp.diag(1, -1, -1, -1)
Wv = sp.symbols("Wval", positive=True)
w = sp.symbols("w0:4", real=True)                  # partial_mu W
gg = sp.symbols("gv0:4", real=True)                # g_mu = d theta - q A
Ex, Ey, Ez, Bx, By, Bz = sp.symbols("E_x E_y E_z B_x B_y B_z", real=True)
F = sp.zeros(4, 4)                                  # F_{mu nu}, lower indices, (+---): F_{0i} = E_i, F_{ij} = -eps_ijk B_k
F[0, 1], F[0, 2], F[0, 3] = Ex, Ey, Ez
F[1, 2], F[2, 3], F[3, 1] = -Bz, -Bx, -By
F = F - F.T
Uv = sp.symbols("Uval", real=True)
etai = eta.inv()
F2 = sum(F[m, n]*F[r, s]*etai[m, r]*etai[n, s] for m in range(4) for n in range(4) for r in range(4) for s in range(4))
dW2 = sum(etai[m, n]*w[m]*w[n] for m in range(4) for n in range(4))
g2 = sum(etai[m, n]*gg[m]*gg[n] for m in range(4) for n in range(4))
Lag = dW2/2 + Wv**2*g2/2 - Uv - F2/4
T = sp.zeros(4, 4)
for m in range(4):
    for n in range(4):
        T[m, n] = (w[m]*w[n] + Wv**2*gg[m]*gg[n]
                   - sum(F[m, r]*F[n, s]*etai[r, s] for r in range(4) for s in range(4))
                   - eta[m, n]*Lag)
T00_check = sp.simplify(T[0, 0] - (sum(x**2 for x in w)/2 + Wv**2*sum(x**2 for x in gg)/2 + Uv
                                    + (Ex**2+Ey**2+Ez**2+Bx**2+By**2+Bz**2)/2))
# general null vector k = (1, n), |n| = 1 (spherical angles)
th_, ph_ = sp.symbols("th ph", real=True)
kv = [1, sp.sin(th_)*sp.cos(ph_), sp.sin(th_)*sp.sin(ph_), sp.cos(th_)]
Tkk = sp.expand(sum(T[m, n]*kv[m]*kv[n] for m in range(4) for n in range(4)))
kw = sum(kv[m]*w[m] for m in range(4))
kg = sum(kv[m]*gg[m] for m in range(4))
Ev = sp.Matrix([Ex, Ey, Ez]); Bv = sp.Matrix([Bx, By, Bz]); nv = sp.Matrix(kv[1:])
# Maxwell part of T_kk = |E|^2+|B|^2 - (n.E)^2 - (n.B)^2 - 2 n.(E x B)  = |E_perp + n x B|^2 >= 0 (vector form)
maxwell_sq = (Ev + nv.cross(Bv) - nv*(nv.dot(Ev))).dot(Ev + nv.cross(Bv) - nv*(nv.dot(Ev)))
nec_res = sp.simplify(sp.trigsimp(sp.expand(Tkk - (kw**2 + Wv**2*kg**2 + maxwell_sq))))
res["M2_covariant_NEC"] = {
    "T00_equals_positive_energy_residual": str(T00_check),
    "T_kk_minus_sum_of_squares_residual": str(nec_res),
    "identity": "T_{mu nu}k^mu k^nu = (k.dW)^2 + W^2 (k.g)^2 + |E_perp + n x B|^2 >= 0 for any configuration; U(W) drops out (g_{mu nu}k^mu k^nu = 0)",
    "passed": bool(T00_check == 0 and nec_res == 0),
}
print("M2 T00 residual:", T00_check, " NEC residual:", nec_res)

# ---------------------------------------------------------------- M3 k-essence reduction
X, s, Wp = sp.symbols("X s Wp", positive=True)
Lw = Wp**2*X - lam*(Wp**2 - W0**2)**2/4         # 1/2 W^2 g^2 = W^2 X
Wsol = sp.solve(sp.diff(Lw, Wp), Wp)
Wsol = [x for x in Wsol if x != 0]
W2star = sp.simplify(Wsol[0]**2)
P = sp.simplify(Lw.subs(Wp, Wsol[0]))
PX = sp.simplify(sp.diff(P, X)); PXX = sp.simplify(sp.diff(P, X, 2))
rho_k = sp.simplify(2*X*PX - P); rp_k = sp.simplify(2*X*PX)
cs2 = sp.simplify(PX/(PX + 2*X*PXX))
limits = {}
for name, sub in {"lambda->inf": (lam, sp.oo), "lambda->0+": (lam, 0)}.items():
    try:
        limits[name] = {"P": str(sp.limit(P, sub[0], sub[1])) if name != "lambda->0+" else str(sp.series(P, lam, 0, 1).removeO()),
                        "P_X": str(sp.limit(PX, sub[0], sub[1])) if name != "lambda->0+" else "W0^2 + 2X/lambda -> +inf (>0)"}
    except Exception as exc:  # pragma: no cover
        limits[name] = str(exc)
mu2 = sp.symbols("mu2", positive=True)
cusc_neg = -mu2*sp.sqrt(2*X); cusc_pos = mu2*sp.sqrt(2*X)
dbi_f = sp.symbols("f", positive=True)
dbi = (1 - sp.sqrt(1 - 2*dbi_f*X))/dbi_f
def props(Pe):
    px = sp.simplify(sp.diff(Pe, X)); pxx = sp.simplify(sp.diff(Pe, X, 2))
    return {"P": str(Pe), "P_X": str(px), "P_XX": str(pxx),
            "P_X_sign_X=1": str(sp.sign(px.subs({X: 1, mu2: 1, dbi_f: sp.Rational(1, 4)}))),
            "P_XX_sign_X=1": str(sp.sign(pxx.subs({X: 1, mu2: 1, dbi_f: sp.Rational(1, 4)})))}
res["M3_kessence"] = {
    "tree_level_elimination_of_W": {
        "W2_star": str(W2star), "P_of_X": str(P), "P_X": str(PX), "P_XX": str(PXX),
        "rho": str(rho_k), "rho_plus_p": str(rp_k), "c_s2": str(cs2),
        "P_X_is_W2": bool(sp.simplify(PX - W2star) == 0),
    },
    "Legendre_theorem": ("P(X) = sup_{s>=0}[s X - U(sqrt s)] with s = W^2: a supremum of affine functions of X with "
                         "slopes s >= 0, hence convex (P_XX >= 0) and non-decreasing (P_X = s* >= 0) for ANY U and ANY couplings; "
                         "both properties are closed under pointwise limits, so every coupling limit keeps them. "
                         "k-essence dH/dt = -2 X P_X/(2M^2) <= 0 on timelike X > 0."),
    "targets": {"cuscuton_bounce_branch(-mu2 sqrt(2X))": props(cusc_neg),
                "cuscuton_other_branch(+mu2 sqrt(2X))": props(cusc_pos),
                "DBI": props(dbi)},
    "verdict": ("-mu2 sqrt(2X) has P_X < 0: would need W^2 < 0 (ghost phase) -> excluded. +mu2 sqrt(2X) is concave -> "
                "excluded by convexity. DBI is convex with P_X > 0 -> allowed in principle but satisfies NEC -> no bounce."),
    "limits": limits,
}
print("M3 P(X) =", P, " P_X =", PX)

# W -> 0: phase kinetic coefficient vanishes; Lagrangian of theta vanishes identically (no sqrt term survives)
res["M3_kessence"]["W_to_0_limit"] = str(sp.limit(Wp**2*X, Wp, 0)) + " : theta becomes non-dynamical but its Lagrangian is 0, not -mu2 sqrt(2X)"

# Gauss-eliminated vector energy: stiff fluid
nB, Wq = sp.symbols("n_B Wq", positive=True)
rhoV = gw**2*nB**2/(2*q**2*Wq**2)
res["M3_kessence"]["vector_A0_sector"] = {
    "rho_V": str(rhoV), "p_V": str(rhoV), "rho_plus_p": str(2*rhoV),
    "note": "A0 is auxiliary in FLRW (no time derivative in F^2); eliminating it gives a p = rho stiff component, rho+p = 2 rho_V >= 0; g_omega -> inf only makes it stiffer.",
}

OUT.write_text(json.dumps(res, indent=2))
print("wrote", OUT)
