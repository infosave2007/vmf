#!/usr/bin/env python3
"""D1 by another route: minisuperspace action, and the f(T) form of the same law. Plus own numbers for the frozen law (D4)."""
import json, math
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import vlib as V

out = {}
t = sp.symbols("t"); y, s, d, C, rm, n = sp.symbols("y s delta0 C rho_m n", positive=True)
# 1. action: L = a^3[-3 (a'/a)^2/N + p'^2/(2N) - mu2 Psi' - N (V(p)+U(Psi))] with Psi'>0
a, p, Psi, N = [sp.Function(q)(t) for q in ("a", "phi", "Psi", "N")]
mu2 = sp.symbols("mu2", positive=True)
Vf, Uf = sp.Function("V"), sp.Function("U")
for sign in (1, -1):
    L = a**3 * (-3 * (a.diff(t) / a)**2 / N + p.diff(t)**2 / (2 * N) + sign * mu2 * Psi.diff(t) - N * (Vf(p) + Uf(Psi)))
    eN = sp.simplify((L.diff(N)).subs(N, 1).doit())
    ePsi = sp.simplify((L.diff(Psi) - L.diff(Psi.diff(t)).diff(t)).subs(N, 1).doit() / a**3)
    out[f"lapse_eq_sign{sign}"] = str(sp.simplify(eN / a**3)); out[f"Psi_eq_sign{sign}"] = str(ePsi)
# with -mu2 Psi' (mu2=1): 3H = U_Psi. Vacuum shift: V+C, U-C leaves L unchanged
out["shift_invariance"] = str(sp.simplify((L.subs(Vf(p), Vf(p) + C).subs(Uf(Psi), Uf(Psi) - C) - L)))
# 2. general r: rho_de = V-2 d s(1-e^-y); derivative wrt N by implicit law y s - 2 d s e^-y = rho - 2 d s (x<<1)
r = sp.symbols("r", positive=True)
rho_m_of_y = y * s - 2 * d * s / r + 2 * d * s * (1 - sp.exp(-y))   # frozen field, matter only
dydN = -3 * rho_m_of_y / sp.diff(rho_m_of_y, y)
rde = 2 * d * s / r - 2 * d * s * (1 - sp.exp(-y))
w = sp.simplify(-1 - sp.diff(rde, y) * dydN / (3 * rde))
out["w_general_r_frozen"] = str(w)
out["w_r1_minus_builder_formula"] = str(sp.simplify(w.subs(r, 1) + (1 + y) / (1 + 2 * d * sp.exp(-y))))
out["rho_de_early_general_r"] = str(sp.limit(rde, y, sp.oo))
# 3. f(T): T=6H^2=2 y s (sign convention T>0). G^00: 3H^2 = rho + F/2 - T F_T with action (T+...); rho_de=(F-2 T F_T)/2 up to sign
F = sp.Function("F")
f_sol = 2 * C * (sp.exp(-y) + sp.sqrt(sp.pi * y) * sp.erf(sp.sqrt(y)))
out["fT_equivalent_residual"] = str(sp.simplify((f_sol - 2 * y * sp.diff(f_sol, y)) / 2 - C * sp.exp(-y)))
out["fT_note"] = "rho_de=V exp(-y) is the background of f(T) with F=2V[exp(-y)+sqrt(pi y) erf(sqrt y)], y=T/(2 x_s); pure exponential F=2V exp(-y) gives V(1+2y)exp(-y) instead"
g_exp = 2 * C * sp.exp(-y)
out["pure_exponential_fT"] = str(sp.simplify((g_exp - 2 * y * sp.diff(g_exp, y)) / 2))
# 4. numbers: own background integrator, c_de=0
rows = []
for dd in (0.3, 0.5, 1.0, 2.0):
    Lt = V.Late(0.3, 0.7, 0.0, dd, r=1.0)
    y0 = Lt.y[-1]
    rows.append({"delta0": dd, "w0": float(Lt.w[-1]), "formula": -(1 + y0) / (1 + 2 * dd * math.exp(-y0)), "x_s": Lt.s, "V": Lt.Vf,
                 "max_w": float(np.max(Lt.w[Lt.N > -1.2])), "rho_de_vs_Vexp": float(np.max(np.abs(Lt.rho - Lt.Vf * np.exp(-np.minimum(Lt.y, 700)))))})
out["frozen_numbers"] = rows
# 5. negative early density of a thawing field at r=1: rho_de - V_f exp(-y) = -3 int H phidot^2 dt
Lt = V.Late(0.345, 0.645, 2.378, 0.3, r=1.0, n=4001)
E = np.sqrt(Lt.x)
integ = np.concatenate([[0], np.cumsum(0.5 * (Lt.v[1:]**2 + Lt.v[:-1]**2) * np.diff(Lt.N))])
out["loss_identity_max_error"] = float(np.max(np.abs(Lt.rho - (Lt.Vf * np.exp(-np.minimum(Lt.y, 700)) - integ))))
early = (Lt.N > -5) & (Lt.N < -3)
out["early_rho_de_slope_dln|rho|/dN"] = float(np.polyfit(Lt.N[early], np.log(np.abs(Lt.rho[early])), 1)[0])
# 6. V+C alone gives early density C (see rho_de_early_general_r with 2 d s/r -> 2 d s + C)
# 7. V_freeze against reheating strength: kination dphi=sqrt6 dN, rho_r/rho_kin ~ c_r a^2, so dphi_f/dln c_r=-sqrt(6)/2
g0, g1, _ = V.g012(V.PF)
G = np.array([V.g012(q)[0] for q in np.linspace(3, 37, 3401)])
out["dphi_dlncr_analytic"] = -math.sqrt(6) / 2
out["dlnV_dlncr"] = {str(c): c * V.PER / (2 * math.pi) * g1 * -math.sqrt(6) / 2 for c in (1.0, 1.4, 1.8, 2.2)}
out["plateau_range_c1.4"] = [math.exp(1.4 * V.PER / (2 * math.pi) * (G.min() - g0)), math.exp(1.4 * V.PER / (2 * math.pi) * (G.max() - g0))]
Path(__file__).with_name("theory.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
