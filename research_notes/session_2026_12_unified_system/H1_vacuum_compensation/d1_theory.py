#!/usr/bin/env python3
"""D1: limits of U, the frozen-field law at r=1, closed w, the shift symmetry V->V+C, U->U-C."""
import json, math
from pathlib import Path
import sympy as sp

x, xs, d, V, y, rm, rr, C, th, r = sp.symbols("x x_s delta_0 V y rho_m rho_r C theta r", positive=True)
U = -x**2 - 2*d*xs*(1 - sp.exp(-x/xs))
out = {}
out["U_low_density_limit"] = str(sp.limit((U + x**2), x, sp.oo))
# x<<1: 3H^2=rho+U, rho=rho_m+rho_r+V  => rho_de = V+U
rde = V + U + x**2
out["rho_de_general"] = str(sp.simplify(rde))
out["rho_de_minus_Vexp_at_r1"] = str(sp.simplify(rde.subs(V, 2*d*xs) - 2*d*xs*sp.exp(-x/xs)))
out["rho_de_any_r_early"] = str(sp.simplify(sp.limit(rde.subs(V, 2*d*xs/r), x, sp.oo)))
# w from d rho_de/dN with x = rho_m+rho_r+rho_de
R = 2*d*xs*sp.exp(-x/xs)
dxdN = sp.symbols("xN")
sol = sp.solve(dxdN - (-3*rm - 4*rr + sp.diff(R, x)*dxdN), dxdN)[0]
w = sp.simplify(-1 - sp.diff(R, x)*sol/(3*R))
w_m = sp.simplify(w.subs(rr, 0).subs(rm, x - R).subs(x, y*xs))
target = -(1 + y)/(1 + 2*d*sp.exp(-y))
out["w_with_radiation"] = str(w)
out["w_matter_only_minus_closed_form"] = str(sp.simplify(w_m - target))
out["w_closed_form"] = "w = -(1+y)/(1+2 delta0 exp(-y)), y=3H^2/x_s"
# w=-1 only at y=2 delta0 e^-y, the de Sitter future
out["w_plus_1_numerator"] = str(sp.factor(sp.simplify((target + 1)*(1 + 2*d*sp.exp(-y)))))
out["de_Sitter_future"] = "y=W(2 delta0), 3H^2=x_s W(2 delta0), reached when rho_m=0; w<-1 for every rho_m>0"
# thawing: general derivative
ph2 = sp.symbols("phidot2", positive=True)
KV = sp.symbols("K_V")  # rho_phi = phidot^2/2+V(phi), its derivative is -3 phidot^2
e = 2*d*sp.exp(-y)
drho = sp.simplify(sp.solve(sp.Symbol("D") - (-3*ph2 + e*(3*rm + 4*rr) - e*sp.Symbol("D")), sp.Symbol("D"))[0])
out["drho_de_dN_thawing"] = str(drho)
out["crossing_condition"] = "phidot^2 = 2 delta0 exp(-3H^2/x_s) (rho_m + 4 rho_r/3); any r, any delta0"
chk = sp.simplify(drho.subs(ph2, 0).subs(rr, 0).subs(rm, y*xs - 2*d*xs*sp.exp(-y))/(-3*2*d*xs*sp.exp(-y)) - 1 - target)
out["thawing_formula_reduces_to_closed_form"] = str(chk)
# only V+U enters: shift
a, N, psi, phi = sp.symbols("a N Psi phi")
out["shift"] = "L contains -a^3 N (V+U): V->V+C, U->U-C is an identity, so r alone is not observable; V_freeze+U(infinity) is"
Vn = V + C
out["r_after_vacuum_shift"] = str(sp.simplify((2*d*xs/Vn).subs(V, 2*d*xs)))
out["rho_de_early_after_shift"] = str(sp.simplify(sp.limit((Vn + U + x**2).subs(V, 2*d*xs), x, sp.oo)))
# cuscuton equation U_Psi=theta: constant part of U drops out
P = 2*d/3*sp.sqrt(3*sp.pi*xs)*sp.erfc(th/sp.sqrt(3*xs))
Ulow = -2*d*xs*(1 - sp.exp(-th**2/(3*xs)))
out["constraint_residual"] = str(sp.simplify(Ulow.diff(th) - th*P.diff(th)))
out["Psi_at_infinite_theta"] = str(sp.limit(P, th, sp.oo))
out["U_plus_V_at_Psi_0_for_r1"] = str(sp.limit(Ulow + 2*d*xs, th, sp.oo))
# thawing field at r=1: rho_phi=V_freeze-3 int H phidot^2 dt, so rho_de=V_freeze exp(-x/x_s)-3 int H phidot^2 dt
out['thawing_sign'] = 'the first term is exponentially small early, the second is a power of a: rho_de is slightly negative early for any thawing field at r=1, and w has a pole where it changes sign'
# numbers for the frozen law, matter only, Omega_m=0.3
from scipy.optimize import brentq
rows = []
for dd in (0.05, 0.1, 0.3, 0.5, 1.0, 2.0):
    Vf = brentq(lambda v: v*math.exp(-2*dd/v) - 0.7, 1e-2, 50)
    s = Vf/(2*dd); yy = 1/s
    rows.append({"delta0": dd, "V_freeze": Vf, "x_s": s, "w0": -(1 + yy)/(1 + 2*dd*math.exp(-yy))})
out["frozen_law_Om0.3"] = rows
Path(__file__).with_name("d1_theory.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
