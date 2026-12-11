#!/usr/bin/env python3
"""Cross-checks of the scalar sound speed formula used in f5_cosmo (C4-b).
(1) pure F(GB) gravity in vacuum (eps_c = 0, no matter): c_s^2 = F_S/G_S must reproduce the literature value 1 + 2 Hdot/H^2
    (De Felice-Tsujikawa f(G) papers, quoted from memory) -- an independent check of G_T, F_T, Theta, Sigma and F_S.
(2) general matter, small coupling: c_s^2 as a function of Hdot/H^2 and the tracking exponent.
"""
import json
from pathlib import Path
import sympy as sp

t, kap = sp.symbols("t kappa", positive=True)
H = sp.Function("H")(t)
beta = sp.Function("beta")(t)   # beta = 8 kappa H fdot
a = sp.Function("a")(t)
Hd = H.diff(t)
GT = (1 + beta) / kap
FT = (1 + beta.diff(t) / H - beta * Hd / H ** 2) / kap          # 1/kappa + 8 fddot
Theta = H * (1 + sp.Rational(3, 2) * beta) / kap
Sigma = -3 * H ** 2 * (1 + 2 * beta) / kap
GS = sp.simplify(Sigma * GT ** 2 / Theta ** 2 + 3 * GT)
X = a * GT ** 2 / Theta
FS_novac = sp.diff(X, t).subs(a.diff(t), H * a) / a - FT
# vacuum background: (rho+p) = 0  <=>  betadot = H beta - Hdot (2 + beta)/H
bd_vac = H * beta - Hd * (2 + beta) / H
FS_vac = sp.simplify(FS_novac.subs(beta.diff(t), bd_vac))
cs2_vac = sp.simplify(FS_vac / GS)
res = {"G_S": str(sp.factor(GS)), "c_s^2_vacuum_F(GB)": str(sp.factor(cs2_vac)),
       "c_s^2_vacuum_minus_(1+2Hdot/H^2)": str(sp.simplify(cs2_vac - (1 + 2 * Hd / H ** 2)))}
# with matter: (rho+p) = -(2 Hdot/kappa)(1+beta) - 8 H^2 fddot + H^2 beta/kappa
rpp = -(2 * Hd / kap) * (1 + beta) - H ** 2 * (beta.diff(t) / H - beta * Hd / H ** 2) / kap + H ** 2 * beta / kap
FS_m = sp.simplify(FS_novac - rpp * GT ** 2 / (2 * Theta ** 2))
cs2_m = sp.simplify(FS_m / GS)
res["c_s^2_with_matter_exact"] = str(sp.factor(cs2_m))
# small beta with beta ~ a^(-n): betadot = -n H beta ; h = Hdot/H^2
n, h, b = sp.symbols("n h b")
expr = cs2_m.subs(beta.diff(t), -n * H * beta).subs(Hd, h * H ** 2).subs(beta, b)
expr = sp.simplify(expr)
lim = sp.simplify(sp.limit(expr, b, 0))
res["c_s^2_matter_small_beta (beta ~ a^-n, h = Hdot/H^2)"] = str(sp.factor(lim))
# tracking: beta = 2 s H gdot, g ~ H^4 -> beta ~ H^6: n = -6 h  (radiation h=-2: n = 12; dust h=-3/2: n = 9)
res["c_s^2_tracking (n = -6h)"] = str(sp.simplify(lim.subs(n, -6 * h)))
res["radiation h=-2"] = str(sp.simplify(lim.subs(n, -6 * h).subs(h, -2)))
res["dust h=-3/2"] = str(sp.simplify(lim.subs(n, -6 * h).subs(h, sp.Rational(-3, 2))))
res["sign"] = "c_s^2 = 1 + 4h/3 < 0 for h < -3/4, i.e. w > -1/2: gradient instability of the scalar mode in every decelerating era with w > -1/2"
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
