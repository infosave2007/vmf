#!/usr/bin/env python3
"""F_w_gauss_bonnet step 3c (C2): asymptotic (slow-manifold) series of the tracking branch deep inside the horizon.

Scale-free limit r << r_s (2M = 1, ell = 1): B = -beta(z)/r, q = 1 - (s/(2 r^6)) Q(z), z = s^2 u^3 = s^2/r^9.
Equations (f3_static, with |B| >> 1):  D = r + 3 s q' B,  N1 = -B - 3 r^2 (q-1)^2,  B' = (N1 - 2 s q'' B^2)/D,
psi = N1/D,  X = psi^2/2 - s q'' psi B^2/(2D) + psi' B/2,  q = 1 - s X/(3 r^2).
The branch ends where D = 0 (B', nu' diverge) or where q = 0 (melt).
"""
import json
from pathlib import Path
import sympy as sp

OUT = Path(__file__).with_suffix(".json")
r, s, z = sp.symbols("r s z", positive=True)
NORD = 5
a = sp.symbols(f"a1:{NORD+1}")
b = sp.symbols(f"b1:{NORD+1}")
zz = s ** 2 / r ** 9
Q = 1 + sum(a[i] * zz ** (i + 1) for i in range(NORD))
beta = 1 + sum(b[i] * zz ** (i + 1) for i in range(NORD))
B = -beta / r
q = 1 - s * Q / (2 * r ** 6)
q1, q2, B1 = sp.diff(q, r), sp.diff(q, r, 2), sp.diff(B, r)
D = r + 3 * s * q1 * B
N1 = -B - 3 * r ** 2 * (q - 1) ** 2
psi = N1 / D
X = psi ** 2 / 2 - s * q2 * psi * B ** 2 / (2 * D) + sp.diff(psi, r) * B / 2
E1 = sp.together(B1 * D - (N1 - 2 * s * q2 * B ** 2))
E2 = sp.together((q - 1) * 3 * r ** 2 + s * X)
# substitute r -> (s^2/z)^(1/9) is fractional; instead expand in eps with s -> eps^(1/2)... use scaling: set r = 1, then z = s^2
E1s = sp.simplify(E1.subs(r, 1))
E2s = sp.simplify(E2.subs(r, 1))
sol = {}
t = sp.symbols("t", positive=True)  # t = s^2 = z at r = 1
E1t = sp.simplify((E1s / s ** 0).subs(s, sp.sqrt(t)))
E2t = sp.simplify((E2s / s).subs(s, sp.sqrt(t)))
ser1 = sp.series(sp.numer(sp.together(E1t)), t, 0, NORD + 2).removeO()
ser2 = sp.series(sp.numer(sp.together(E2t)), t, 0, NORD + 2).removeO()
for n in range(1, NORD + 1):
    e1 = sp.expand(ser1).coeff(t, n).subs(sol)
    e2 = sp.expand(ser2).coeff(t, n).subs(sol)
    so = sp.solve([e1, e2], [a[n - 1], b[n - 1]], dict=True)[0]
    sol.update({k: sp.nsimplify(v) for k, v in so.items()})
    sol = {k: sp.simplify(v.subs(sol)) for k, v in sol.items()}
res = {"a_n (Q = 1 + sum a_n z^n)": [str(sol[x]) for x in a], "b_n (beta = 1 + sum b_n z^n)": [str(sol[x]) for x in b],
       "a_n_float": [float(sol[x]) for x in a], "b_n_float": [float(sol[x]) for x in b],
       "zero_order_residuals": [str(sp.expand(ser1).coeff(t, 0)), str(sp.expand(ser2).coeff(t, 0))]}
# D/r as a series in z
Dz = sp.series(sp.simplify((D / r).subs(sol).subs(r, 1).subs(s, sp.sqrt(t))), t, 0, NORD + 1).removeO()
res["D_over_r_series_in_z"] = str(sp.expand(Dz))
roots = {}
for n in range(1, NORD + 1):
    trunc = sum(sp.expand(Dz).coeff(t, k) * t ** k for k in range(n + 1))
    rts = [complex(x) for x in sp.Poly(trunc, t).nroots()]
    pos = sorted(x.real for x in rts if abs(x.imag) < 1e-9 and x.real > 0)
    roots[f"order {n}"] = pos[0] if pos else None
res["smallest_positive_zero_of_D_by_truncation_order (z_D)"] = roots
# q along the branch: q = 1 - (z^(2/3) s^(-1/3)/2) Q(z); melt where q = 0
Qz = 1 + sum(sol[a[i]] * t ** (i + 1) for i in range(NORD))
bz = 1 + sum(sol[b[i]] * t ** (i + 1) for i in range(NORD))
res["ratio_test |a_n/a_(n+1)| (rough radius of usefulness in z)"] = [abs(float(sol[a[i]] / sol[a[i + 1]])) for i in range(NORD - 1)]
tab = {}
for sv in (0.5, 1.0, 2.0, 4.0):
    zD = roots[f"order {NORD}"] or roots["order 1"]
    row = {"z_melt_decoupling": sv ** 2 * (2 / sv) ** 1.5, "z_D_order1": 1 / 9.0}
    for nm, zv in (("z=0.02", 0.02), ("z=0.05", 0.05), ("z=0.08", 0.08), ("z=0.10", 0.10)):
        uu = (zv / sv ** 2) ** (1 / 3)
        row[nm] = {"u": uu, "q": float(1 - sv * uu ** 2 / 2 * Qz.subs(t, zv)), "q_decoupling": 1 - sv * uu ** 2 / 2, "beta=B/B_Schw": float(bz.subs(t, zv)),
                   "D_over_r": float(sp.expand(Dz).subs(t, zv))}
    for n in (1, 3, 5):
        zDn = roots.get(f"order {n}")
        if zDn:
            uD = (zDn / sv ** 2) ** (1 / 3)
            row[f"singular_surface_order{n}"] = {"z_D": zDn, "u_D": uD, "q_at_D=0": float(1 - sv * uD ** 2 / 2 * sum([1] + [float(sol[a[i]]) * zDn ** (i + 1) for i in range(n)])),
                                                "r_D_over_Rb (Rb = (2 M ell^2)^(1/3))": uD ** (-1 / 3)}
    tab[f"s={sv}"] = row
res["by_s"] = tab
OUT.write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
