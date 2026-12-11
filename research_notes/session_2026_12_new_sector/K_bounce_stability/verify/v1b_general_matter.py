#!/usr/bin/env python3
"""Verifier step 1b: K2 on shell for GENERAL 2D matter T_ab (plus tangential pressure pt) from the Bianchi identity, GH tower, ell = 1.
Checks that the term quadratic in matter is -9 eps^3 det(T^a_b): for a fluid 9 eps^3 x y, for two null dusts
9 eps^3 (E^2 - F^2) = 64 pi^2 G^2 ell^2 eps^3 * 4 e^{-4 sigma} T_uu T_vv, i.e. the flux-flux coefficient 64 of task I."""
import json, sympy as sp
r, r0, r1, K2s, psi, E, F, Pp, pt = sp.symbols('r r0 r1 K2 psi E F P pt')
kap = 3
h = psi/(1 - psi); hp, hpp = sp.diff(h, psi), sp.diff(h, psi, 2)
Wf = 3*h - 2*psi*hp; Wp = sp.diff(Wf, psi)
eta = sp.diag(-1, 1)
T = sp.Matrix([[E, F], [F, Pp]])            # T_ab, orthonormal frame, general
Ttr = -E + Pp
H = (r/(2*hp))*(-kap*T + eta*(kap*Ttr + Wf))
trH = -H[0, 0] + H[1, 1]
dr = sp.Matrix([r0, r1]); dru = eta*dr
dpsi = sp.Matrix([-2*sum(H[a, c]*dru[c] for c in range(2))/r**2 - 2*psi*dr[a]/r for a in range(2)]); dpsiu = eta*dpsi
Mx = H - eta*trH
sols = []
for b in range(2):
    div = -2*sum((hpp*dpsiu[a]/r - hp*dru[a]/r**2)*Mx[a, b] for a in range(2)) - (2*hp/r)*K2s*dr[b] - Wp*dpsi[b]
    eq = (r/2)*div + kap*sum(T[a, b]*dru[a] for a in range(2)) - kap*pt*dr[b]
    sols.append(sp.simplify(sp.solve(eq, K2s)[0].subs(r1, sp.sqrt(1 + r0**2 - psi*r**2))))
u = sp.symbols('u'); eps = 1/(1 + u); s = u/(1 + u)
detT = -(E*Pp - F**2)                       # det of T^a_b = eta^{ac} T_cb
guess = s*(1 - 9*s + 9*s**2) + sp.Rational(3, 2)*eps**2*((1 - 6*s)*Ttr - 2*pt) - 9*eps**3*detT
d = [str(sp.simplify(so.subs(psi, s) - guess)) for so in sols]
print('K2(general matter) - [s(1-9s+9s^2) + (3/2) eps^2 ((1-6s) T^a_a - 2 pt) - 9 eps^3 det T^a_b] =', d)
json.dump({'general_matter_K2_residual_t_chi': d,
           'formula': 'K2 ell^2 = s(1-9s+9s^2) + (3/2) eps^2 [(1-6s) T - 2 pt] - 9 eps^3 det(T^a_b), T in units of rho_c',
           'null_dusts': 'det T^a_b = -(E^2 - F^2) = -4 e^{-4 sigma} T_uu T_vv -> 9 eps^3 * 4 e^{-4 sigma} T_uu T_vv = 256 pi^2 G^2 ell^2 eps^3 e^{-4 sigma} T_uu T_vv in K2, i.e. 64 pi^2 G^2 ell^2 eps^3 e^{-2 sigma} T_uu T_vv in sigma_uv (task I coefficient)'},
          open('v1b_general_matter.json', 'w'), indent=1)
