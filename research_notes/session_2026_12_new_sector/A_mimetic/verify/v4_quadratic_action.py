"""Verifier, C4: quadratic action for scalar perturbations of mimetic F(box phi) on FLRW, derived from the full ADM
Lagrangian by brute-force expansion of a single plane wave (different method from the builder, who wrote L2 by hand).

Unitary gauge phi = t => N = 1 exactly (mimetic constraint), h_ij = a^2 e^{2 Z} delta_ij, Z = eps zeta(t) cos(kx),
N_i = d_i (eps psi(t) cos(kx)). L = sqrt(h)[ (R3 + K_ij K^ij - K^2)/2 + F(-K) ], M = 1. Expand to eps^2, average over x.
Background (a-equation) used to check that all k-independent zeta^2 terms cancel.
Then: kinetic coefficient A, gradient coefficient, c_s^2, and evaluation for the candidate's F.
Also: high-k check with an extra k-essence matter field (does matter change the zeta gradient sign?).
"""
import json, sympy as sp

t, X, eps, k = sp.symbols('t x epsilon k', positive=True)
a = sp.Function('a')(t)
ze = sp.Function('zeta')(t); ps = sp.Function('psi')(t)
F0, F1, F2 = [sp.Function(n)(t) for n in ('F0', 'F1', 'F2')]   # F, F', F'' at chi_bar = -3H
Z = eps * ze * sp.cos(k * X)
Psi = eps * ps * sp.cos(k * X)
crd = [X]  # only x-dependence
Om2 = a**2 * sp.exp(2 * Z)
h = sp.diag(Om2, Om2, Om2); hinv = sp.diag(1 / Om2, 1 / Om2, 1 / Om2)
Ni = [sp.diff(Psi, X), 0, 0]
def d(f, i): return sp.diff(f, X) if i == 0 else 0
# Christoffel of conformally flat 3-metric e^{2 lnOm} delta
lnO = sp.log(a) + Z
Gam = [[[ (sp.KroneckerDelta(kk, i) * d(lnO, j) + sp.KroneckerDelta(kk, j) * d(lnO, i) - sp.KroneckerDelta(i, j) * d(lnO, kk))
          for j in range(3)] for i in range(3)] for kk in range(3)]
DN = [[d(Ni[j], i) - sum(Gam[kk][i][j] * Ni[kk] for kk in range(3)) for j in range(3)] for i in range(3)]
Kij = sp.Matrix(3, 3, lambda i, j: (sp.diff(h[i, j], t) - DN[i][j] - DN[j][i]) / 2)
Kmix = hinv * Kij
Ktr = Kmix.trace()
KK = (Kmix * Kmix).trace()
R3 = -sp.exp(-2 * lnO) * (4 * sp.diff(Z, X, 2) + 2 * sp.diff(Z, X)**2)
sqrth = a**3 * sp.exp(3 * Z)
H = sp.diff(a, t) / a
Kbar = 3 * H
dK = sp.series(Ktr - Kbar, eps, 0, 3).removeO()
Fexp = F0 + F1 * (-dK) + F2 / 2 * dK**2      # F(-K) about chi_bar = -Kbar
Lfull = sqrth * ((R3 + KK - Ktr**2) / 2 + Fexp)
L2 = sp.series(Lfull, eps, 0, 3).removeO().coeff(eps, 2)
L2 = sp.integrate(sp.expand(L2), (X, 0, 2 * sp.pi / k)) * k / (2 * sp.pi)
L2 = sp.simplify(sp.expand(L2))
# replace derivatives by symbols
zd, z, p, pd = sp.symbols('zd z p pd')
Hs, Hd, Hdd = sp.symbols('H Hd Hdd'); As = sp.symbols('A_', positive=True)
rep = {sp.Derivative(ze, t): zd, sp.Derivative(ps, t): pd}
L2s = L2.subs(rep).subs({ze: z, ps: p})
L2s = L2s.subs({sp.Derivative(a, (t, 2)): As * (Hd + Hs**2), sp.Derivative(a, t): As * Hs}).subs(a, As)
L2s = sp.expand(L2s)
out = {}
out['L2_raw'] = str(sp.collect(L2s, [zd, z, p], evaluate=True))
# pd should not appear
out['has_pdot'] = str(L2s.has(pd))
# coefficient of z*zd: c(t) z zd -> -(cdot/2) z^2 by parts. Compute c and its time derivative
c_zzd = L2s.coeff(zd, 1).coeff(z, 1)
c_zz = L2s.coeff(z, 2).subs(zd, 0)
# k-independent part of c_zz
c_zz0 = sp.expand(c_zz).coeff(k, 0)
c_zz2 = sp.expand(c_zz).coeff(k, 2)
out['c_z_zd'] = str(sp.simplify(c_zzd)); out['c_zz_k0'] = str(sp.simplify(c_zz0)); out['c_zz_k2'] = str(sp.simplify(c_zz2))
# time derivative of c_zzd: needs d/dt of A_, H, F0, F1 (F1dot = F2 * chidot = F2*(-3 Hd))
F0s, F1s, F2s = sp.symbols('F0s F1s F2s')
cz = c_zzd.subs({F0: F0s, F1: F1s, F2: F2s})
def ddt(e):
    return (sp.diff(e, As) * As * Hs + sp.diff(e, Hs) * Hd + sp.diff(e, F0s) * (F1s * (-3 * Hd))
            + sp.diff(e, F1s) * (F2s * (-3 * Hd)))
eff_zz0 = sp.expand(c_zz0.subs({F0: F0s, F1: F1s, F2: F2s}) - ddt(cz) / 2)
# background a-eq (M=1): -(2Hd + 3H^2) = p_f = F - chi F' + F'' chidot, chi=-3H
bg = sp.Eq(-(2 * Hd + 3 * Hs**2), F0s + 3 * Hs * F1s - 3 * Hd * F2s)
F0sol = sp.solve(bg, F0s)[0]
out['effective_k0_zeta2_after_bg'] = str(sp.simplify(eff_zz0.subs(F0s, F0sol)))
# eliminate psi (auxiliary): L2 quadratic in p
L2n = L2s.subs({F0: F0s, F1: F1s, F2: F2s})
psol = sp.solve(sp.diff(L2n, p), p)[0]
Lr = sp.expand(sp.simplify(L2n.subs(p, psol)))
A_kin = sp.simplify(Lr.coeff(zd, 2) / As**3)
grad = sp.simplify(sp.expand(Lr.coeff(z, 2).subs(zd, 0)).coeff(k, 2) / As)
out['A_kin'] = str(A_kin); out['grad_coeff_(L=+grad*a*k^2*z^2)'] = str(grad)
cs2 = sp.simplify(-grad / A_kin)
out['cs2'] = str(cs2)
# candidate F: F2 = (2/3)(1 - 1/sqrt(1-s^2)) on sheet 1 ; x = (1 - sqrt(1-s^2))/2
xx = sp.symbols('x', positive=True)
F2c = sp.Rational(2, 3) * (1 - 1 / (1 - 2 * xx))
out['cs2_candidate(x)'] = str(sp.simplify(cs2.subs(F2s, F2c)))
out['A_candidate(x)'] = str(sp.simplify(A_kin.subs(F2s, F2c)))
# CMV check: F = gamma/2 chi^2 -> F2 = gamma, c_s^2 = gamma/(2-3gamma)
g_ = sp.symbols('gamma')
out['cs2_CMV_check'] = str(sp.simplify(cs2.subs(F2s, g_) - g_ / (2 - 3 * g_)))
print(json.dumps(out, indent=1))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
