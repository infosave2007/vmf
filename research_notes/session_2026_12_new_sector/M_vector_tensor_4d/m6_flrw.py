"""M6 (+ part of M5): FLRW minisuperspace of the two-vector action, own derivation.
ds^2 = -N(t)^2 dt^2 + a(t)^2 [dr^2/(1-k r^2) + r^2 dOmega^2], A = A0(t) dt, B = B0(t) dt.
Then tensor modes on flat FLRW: g_ij = a^2 (delta_ij + eps h_ij), h_xx = -h_yy = hp(t,z)."""
import json, time, sys
import sympy as sp
from sympy.calculus.euler import euler_equations
from m_core import Geo

t0 = time.time()
t, r, mu, ph = sp.symbols('t r mu phi')
ell, kap = sp.symbols('ell kappa', positive=True)
k = sp.Symbol('k', real=True)
N, a, A0, B0 = [sp.Function(s)(t) for s in ['N', 'a', 'A0', 'B0']]
g = sp.diag(-N**2, a**2 / (1 - k * r**2), a**2 * r**2 / (1 - mu**2), a**2 * r**2 * (1 - mu**2))
simp = lambda e: sp.cancel(sp.together(e))
geo = Geo([t, r, mu, ph], g, simp=simp)
LA = simp(geo.LW([A0, 0, 0, 0])); LB = simp(geo.LW([B0, 0, 0, 0]))
Lred = sp.expand(simp(N * a**3 * (geo.R + ell**2 * (LA - kap * LB))))     # sqrt(-g) / (r^2/sqrt(1-k r^2))
out = {'reduced_lagrangian_depends_on_r_or_mu': bool(Lred.has(r) or Lred.has(mu))}
eqs = euler_equations(Lred, [N, a, A0, B0], t)
EN, Ea, EA, EB = [sp.simplify((e.lhs - e.rhs)) for e in eqs]
H = sp.Symbol('H'); Hd = sp.Symbol('Hdot'); aa = sp.Symbol('a', positive=True)
al0, be0, al0d, be0d = sp.symbols('A_0 B_0 A0dot B0dot')
def gauge(e):
    e = e.subs({sp.Derivative(N, (t, 2)): 0}).subs({sp.Derivative(N, t): 0}).subs({N: 1})
    e = e.subs({sp.Derivative(a, (t, 2)): aa * (Hd + H**2), sp.Derivative(A0, (t, 2)): sp.Symbol('A0ddot'), sp.Derivative(B0, (t, 2)): sp.Symbol('B0ddot')})
    e = e.subs({sp.Derivative(a, t): aa * H, sp.Derivative(A0, t): al0d, sp.Derivative(B0, t): be0d})
    e = e.subs({a: aa, A0: al0, B0: be0})
    return sp.factor(sp.simplify(e))
ENg, Eag, EAg, EBg = [gauge(e) for e in (EN, Ea, EA, EB)]
out['E_N_at_N1'] = str(ENg); out['E_a_at_N1'] = str(Eag); out['E_A0_at_N1'] = str(EAg); out['E_B0_at_N1'] = str(EBg)
print('E_A0 =', EAg); print('E_B0 =', EBg); print('E_N =', ENg); print('E_a =', Eag); sys.stdout.flush()
# GR normalisation: E_N(GR) = 6 a^3 (H^2 + k/a^2) -> Friedmann: E_N/(6 a^3) = 8 pi rho/3
fried = sp.expand(sp.simplify(ENg / (6 * aa**3)))
out['friedmann_lhs_general'] = str(fried) + '  = 8 pi rho / 3'
print('Friedmann LHS:', fried)
# branches of the vector equations
solA = sp.solve(sp.Eq(EAg, 0), al0); solB = sp.solve(sp.Eq(EBg, 0), be0)
out['A0_branches'] = [str(s) for s in solA]; out['B0_branches'] = [str(s) for s in solB]
print('A0 branches:', solA, ' B0 branches:', solB)
br = {}
for sa in solA:
    for sb in solB:
        fr = sp.factor(sp.simplify(fried.subs({al0: sa, be0: sb})))
        br['A0=%s, B0=%s' % (sa, sb)] = str(fr)
out['friedmann_lhs_by_branch'] = br
for kk, v in br.items():
    print('  ', kk, '->', v, '= 8 pi rho/3')
# multiplicity of the roots (degeneracy of the linearised vector equation on the branch)
out['dE_A0_dA0_on_branches'] = {str(s): str(sp.factor(sp.simplify(sp.diff(EAg, al0).subs(al0, s)))) for s in solA}
print('d E_A0/dA0 on branches:', out['dE_A0_dA0_on_branches'])
sys.stdout.flush()

# ---- tensor modes on flat FLRW, N = 1, k = 0 ----
x, y, z = sp.symbols('x y z'); eps = sp.Symbol('epsilon')
hp = sp.Function('hp')(t, z)
g2 = sp.diag(-1, a**2 * (1 + eps * hp), a**2 * (1 - eps * hp), a**2)
geo2 = Geo([t, x, y, z], g2, simp=simp)
LA2 = geo2.LW([A0, 0, 0, 0]); LB2 = geo2.LW([B0, 0, 0, 0])
dens = a**3 * sp.sqrt(1 - eps**2 * hp**2) * (geo2.R + ell**2 * (LA2 - kap * LB2))
L2 = sp.series(dens, eps, 0, 3).removeO().coeff(eps, 2)
L2 = sp.expand(sp.simplify(L2))
eq = euler_equations(L2, [hp], [t, z])[0]
Eh = sp.expand(sp.simplify(eq.lhs - eq.rhs))
ctt = sp.simplify(Eh.coeff(sp.Derivative(hp, (t, 2))))
czz = sp.simplify(Eh.coeff(sp.Derivative(hp, (z, 2))))
# S2 = (1/2) int a^3 [ G_T hdot^2 - F_T (dz h)^2 / a^2 ] -> EL: -G_T a^3 hddot + F_T a h'' ...
norm = sp.simplify(ctt.subs({A0: 0, B0: 0}))      # GR value, fixes overall normalisation
GT = sp.simplify(ctt / norm)
FT = sp.simplify(czz / sp.simplify(czz.subs({A0: 0, B0: 0})))
GT = sp.simplify(GT.subs({sp.Derivative(A0, t): al0d, sp.Derivative(B0, t): be0d}).subs({A0: al0, B0: be0, sp.Derivative(a, t): aa * H, a: aa}))
FT = sp.simplify(FT.subs({sp.Derivative(A0, t): al0d, sp.Derivative(B0, t): be0d}).subs({A0: al0, B0: be0, sp.Derivative(a, t): aa * H, a: aa}))
out['tensor_G_T_over_GR'] = str(GT); out['tensor_F_T_over_GR'] = str(FT)
print('G_T/GR =', GT, '; F_T/GR =', FT)
tb = {}
for sa in solA:
    for sb in solB:
        gt = sp.factor(sp.simplify(GT.subs({al0: sa, be0: sb, kap: 1})))
        ft = sp.factor(sp.simplify(FT.subs({al0: sa, be0: sb, kap: 1, al0d: sp.diff(sa, H) * Hd, be0d: sp.diff(sb, H) * Hd})))
        tb['A0=%s, B0=%s' % (sa, sb)] = {'G_T': str(gt), 'F_T': str(ft)}
        print('  tensor', sa, sb, 'G_T=', gt, 'F_T=', ft)
out['tensor_by_branch_kappa1'] = tb
out['seconds'] = round(time.time() - t0, 1)
json.dump(out, open('m6_flrw_results.json', 'w'), indent=1)
