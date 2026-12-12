# Derived numbers from formulas READ in arXiv 2508.00686 (eq:regular_bh, eq:qacrit, eq:regular_extremal).
# No fitting. Inputs: ell = 2.2017 km, GM_sun/c^2 = 1.476625 km.
import json, math
import sympy as sp
from scipy.optimize import brentq

r, M, q, l = sp.symbols('r M q ell', positive=True)
f = 1 - 2*M*r**2/(r**3 + 2*q*l**2)                       # eq:regular_bh
# consistency: G^t_t = (r f' + f - 1)/r^2 against 8 pi T^t_t of the Supplemental Material
Gtt = sp.simplify((r*sp.diff(f, r) + f - 1)/r**2)
Ttt = -3*l**2*q*M/(2*sp.pi*(r**3 + 2*q*l**2)**2)
chk_tt = sp.simplify(Gtt - 8*sp.pi*Ttt)
Gthth = sp.simplify(sp.diff(f, r, 2)/2 + sp.diff(f, r)/r)
Tthth = 3*l**2*q*M*(r**3 - q*l**2)/(sp.pi*(r**3 + 2*q*l**2)**3)
chk_thth = sp.simplify(Gthth - 8*sp.pi*Tthth)
# vector profile and radial first integral Q = r(1-f) - 2 r^2 a  (2504.13084 eq:consQuant with N=1, w1=w0/f)
a = (r - r*f - q/2)/(2*r**2)                             # eq:VFprofiles
Qint = sp.simplify(r*(1 - (1 + r*a/f)**2*f + r**2*a**2/f))
# extremal choice
qc = sp.Rational(16, 27)*M**3/l**2                       # eq:qacrit
fe = sp.simplify(f.subs(q, qc))
ext0 = sp.simplify(fe.subs(r, sp.Rational(4, 3)*M))
ext1 = sp.simplify(sp.diff(fe, r).subs(r, sp.Rational(4, 3)*M))
ext2 = sp.simplify(sp.diff(fe, r, 2).subs(r, sp.Rational(4, 3)*M))
# vector near r -> 0 and stress of one vector (leading)
a_series = sp.series(a.subs(q, q), r, 0, 1).removeO()

out = {
 'G_tt_minus_8piT_tt': str(chk_tt), 'G_thth_minus_8piT_thth': str(chk_thth),
 'radial_first_integral_Q_of_A': str(Qint),
 'extremal_f_at_4M/3': str(ext0), 'extremal_fprime_at_4M/3': str(ext1), 'extremal_fsecond_at_4M/3_timesM^2': str(sp.simplify(ext2*M**2)),
 'a_leading_at_r0': str(a_series),
}
ell = 2.2017; gms = 1.476625
Mcrit = 3*math.sqrt(3)*ell/4/gms
out['M_crit_Msun_from_ell'] = Mcrit
rows = []
def horizons(Mk, lH):
    g = lambda x: x**3 + 2*Mk*lH**2 - 2*Mk*x**2
    xs = [i*1e-4*Mk for i in range(1, 30000)]
    roots = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        if g(x0)*g(x1) < 0: roots.append(brentq(g, x0, x1))
    return roots
def kappa(Mk, lH, x):
    h = 1e-6*x
    ff = lambda y: 1 - 2*Mk*y**2/(y**3 + 2*Mk*lH**2)
    return 0.5*(ff(x+h) - ff(x-h))/(2*h)
def shadow(Mk, lH):
    ff = lambda y: 1 - 2*Mk*y**2/(y**3 + 2*Mk*lH**2)
    d = lambda y: (ff(y*(1+1e-6)) - ff(y*(1-1e-6)))/(2e-6*y)
    g = lambda y: y*d(y) - 2*ff(y)
    rph = brentq(g, 2.0*Mk, 3.5*Mk)
    return rph, rph/math.sqrt(ff(rph))
for ms in (3, 10, 30):
    Mk = ms*gms
    # (A) repo choice: Hayward with fixed ell  <=> q_a = M
    hA = horizons(Mk, ell)
    # (B) paper's extremal choice q_a = 16 M^3/(27 ell^2)  <=> ell_H = 4M/(3 sqrt 3)
    qB = 16*Mk**3/(27*ell**2); lHB = math.sqrt(qB*ell**2/Mk)
    rphA, bA = shadow(Mk, ell); rphB, bB = shadow(Mk, lHB)
    rows.append({'M_Msun': ms, 'GM_km': Mk,
      'A_qa_km(=M)': Mk, 'A_ellH_km': ell, 'A_r_minus_km': hA[0], 'A_r_plus_km': hA[-1],
      'A_kappa_minus_per_km': kappa(Mk, ell, hA[0]), 'A_kappa_plus_per_km': kappa(Mk, ell, hA[-1]),
      'A_shadow_b_over_M': bA/Mk,
      'B_qa_km': qB, 'B_qa_over_M': qB/Mk, 'B_ellH_km': lHB, 'B_ellH_over_ell': lHB/ell,
      'B_r_H_km(=4M/3)': 4*Mk/3, 'B_r_H_over_r_Schw': (4*Mk/3)/(2*Mk),
      'B_photon_sphere_over_M': rphB/Mk, 'B_shadow_b_over_M': bB/Mk, 'Schw_shadow_b_over_M': math.sqrt(27),
      'B_shadow_shift_vs_Schw': bB/Mk/math.sqrt(27) - 1})
out['rows'] = rows
print(json.dumps(out, indent=1))
