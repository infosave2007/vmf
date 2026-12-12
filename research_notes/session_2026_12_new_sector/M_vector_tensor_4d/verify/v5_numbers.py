"""Verifier, M3/M4/M6/M7 numbers. Own code (mpmath), no import from the builder."""
import json
import mpmath as mp
mp.mp.dps = 40
GMsun_km = mp.mpf('1.476625')           # G Msun / c^2 in km
ell = mp.mpf('2.2017')
res = {}
Mcrit = 3 * mp.sqrt(3) * ell / 4
res['M_crit_km'] = float(Mcrit); res['M_crit_Msun'] = float(Mcrit / GMsun_km)


def analyse(M, c):
    """f = 1 - 2 M r^2/(r^3 + c),  c = 2 q_a ell^2"""
    f = lambda r: 1 - 2 * M * r**2 / (r**3 + c)
    df = lambda r: mp.diff(f, r)
    roots = [r for r in mp.polyroots([1, -2 * M, 0, c], maxsteps=200, extraprec=200)]
    real = sorted([mp.re(r) for r in roots if abs(mp.im(r)) < mp.mpf(10)**(-15) * (1 + abs(r))])
    pos = [r for r in real if r > 0]
    out = {'roots_km': [float(r) for r in real]}
    if len(pos) == 2 and abs(pos[1] - pos[0]) > mp.mpf(10)**(-10) * pos[1]:
        out['r_minus_km'] = float(pos[0]); out['r_plus_km'] = float(pos[1])
        out['kappa_minus_per_km'] = float(df(pos[0]) / 2); out['kappa_plus_per_km'] = float(df(pos[1]) / 2)
    # photon sphere: 2 f - r f' = 0  (outermost)
    g = lambda r: 2 * f(r) - r * df(r)
    rph = mp.findroot(g, 3 * M)
    b = rph / mp.sqrt(f(rph))
    out['r_ph_over_M'] = float(rph / M); out['shadow_b_over_M'] = float(b / M)
    out['shadow_shift_percent'] = float((b / (3 * mp.sqrt(3) * M) - 1) * 100)
    # ISCO: 3 f f' - 2 r f'^2 + r f f'' = 0
    d2f = lambda r: mp.diff(f, r, 2)
    isco = lambda r: 3 * f(r) * df(r) - 2 * r * df(r)**2 + r * f(r) * d2f(r)
    ri = mp.findroot(isco, 6 * M)
    out['r_isco_over_M'] = float(ri / M); out['isco_radius_shift_percent'] = float((ri / (6 * M) - 1) * 100)
    return out


tab = {}
for m in (3, 10, 30):
    M = m * GMsun_km
    A = analyse(M, 2 * M * ell**2)                      # choice A: q_a = M (repo metric)
    qB = 16 * M**3 / (27 * ell**2)                      # choice B: extremal hair, paper eq. (12)
    B = analyse(M, 2 * qB * ell**2)
    # explicit check of the degenerate root and of f, f' there
    f = lambda r: 1 - 2 * M * r**2 / (r**3 + 2 * qB * ell**2)
    rH = 4 * M / 3
    B.update({'q_a_km': float(qB), 'q_a_over_M': float(qB / M), 'q_a_over_M_from_(M/Mcrit)^2': float((M / Mcrit)**2),
              'ell_H_km': float(mp.sqrt(qB * ell**2 / M)), 'ell_H_over_M': float(mp.sqrt(qB * ell**2 / M) / M),
              'r_H_km': float(rH), 'f(r_H)': float(f(rH)), 'fprime(r_H)': float(mp.diff(f, rH)),
              'fsecond(r_H)*M^2': float(mp.diff(f, rH, 2) * M**2)})
    tab[str(m)] = {'M_km': float(M), 'A_qa=M': A, 'B_extremal': B}
res['table'] = tab
# same constants for all objects: fixed q_a -> single degenerate mass
res['single_mass_for_fixed_qa'] = 'M = (27 ell^2 q_a/16)^(1/3); with q_a = M: M = 3 sqrt(3) ell/4'

# M7: fixed hair q_a tuned to M0, then M = M0 (1 + d)
M0 = 10 * GMsun_km
c0 = 32 * M0**3 / 27
m7 = {}
c_km_s = mp.mpf('299792.458')
for d in ('1e-6', '1e-4', '1e-2'):
    dd = mp.mpf(d); M = M0 * (1 + dd)
    o = analyse(M, c0)
    approx = mp.mpf(3) / 4 * mp.sqrt(dd) / M0
    o['kappa_approx_(3/4)sqrt(d)/M'] = float(approx)
    o['efold_time_ms_1/|kappa_minus|'] = float(1 / abs(mp.mpf(o['kappa_minus_per_km'])) / c_km_s * 1000)
    m7[d] = o
res['M7_fixed_hair_mass_increase_10Msun'] = m7

# M4: sizes
hbarc_MeV_fm = mp.mpf('197.3269804')
mA = mp.mpf('782.6')
lamC_fm = hbarc_MeV_fm / mA
res['compton_length_fm'] = float(lamC_fm)
mA_per_km = 1 / (lamC_fm * mp.mpf('1e-18'))
res['m_A_per_km'] = float(mA_per_km)
ratio = {}
for m in (3, 10, 30):
    M = m * GMsun_km
    for k in (2, 20):
        r = k * M
        # ratio of N m^2 W^r (N = ell^2, ASSUMED normalisation) to 8 ell^2 W_a G^{r a}; G^r_r = -12 ell^2 M^2/(r^3+2 M ell^2)^2
        ratio['%dMsun_r=%dM' % (m, k)] = float(mA_per_km**2 * (r**3 + 2 * M * ell**2)**2 / (96 * M**2 * ell**2))
res['M4_ratio_mass_term_to_Einstein_term_N=ell^2_assumed'] = ratio

# M6: ell from rho_c
G_N = mp.mpf('6.67430e-11'); c = mp.mpf('2.99792458e8'); MeV = mp.mpf('1.602176634e-13')
hbarc_m = hbarc_MeV_fm * mp.mpf('1e-15')      # MeV m
rho_c = mp.mpf('1.4292e11')                   # MeV^4
eps_SI = rho_c / hbarc_m**3 * MeV             # J/m^3
res['ell_km_from_rho_c'] = float(mp.sqrt(3 * c**4 / (8 * mp.pi * G_N * eps_SI)) / 1000)
res['rho_max_branch_only_A_MeV4'] = float(rho_c / 4)
json.dump(res, open('v5_numbers.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
