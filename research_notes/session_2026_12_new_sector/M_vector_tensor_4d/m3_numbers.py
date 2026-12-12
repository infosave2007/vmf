"""M2/M3 numbers. Regular family f = 1 - 2 M r^2/(r^3 + 2 q_a ell^2) (paper eq. (11), verified in m1).
Hayward scale of an object: ell_H^2 = q_a ell^2 / M.  No fitting: ell = 2.2017 km is the only model number used."""
import json
import mpmath as mp
mp.mp.dps = 40
GM_sun = mp.mpf('1.32712440018e20'); c = mp.mpf(299792458)
Msun_km = GM_sun / c**2 / 1000            # 1.476625 km
ell = mp.mpf('2.2017')                    # km, coupling of the action if identified with the repo value
out = {'GMsun_over_c2_km': float(Msun_km), 'ell_km': float(ell)}
Mcrit = 3 * mp.sqrt(3) * ell / 4
out['M_crit_Hayward_Msun'] = float(Mcrit / Msun_km)


def analyse(M, g):
    """f = 1 - 2 M r^2/(r^3 + g), g = 2 q_a ell^2 (km^3). Returns horizons, surface gravities, photon sphere, shadow, ISCO."""
    f = lambda r: 1 - 2 * M * r**2 / (r**3 + g)
    fp = lambda r: mp.diff(f, r)
    roots = [mp.re(z) for z in mp.polyroots([1, -2 * M, 0, g], maxsteps=200, extraprec=200) if abs(mp.im(z)) < mp.mpf(10)**-20 and mp.re(z) > 0]
    roots.sort()
    res = {}
    if len(roots) == 2:
        rm, rp = roots
        res.update(r_minus_km=float(rm), r_plus_km=float(rp), kappa_minus_per_km=float(fp(rm) / 2), kappa_plus_per_km=float(fp(rp) / 2))
    else:
        res.update(r_minus_km=None, r_plus_km=None)
    rph = mp.findroot(lambda r: r * fp(r) - 2 * f(r), 3 * M)
    bsh = rph / mp.sqrt(f(rph))
    # ISCO: d/dr of L^2(r) = 0 with L^2 = r^3 f'/(2 f - r f')
    L2 = lambda r: r**3 * fp(r) / (2 * f(r) - r * fp(r))
    risco = mp.findroot(lambda r: mp.diff(L2, r), 6 * M)
    res.update(r_photon_over_M=float(rph / M), shadow_over_M=float(bsh / M), shadow_shift_vs_Schw_percent=float((bsh / (3 * mp.sqrt(3) * M) - 1) * 100),
               r_isco_over_M=float(risco / M), isco_shift_vs_Schw_percent=float((risco / (6 * M) - 1) * 100))
    return res


rows = []
for m in (3, 10, 30):
    M = m * Msun_km
    # choice A: q_a = M (original Hayward, ell_H = ell for every mass)
    A = analyse(M, 2 * M * ell**2)
    A.update(q_a_km=float(M), q_a_over_M=1.0, ell_H_km=float(ell))
    # choice B: extremal hair q_a = 16 M^3/(27 ell^2)
    qB = 16 * M**3 / (27 * ell**2)
    gB = 2 * qB * ell**2
    # horizon is a double root r = 4M/3; perturb nothing, report analytically
    f = lambda r: 1 - 2 * M * r**2 / (r**3 + gB)
    rH = 4 * M / 3
    B = dict(q_a_km=float(qB), q_a_over_M=float(qB / M), q_a_over_M_formula_check=float((M / Mcrit)**2), ell_H_km=float(mp.sqrt(qB * ell**2 / M)),
             ell_H_over_M=float(mp.sqrt(qB * ell**2 / M) / M), r_H_km=float(rH), f_at_rH=float(f(rH)), fprime_at_rH_per_km=float(mp.diff(f, rH)),
             r_H_over_Schw=float(rH / (2 * M)))
    rph = mp.findroot(lambda r: r * mp.diff(f, r) - 2 * f(r), 2.6 * M)
    bsh = rph / mp.sqrt(f(rph))
    L2 = lambda r: r**3 * mp.diff(f, r) / (2 * f(r) - r * mp.diff(f, r))
    risco = mp.findroot(lambda r: mp.diff(L2, r), 5.5 * M)
    B.update(r_photon_over_M=float(rph / M), shadow_over_M=float(bsh / M), shadow_shift_vs_Schw_percent=float((bsh / (3 * mp.sqrt(3) * M) - 1) * 100),
             r_isco_over_M=float(risco / M), isco_shift_vs_Schw_percent=float((risco / (6 * M) - 1) * 100),
             keeps_ell_2p2017_km=False, keeps_Mcrit_1p9369=False)
    # choice C: constants identical for all objects, q_a = q0 fixed. Take q0 = the value that makes THIS table's first mass extremal? No: no new numbers.
    # General statement only: kappa_minus = 0 iff M = (27 ell^2 q0/16)^(1/3).
    rows.append({'M_Msun': m, 'M_km': float(M), 'choice_A_qa_eq_M': A, 'choice_B_extremal_hair': B})
out['rows'] = rows
out['fixed_constants_statement'] = 'With ell and q_a the same for all objects, f has a degenerate horizon only for the single mass M = (27 ell^2 q_a/16)^(1/3). With q_a = M (Hayward) this is M = 3 sqrt(3) ell/4.'
out['type_of_extremality'] = 'Degenerate root of r^3 - 2 M r^2 + 2 q_a ell^2 is the merger of r_minus and r_plus (double root r = 4M/3): fully extremal, kappa_plus = kappa_minus = 0. kappa_minus = 0 with kappa_plus > 0 does not occur in this family (a cubic with a double root has no further positive simple root above it: third root is -2M/3).'
# stability of the tuning: q_a fixed, M -> M (1+delta): kappa_pm
tun = []
M = 10 * Msun_km; q0 = 16 * M**3 / (27 * ell**2)
for d in ('1e-6', '1e-4', '1e-2'):
    dd = mp.mpf(d)
    r = analyse(M * (1 + dd), 2 * q0 * ell**2)
    est = mp.mpf(3) / 4 * mp.sqrt(dd) / M
    tun.append({'delta_M_over_M': float(dd), 'kappa_minus_per_km': r['kappa_minus_per_km'], 'kappa_plus_per_km': r['kappa_plus_per_km'],
                'estimate_3sqrt(delta)/(4M)_per_km': float(est), 'efold_time_1_over_abs_kappa_minus_ms': float(1 / abs(mp.mpf(r['kappa_minus_per_km'])) * 1000 / c * 1000)})
out['tuning_under_accretion_M10_qa_fixed'] = tun
json.dump(out, open('m3_numbers.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
