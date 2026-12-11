"""Candidate A, step 3: exterior of stars and black holes with the mimetic limiting-curvature sector.

Mimetic congruence outside: E = 1 radial geodesics (phi = Lemaitre/PG time), chi = -(3/2) sqrt(r_s/r^3) exactly
on Schwarzschild, so s = |chi|/K_max = ell sqrt(r_s/r^3). Test-field stress of the F sector, to leading order:
rho_f = rho_c (s^2/4 + sqrt(1-s^2)/2 - 1/2) ~ -rho_c s^4/16.
Mass deficit outside radius r (8 pi G = 1): delta r_s(r) = int_r^inf |rho_f| r'^2 dr'  => delta r_s / r_s ~ s^2/16 ... computed exactly.
"""
import json
import numpy as np
from scipy.integrate import quad, solve_ivp

ell = 2.2017
Km = 1.5 / ell
rc = 4.0 / 3.0 * Km**2      # 1/km^2 (8 pi G = 1)
rs_sun = 2.95325
AU = 1.495979e8
R_sun = 6.957e5
c_kms = 2.998e5


def s_of(r, rs):
    return ell * np.sqrt(rs / r**3)


def rho_f(r, rs):
    s = s_of(r, rs)
    if s < 1e-3:   # series avoids cancellation: -s^4/16 - s^6/32 - 5 s^8/256
        return rc * (-s**4 / 16 - s**6 / 32 - 5 * s**8 / 256)
    return rc * (s**2 / 4 + np.sqrt(1 - s**2) / 2 - 0.5)


def delta_rs_rel(r, rs):
    if s_of(r, rs) < 1e-3:   # analytic leading order: ell^2 r_s/(16 r^3) = s^2/16
        return s_of(r, rs)**2 / 16
    v = quad(lambda x: -rho_f(x, rs) * x**2, r, np.inf, limit=400, epsabs=0, epsrel=1e-10)[0]
    return v / rs

out = {}
cases = {
    'Sun_surface (Cassini, impact ~R_sun)': (rs_sun, R_sun),
    'Mercury orbit': (rs_sun, 5.79e7),
    'Sun at 1 AU (LLR, solar part)': (rs_sun, AU),
    'Earth surface (LLR, Earth part)': (8.870e-6, 6371.0),
    '10 Msun horizon': (10 * rs_sun, 10 * rs_sun),
    '10 Msun light ring 1.5 r_s': (10 * rs_sun, 15 * rs_sun),
    '100 Msun light ring': (100 * rs_sun, 150 * rs_sun),
    '2 Msun horizon': (2 * rs_sun, 2 * rs_sun),
    'Sgr A* light ring (4.3e6)': (4.3e6 * rs_sun, 1.5 * 4.3e6 * rs_sun),
    'M87* light ring (6.5e9)': (6.5e9 * rs_sun, 1.5 * 6.5e9 * rs_sun),
}
for k, (rs, r) in cases.items():
    s = s_of(r, rs)
    out[k] = {'s': s, 's2': s**2, 'rho_f_over_rho_c': rho_f(r, rs) / rc,
              'delta_rs_over_rs_outside_r': delta_rs_rel(r, rs),
              'conservative_|gamma-1|_bound_s2': s**2}
out['note_gamma'] = ('gamma-1 and perihelion shifts are bounded by the metric deviation delta r_s/r_s ~ s^2/16; '
                     's^2 used as a conservative bound (factor ~16 margin).')
out['Cassini_margin'] = 2.3e-5 / out['Sun_surface (Cassini, impact ~R_sun)']['s2']
out['min_BH_mass_for_s<1_at_horizon_Msun'] = ell / rs_sun
out['interior_E1_congruence_s=1_radius_km'] = {f'{m:g}': (ell**2 * m * rs_sun)**(1 / 3) for m in [2, 10, 1e6]}

# exterior gradient instability along the infall congruence with cutoff k_phys <= K_max:
# Gamma = |c_s| K_max with c_s^2 = -(1 - sqrt(1-s^2))/3 ~ -s^2/6 ; infall speed sqrt(r_s/r)
# => dN/dln r = 3/(2 sqrt 6) = 0.612 (small s)
out['exterior_growth_index_dN_dlnr'] = 3 / (2 * np.sqrt(6))
out['exterior_growth_e_folds_1Mpc_to_Rsun'] = 3 / (2 * np.sqrt(6)) * np.log(3.086e19 / R_sun)
out['exterior_growth_e_folds_10r_s_to_r_s'] = 3 / (2 * np.sqrt(6)) * np.log(10)

# ----- stellar interior: E = 1 congruence through the centre -----
# Lane-Emden n = 3 for the Sun's central potential
def le(xi, y, n=3):
    th, dth = y
    return [dth, -max(th, 0)**n - 2 * dth / xi]
xi0 = 1e-6
sol = solve_ivp(le, [xi0, 10], [1 - xi0**2 / 6, -xi0 / 3], rtol=1e-11, atol=1e-13, dense_output=True,
                events=lambda xi, y: y[0])
xi1 = sol.t_events[0][0]
dth1 = abs(sol.y_events[0][0][1])
Phi_c_over_GM_R = -(1 + 1 / (xi1 * dth1))
Phi_c = Phi_c_over_GM_R * 0.5 * rs_sun / R_sun   # Phi/c^2
uc = np.sqrt(np.exp(-2 * Phi_c) - 1)             # gamma v at centre for E = 1
r_caustic_sun = 2 * uc / Km                       # |chi| = 2 u/r reaches K_max
out['Sun_centre'] = {'xi1': xi1, 'xi1_dtheta1': xi1 * dth1, 'Phi_c_over_(GM/R)': Phi_c_over_GM_R,
                     'Phi_c_over_c2': Phi_c, 'gamma_v_centre': uc, 'r_limit_km': r_caustic_sun,
                     'r_limit_m': r_caustic_sun * 1e3}
# neutron star: e^{Phi_c} ~ 0.55-0.7 for 1.4 Msun (typical EOS)
ns = {}
for ePhi in [0.55, 0.62, 0.70]:
    u = np.sqrt(1 / ePhi**2 - 1)
    ns[f'e^Phi_c={ePhi}'] = {'gamma_v': u, 'r_limit_km': 2 * u / Km}
out['NS_centre'] = ns
# density scale
MeV4_to_gcc = 1.0 / (197.327e-13)**3 * 1.602177e-6 / (2.998e10)**2
rho_c_gcc = 1.4292e11 * MeV4_to_gcc
out['rho_c_g_cm3'] = rho_c_gcc
out['F_sector_energy_density_at_s=1_over_rho_c'] = 0.25 * (-1)
# crude mass of the limiting region (negative energy, |rho_f| = rho_c/4 over the ball): estimate only
for name, rlim in [('Sun', r_caustic_sun), ('NS_e^Phi=0.62', ns['e^Phi_c=0.62']['r_limit_km'])]:
    vol = 4 / 3 * np.pi * (rlim * 1e5)**3
    m = 0.25 * rho_c_gcc * vol
    out[f'{name}_limit_region_|mass|_g'] = m
    out[f'{name}_limit_region_|mass|_Msun'] = m / 1.989e33
    out[f'{name}_limit_region_potential_|Phi|/c2'] = (8 * np.pi * 6.674e-8 * 0.25 * rho_c_gcc / 2.998e10**2) * (rlim * 1e5)**2 / 6

json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
