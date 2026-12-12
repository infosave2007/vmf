# Verifier, Q1 / Q6 / Q7 arithmetic. Independent script: SI route via scipy.constants (checker used natural units).
import json, math
from scipy import constants as C
hbar, c, G, e = C.hbar, C.c, C.G, C.e
GeV = 1e9 * e                       # J
Msun = 1.98847e30                   # kg (IAU nominal GM_sun / G)
out = {}
# --- NVG scale, SI route ---
W0 = 0.859 * GeV; lam = 1.05
eps_c = lam * W0**4 / 4 / (hbar * c)**3          # J / m^3
rho_c_mass = eps_c / c**2                         # kg / m^3
E_NVG = (eps_c * (hbar * c)**3)**0.25 / GeV       # GeV
l = math.sqrt(3 * c**2 / (8 * math.pi * G * rho_c_mass))
# Hayward: f = 1 - 2 m r^2 / (r^3 + 2 m l^2), m = GM/c^2; extremal at m = 3 sqrt(3) l / 4
m_crit = 3 * math.sqrt(3) / 4 * l
out['NVG'] = {'rho_c_GeV4': lam * 0.859**4 / 4, 'E_NVG_GeV': E_NVG, 'rho_c_kg_m3': rho_c_mass,
              'l_km': l / 1e3, 'M_crit_Msun': m_crit * c**2 / G / Msun}
# --- ratio ---
E_GUT = 3.20e16
out['ratio_density'] = (E_GUT / E_NVG)**4
out['ratio_quoted'] = 7.35e66
out['ratio_rel_dev'] = out['ratio_density'] / 7.35e66 - 1
out['ratio_with_E_NVG_rounded_0.615'] = (E_GUT / 0.615)**4
out['E_GUT_needed_for_7.35e66'] = E_NVG * (7.35e66)**0.25
# --- reheating temperature if all of rho_c is thermalised ---
T = {}
for g in (10.75, 17.25, 61.75, 106.75):
    T[str(g)] = (30 * out['NVG']['rho_c_GeV4'] / (math.pi**2 * g))**0.25
out['T_max_GeV_by_gstar'] = T
out['T_EW_GeV_from_memory'] = 160.0
out['T_EW_over_T_max(g=61.75)'] = 160.0 / T['61.75']
# --- Q6 candidates ---
m_om = 0.7826
hc = hbar * c / GeV * 1e15         # GeV fm
n0 = 0.16                           # fm^-3
eps_sat = n0 * (0.939 - 0.016) * hc**3      # GeV^4 (energy density of saturated matter, E/A = -16 MeV)
out['Q6'] = {'(m_omega/E_GUT)^4': (m_om / E_GUT)**4, 'eps_sat/E_GUT^4': eps_sat / E_GUT**4,
             'rho_c_NVG/E_GUT^4': out['NVG']['rho_c_GeV4'] / E_GUT**4, 'quoted': 3.57e-67,
             'W0^4/E_GUT^4': 0.859**4 / E_GUT**4, '(M_N/E_GUT)^4': (0.939 / E_GUT)**4,
             'eps_sat_GeV4': eps_sat}
out['Q6']['rel_dev_m_omega'] = out['Q6']['(m_omega/E_GUT)^4'] / 3.57e-67 - 1
# E_GUT that makes (m_omega/E)^4 = 3.57e-67 exactly
out['Q6']['E_GUT_implied_by_x_nuc'] = m_om / (3.57e-67)**0.25
# x_BBN / x_s = 3.90e34: candidates (rho_c cancels in any ratio of two x = rho/rho_c)
H0 = 67.4e3 / 3.0856775814913673e22
rho_crit = 3 * H0**2 / (8 * math.pi * G)                       # kg/m3
rho_crit_GeV4 = rho_crit * c**2 * (hbar * c)**3 / GeV**4
def rho_rad(T_GeV, g): return math.pi**2 / 30 * g * T_GeV**4
cand = {}
for Tm in (0.07e-3, 0.1e-3, 0.8e-3, 1e-3):
    for g in (3.36, 10.75):
        cand[f'rad T={Tm*1e3:.2f} MeV g={g} / rho_crit0'] = rho_rad(Tm, g) / rho_crit_GeV4
        cand[f'rad T={Tm*1e3:.2f} MeV g={g} / eps_sat'] = rho_rad(Tm, g) / eps_sat
        cand[f'rad T={Tm*1e3:.2f} MeV g={g} / (0.3 rho_crit0)'] = rho_rad(Tm, g) / (0.315 * rho_crit_GeV4)
out['Q6']['x_BBN_over_x_s_candidates'] = cand
out['Q6']['x_BBN_over_x_s_quoted'] = 3.90e34
out['Q6']['rho_crit0_GeV4'] = rho_crit_GeV4
# T needed for the ratio to rho_crit0 to be exactly 3.90e34, per g
out['Q6']['T_MeV_needed_g10.75_vs_rho_crit0'] = 1e3 * (3.90e34 * rho_crit_GeV4 * 30 / (math.pi**2 * 10.75))**0.25
out['Q6']['T_MeV_needed_g3.36_vs_rho_crit0'] = 1e3 * (3.90e34 * rho_crit_GeV4 * 30 / (math.pi**2 * 3.36))**0.25
# --- Q7: core scale for a GUT limiting density ---
rho_GUT_mass = E_GUT**4 * GeV**4 / (hbar * c)**3 / c**2
l_GUT = math.sqrt(3 * c**2 / (8 * math.pi * G * rho_GUT_mass))
out['Q7'] = {'l_GUT_m': l_GUT, 'M_crit_GUT_kg': 3 * math.sqrt(3) / 4 * l_GUT * c**2 / G,
             'l_NVG/l_GUT': l / l_GUT, 'sqrt(ratio_density)': math.sqrt(out['ratio_density']),
             'Planck_length_m': math.sqrt(hbar * G / c**3), 'l_GUT/l_Planck': l_GUT / math.sqrt(hbar * G / c**3)}
# density at the electroweak epoch over rho_c^NVG
out['Q7']['rho(T=160 GeV, g=106.75)/rho_c_NVG'] = rho_rad(160.0, 106.75) / out['NVG']['rho_c_GeV4']
# mean density inside the horizon of a Schwarzschild hole equals rho_c^NVG/2 at which mass? (rho_mean = 3 c^6/(32 pi G^3 M^2))
out['Q7']['M_where_mean_density_inside_r_s_equals_rho_c_NVG_Msun'] = math.sqrt(3 * c**6 / (32 * math.pi * G**3 * rho_c_mass)) / Msun
# --- x today ---
out['x_today'] = {'NVG': rho_crit_GeV4 / out['NVG']['rho_c_GeV4'], 'GUT': rho_crit_GeV4 / E_GUT**4}
json.dump(out, open('v1_numbers.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
