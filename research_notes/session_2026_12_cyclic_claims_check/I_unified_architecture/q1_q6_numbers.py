# Q1 and Q6: scales of the NVG threshold density and candidate identifications of quoted numbers.
# Natural units hbar = c = k_B = 1. No parameter is tuned; all candidate definitions are listed.
import json, math
W0 = 0.859          # GeV, repo README_RU.md:34
lam = 1.05          # repo README_RU.md:34
E_GUT = 3.20e16     # GeV, quoted
m_omega = 0.7826    # GeV, quoted
hbarc = 0.1973269804  # GeV fm

out = {}
rho_c = lam * W0**4 / 4.0                # GeV^4
E_NVG = rho_c**0.25
out['rho_c_GeV4'] = rho_c
out['rho_c_MeV4'] = rho_c * 1e12
out['E_NVG_GeV'] = E_NVG
out['ratio_density_GUT_over_NVG'] = (E_GUT / E_NVG)**4
out['ratio_using_rounded_0.615'] = (E_GUT / 0.615)**4
out['inverse_ratio'] = (E_NVG / E_GUT)**4
out['rho_c_alt_W0^4_ratio'] = (E_GUT / W0)**4    # the other rho_c used in parts of the repo

# reheating temperature if all of rho_c thermalises: rho = pi^2/30 g* T^4
def T_of_rho(rho, g):
    return (30.0 * rho / (math.pi**2 * g))**0.25
out['T_max_GeV'] = {str(g): T_of_rho(rho_c, g) for g in (10.75, 17.25, 47.5, 61.75, 106.75)}
out['T_max_GUT_GeV'] = {str(g): T_of_rho(E_GUT**4, g) for g in (106.75,)}
T_EW = 160.0  # GeV, electroweak crossover temperature (from memory: lattice value 159.5 +- 1.5 GeV)
out['T_EW_over_T_max(g=61.75)'] = T_EW / T_of_rho(rho_c, 61.75)
out['energy_density_ratio_EW_over_NVG'] = (math.pi**2/30*106.75*T_EW**4) / rho_c

# l and M_crit cross-check from rho_c (repo: l = 2.2017 km, M_crit = 1.9369 Msun)
G = 6.67430e-11; c = 2.99792458e8; Msun = 1.98847e30
GeV_J = 1.602176634e-10
rho_SI = rho_c * GeV_J / (hbarc * 1e-15)**3 / c**2      # kg/m^3
l = math.sqrt(3 * c**2 / (8 * math.pi * G * rho_SI))     # de Sitter core: l^2 = 3c^2/(8 pi G rho_c)
out['rho_c_kg_m3'] = rho_SI
out['l_km'] = l / 1e3
out['M_crit_Msun_(3sqrt3/4) l c^2/G'] = (3*math.sqrt(3)/4) * l * c**2 / G / Msun
out['H_max = c/(2l) [1/s]'] = c / (2*l)
out['Hubble_time_at_rho_c_microsec'] = 1e6 * l / c

# Q6 candidates for x_nuc = 3.57e-67
cands = {}
cands['(m_omega/E_GUT)^4'] = (m_omega / E_GUT)**4
cands['rho_c_NVG/rho_GUT = (E_NVG/E_GUT)^4'] = (E_NVG / E_GUT)**4
cands['(W0/E_GUT)^4'] = (W0 / E_GUT)**4
n0 = 0.16  # fm^-3
eps_sat = n0 * (0.939 - 0.016)            # GeV fm^-3
eps_sat_GeV4 = eps_sat * hbarc**3
cands['eps_sat(n0=0.16, E/A=-16 MeV)/E_GUT^4'] = eps_sat_GeV4 / E_GUT**4
cands['eps_sat/((pi^2/30) g* E_GUT^4), g*=106.75'] = eps_sat_GeV4 / (math.pi**2/30*106.75*E_GUT**4)
cands['(0.2 GeV)^4/E_GUT^4 (Lambda_QCD)'] = (0.2 / E_GUT)**4
cands['(m_N)^4/E_GUT^4'] = (0.939 / E_GUT)**4
out['x_nuc_candidates'] = cands
out['x_nuc_quoted'] = 3.57e-67
out['x_nuc_rel_dev'] = {k: v / 3.57e-67 - 1 for k, v in cands.items()}

# x_BBN/x_s = 3.90e34: candidates. x_s unknown ("s" might be nuclear saturation or something else).
def rho_rad(T_GeV, g):
    return math.pi**2 / 30 * g * T_GeV**4
c2 = {}
for T_MeV in (0.07, 0.1, 1.0, 10.0):
    for g in (3.36, 10.75):
        x_bbn = rho_rad(T_MeV*1e-3, g) / E_GUT**4
        c2[f'x_BBN(T={T_MeV} MeV,g={g})'] = x_bbn
        c2[f'x_nuc(omega)/x_BBN(T={T_MeV} MeV,g={g})'] = cands['(m_omega/E_GUT)^4'] / x_bbn
out['x_BBN_candidates'] = c2
# what T would make x_nuc/x_BBN or x_BBN/x_today = 3.90e34?
# (a) rho_omega / rho_BBN = 3.9e34  -> T
for g in (3.36, 10.75):
    T = (m_omega**4 / 3.9e34 / (math.pi**2/30*g))**0.25
    out[f'T_BBN_if_m_omega^4/rho_rad=3.9e34 (g={g}) [keV]'] = T*1e6
# (b) rho_BBN / rho_crit_today
h = 0.674
rho_crit_today_GeV4 = 1.0537e-5 * h**2 * (hbarc*1e-13)**3   # 1.0537e-5 h^2 GeV/cm^3
out['rho_crit_today_GeV4'] = rho_crit_today_GeV4
for T_MeV in (0.07, 0.1, 1.0):
    out[f'rho_rad(T={T_MeV} MeV,g=10.75)/rho_crit_today'] = rho_rad(T_MeV*1e-3, 10.75)/rho_crit_today_GeV4
    out[f'rho_rad(T={T_MeV} MeV,g=3.36)/rho_crit_today'] = rho_rad(T_MeV*1e-3, 3.36)/rho_crit_today_GeV4
out['x_today = rho_crit_today/rho_c_NVG (repo: 2.6e-46)'] = rho_crit_today_GeV4 / rho_c
out['x_today_GUT = rho_crit_today/E_GUT^4'] = rho_crit_today_GeV4 / E_GUT**4
json.dump(out, open('q1_q6_numbers.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
