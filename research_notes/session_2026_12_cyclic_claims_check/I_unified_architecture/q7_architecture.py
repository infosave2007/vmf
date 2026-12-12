# Q7: bookkeeping of the architecture claim. Numbers: core scale implied by a GUT-scale limiting density,
# parameter count against matched observables, shared quantities between blocks.
import json, math
out = {}
G = 6.67430e-11; c = 2.99792458e8; Msun = 1.98847e30; hbarc = 0.1973269804e-15  # GeV m
GeV_J = 1.602176634e-10
def l_of_E(E_GeV, lam_over_4=1.0):
    rho = lam_over_4 * E_GeV**4 * GeV_J / hbarc**3 / c**2   # kg/m3
    return math.sqrt(3 * c**2 / (8 * math.pi * G * rho))
l_nvg = l_of_E((1.05 * 0.859**4 / 4)**0.25)
l_gut = l_of_E(3.20e16)
Mcrit = lambda l: (3 * math.sqrt(3) / 4) * l * c**2 / G
out['core_scale'] = {
 'l_NVG_km (from rho_c = lambda W0^4/4)': l_nvg / 1e3,
 'M_crit_NVG_Msun': Mcrit(l_nvg) / Msun,
 'l_if_limiting_density_is_GUT_m': l_gut,
 'M_crit_if_GUT_kg': Mcrit(l_gut),
 'ratio_l_NVG/l_GUT': l_nvg / l_gut,
 'check sqrt(7.34e66)': math.sqrt((3.20e16 / (1.05 * 0.859**4 / 4)**0.25)**4),
 'Planck_length_m': 1.616255e-35,
 'l_GUT/l_Planck': l_gut / 1.616255e-35,
}
# x = rho/rho_c at several epochs for both scales (G_cosmo/G = 1 - 2x in the repo law)
def rho_rad(T, g): return math.pi**2 / 30 * g * T**4
ep = {'BBN T=1 MeV g=10.75': rho_rad(1e-3, 10.75), 'QCD T=150 MeV g=61.75': rho_rad(0.15, 61.75),
      'EW T=160 GeV g=106.75': rho_rad(160.0, 106.75), 'T=1e15 GeV g=106.75': rho_rad(1e15, 106.75)}
rc = {'NVG': 1.05 * 0.859**4 / 4, 'GUT': 3.2e16**4}
out['x_at_epochs'] = {k: {s: v / r for s, r in rc.items()} for k, v in ep.items()}

out['shared_quantities'] = {
 'Block1/2 (GUT cuscuton cosmology)': ['rho_c^GUT', 'mu', 'U(Psi)', 'V(phi)', 'eps', 'second field and its kinetic coupling', 'conversion', 'reheating', 'M_*', 'c4', 'c6', 'cycle asymmetry (73.4 e-folds)'],
 'Block3 (RMF)': ['W0 = 859 MeV', 'lambda_W = 1.05', 'g_s', 'g_omega', 'm_omega = 782.6 MeV', 'b3', 'b4', 'b6', 'zeta', 'isovector couplings'],
 'Track2 (regular black holes)': ['l = 2.201673 km = sqrt(3 c^2/(8 pi G rho_c)), rho_c = lambda_W W0^4/4', 'M_crit = (3 sqrt3/4) l c^2/G = 1.9369 Msun'],
 'shared Block1/2 with Block3': ['G, hbar, c', 'Standard Model as a label'],
 'shared Block1/2 with Track2': ['G, c'],
 'shared Block3 with Track2': ['W0, lambda_W (l is computed from them)'],
 'shared by all three': ['G, hbar, c only'],
}
out['parameter_count_Block1_2'] = {
 'free functions (at least)': ['U(Psi) cuscuton potential', 'V(phi) ekpyrotic potential incl. its end and the dark-energy branch', 'kinetic coupling of the second field', 'conversion (bending) profile', 'reheating/entropy source'],
 'numbers (at least)': ['rho_c', 'plateau height', 'contrast', 'V0', 'eps (or c)', 'end-of-ekpyrosis scale', 'kinetic coupling b', 'conversion strength', 'conversion duration', 'reheating efficiency', 'entropy per cycle', 'M_*', 'c4', 'c6'],
 'count_numbers_min': 14,
 'observables_matched': {'equalities': ['A_s', 'n_s'], 'inequalities': ['f_NL within Planck', 'r below bound']},
 'equalities': 2, 'degrees_of_freedom_left': 14 - 2,
}
json.dump(out, open('q7_architecture.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
