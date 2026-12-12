# Q6: what could "x_BBN/x_s = 3.90e34" be? Post hoc candidates only; the definition of x_s is not given.
import json, math
hbarc_cm = 0.1973269804e-13
def rho_rad(T, g): return math.pi**2 / 30 * g * T**4
out = {'quoted': 3.90e34, 'candidates': {}}
for h in (0.674, 0.70):
    rc0 = 1.0537e-5 * h**2 * hbarc_cm**3
    for T in (0.7e-3, 0.8e-3, 1.0e-3):
        for g in (3.36, 10.75):
            v = rho_rad(T, g) / rc0
            out['candidates'][f'rho_rad(T={T*1e3:.1f} MeV, g={g}) / rho_crit_today(h={h})'] = {'value': v, 'rel_dev': v / 3.90e34 - 1}
# nuclear saturation as "s": rho_BBN / eps_sat is << 1, so "s" = saturation is excluded
eps_sat = 0.16 * (0.939 - 0.016) * 0.1973269804**3
out['rho_rad(1 MeV, 10.75)/eps_sat (excluded: far below 1)'] = rho_rad(1e-3, 10.75) / eps_sat
# what temperature is implied if x_s is today's critical density (h = 0.674), g = 10.75
rc0 = 1.0537e-5 * 0.674**2 * hbarc_cm**3
out['T_implied_MeV (x_s = today, g=10.75)'] = 1e3 * (3.90e34 * rc0 / (math.pi**2 / 30 * 10.75))**0.25
out['T_implied_MeV (x_s = today, g=3.36)'] = 1e3 * (3.90e34 * rc0 / (math.pi**2 / 30 * 3.36))**0.25
out['status'] = ('one reading fits within 1 percent: radiation density at T = 0.8 MeV with g = 10.75 over today\'s critical density. '
                 'It uses two free choices (T, g), so the fit is weak evidence. Whatever x_s is, the ratio does not depend on rho_c at all: '
                 'it is a ratio of two standard-cosmology densities and says nothing about the bounce sector.')
json.dump(out, open('q6b_xbbn_candidates.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
