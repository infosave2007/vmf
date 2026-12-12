# Q2: amplitude of curvature perturbations in the entropic (two-field ekpyrotic) mechanism.
# Units: reduced Planck mass M_Pl = 1 (8 pi G = 1), hbar = c = 1.
# Derivation (own, checked against Lehners et al. hep-th/0702153 eq. (4.5) and Lehners 0806.1245 eqs. (126),(127)):
#  ekpyrotic scaling solution: a ~ (-t)^(1/eps), H = 1/(eps t), V = -(eps-3)/(eps^2 t^2) ~ -1/(eps t^2),
#  entropy mode: ds'' + (k^2 - 2/t^2) ds = 0 (a ~ const for eps >> 1) -> ds_k = sqrt(-pi t/4) H^(1)_{3/2}(-k t)
#  late: |ds_k|^2 -> 1/(2 k^3 t^2), Delta_s^2 = k^3 |ds_k|^2/(2 pi^2) = 1/(4 pi^2 t^2) = eps |V_end| /(4 pi^2)
#  conversion: zeta = -(2H/sigma_dot) * int(theta_dot ds) dt = kappa * ds,  kappa = sqrt(2/eps_c) * (effective turning angle)
#  => A_s = kappa^2 * eps * |V_end| / (4 pi^2)        [linear in |V_end| at fixed eps, kappa]
#  total energy density at the end of ekpyrosis: rho_end = 3 H^2 = 3/(eps^2 t^2) = 3 |V_end| / eps
#  => A_s = kappa^2 * eps^2 * rho_end / (12 pi^2) = (kappa * eps * H_end / (2 pi))^2
import json, math
import mpmath as mp

out = {}
# 1. numerical check of the entropy-mode amplitude
def P_s(k, t):
    x = -k * t
    ds = mp.sqrt(mp.pi * (-t) / 4) * mp.hankel1(mp.mpf(3) / 2, x)
    return float(k**3 * abs(ds)**2 / (2 * mp.pi**2))
t = -1.0
chk = {}
for k in (1e-2, 1e-3, 1e-4):
    chk[str(k)] = {'P_s_numeric': P_s(k, t), 'analytic_1/(4pi^2 t^2)': 1 / (4 * math.pi**2 * t * t)}
out['entropy_mode_check'] = chk

# 2. comparison with hep-th/0702153 eq (4.5): Delta^2 = c^2 |Vmin| gt^2 /(3 pi^2 (1+gt^2)^2), c^2 = 2 eps
#    my formula with kinetic-phase conversion eps_c = 3, instantaneous reflection: effective angle = sin(2 atan gt) = 2 gt/(1+gt^2)
gt = 0.7; eps = 50.0; V = 1e-10
lit = (2 * eps) * V * gt**2 / (3 * math.pi**2 * (1 + gt**2)**2)
kappa = math.sqrt(2.0 / 3.0) * 2 * gt / (1 + gt**2)
mine = kappa**2 * eps * V / (4 * math.pi**2)
out['formula_check_vs_0702153_eq4.5'] = {'literature': lit, 'mine': mine, 'ratio': mine / lit,
                                         'kappa_max_instant_reflection(gt=1)': math.sqrt(2.0 / 3.0)}

# 3. band of energy scales for A_s = 2.1e-9
M_Pl = 2.435e18  # GeV, reduced
A_s = 2.1e-9
out['A_s'] = A_s
out['A_s_from_Planck_ln1e10As=3.044'] = math.exp(3.044) * 1e-10
grid_eps = [10, 30, 100, 300, 1000]
grid_kap = [0.01, 0.03, 0.1, 0.3, 1.0]
tabV = {}; tabR = {}
for e in grid_eps:
    for kp in grid_kap:
        V_end = 4 * math.pi**2 * A_s / (kp**2 * e)
        rho_end = 12 * math.pi**2 * A_s / (kp**2 * e**2)
        tabV[f'eps={e},kappa={kp}'] = M_Pl * V_end**0.25
        tabR[f'eps={e},kappa={kp}'] = M_Pl * rho_end**0.25
out['V_end^(1/4)_GeV'] = tabV
out['rho_end^(1/4)_GeV'] = tabR
out['band_V_end^(1/4)_GeV'] = [min(tabV.values()), max(tabV.values())]
out['band_rho_end^(1/4)_GeV'] = [min(tabR.values()), max(tabR.values())]
out['band_width_energy_V'] = max(tabV.values()) / min(tabV.values())
out['band_width_density_V'] = (max(tabV.values()) / min(tabV.values()))**4
out['band_width_energy_rho'] = max(tabR.values()) / min(tabR.values())
out['band_width_density_rho'] = (max(tabR.values()) / min(tabR.values()))**4

# 4. what does E = 3.20e16 GeV correspond to?
E = 3.20e16
x = (E / M_Pl)**4
out['E_quoted_GeV'] = E
out['(E/M_Pl)^4'] = x
out['(E/M_Pl)^4 / A_s'] = x / A_s
out['kappa^2*eps if |V_end|=E^4'] = 4 * math.pi**2 * A_s / x
out['kappa^2*eps^2 if rho_end=E^4'] = 12 * math.pi**2 * A_s / x
# candidate one-line formulas that could give 3.20e16 (speculative identification, not a derivation)
cand = {
 'inflation formula V=(3 pi^2/2) A_s r M_Pl^4 with r=1': M_Pl * (1.5 * math.pi**2 * A_s)**0.25,
 'V = 4 pi^2 A_s M_Pl^4 (eps*kappa^2=1)': M_Pl * (4 * math.pi**2 * A_s)**0.25,
 'V = 4 pi^2 A_s/3 M_Pl^4 (eps=3,kappa=1)': M_Pl * (4 * math.pi**2 * A_s / 3)**0.25,
 'rho = 12 pi^2 A_s M_Pl^4 (eps*kappa=1)': M_Pl * (12 * math.pi**2 * A_s)**0.25,
 'rho = 24 pi^2 A_s M_Pl^4 (A_s=H^2/(8 pi^2))': M_Pl * (24 * math.pi**2 * A_s)**0.25,
 'rho = A_s M_Pl^4': M_Pl * A_s**0.25,
 'Planck 2018 inflation bound V^(1/4) < 1.6e16 GeV (1807.06211 eq.32)': 1.6e16,
}
out['candidate_origins_of_3.20e16'] = {k: {'E_GeV': v, 'rel_dev': v / E - 1} for k, v in cand.items()}

# 5. what would an NVG-scale end of ekpyrosis give (same eps, kappa as the 3.2e16 point)?
E_NVG = (1.05 * 0.859**4 / 4)**0.25
out['A_s_if_V_end=rho_c_NVG_same_eps_kappa'] = A_s * (E_NVG / E)**4
out['required_eps*kappa^2_at_NVG_scale'] = 4 * math.pi**2 * A_s / (E_NVG / M_Pl)**4
Hmax = 2.99792458e8 / (2 * 2201.67) * 6.582119569e-25  # GeV
out['H_max_NVG_GeV'] = Hmax
out['(H_max/(2 pi M_Pl))^2'] = (Hmax / (2 * math.pi * M_Pl))**2
# 6. bounce density is not V_end: kinetic phase between t_end and bounce, rho ~ a^-6
out['note_bounce_vs_end'] = 'rho_bounce = rho_end*(a_end/a_b)^6 >= rho_end; A_s fixes kappa^2*eps*|V_end| only; rho_c of the cuscuton is a separate parameter bounded below by rho_end'
json.dump(out, open('q2_amplitude_band.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
