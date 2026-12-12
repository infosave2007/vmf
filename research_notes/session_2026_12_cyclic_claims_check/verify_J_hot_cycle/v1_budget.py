#!/usr/bin/env python3
"""P1: own bookkeeping of the quoted e-fold budget (verifier). No import of builder code."""
import json, math
MPL = 2.435e18; T0 = 2.3487e-13; G_RH = 106.75; GS0 = 3.909; GR0 = 3.363
h = 0.674; OL = 0.685; OM = 0.315
H0 = h*2.1332e-42                       # GeV
rho_crit = 3*H0**2*MPL**2
rho_L = OL*rho_crit
out = {}
Eb = 3.2e16; rho_c = Eb**4
out['V_DE_quarter_meV_quoted'] = (1e-112*rho_c)**0.25*1e12
out['rho_L_real_quarter_meV'] = rho_L**0.25*1e12
out['V_DE_over_real_rho_L'] = 1e-112*rho_c/rho_L
out['real_hierarchy_orders_rhoL_over_rho_c'] = math.log10(rho_L/rho_c)
out['E_b_that_would_give_real_rhoL_at_1e-112_GeV'] = (rho_L*1e112)**0.25

# --- real universe from T_reh to today
def rho_rad(T, g): return math.pi**2/30*g*T**4
Treh = 1.01e12
N_reh_today = math.log(Treh/T0) + math.log(G_RH/GS0)/3
out['N_Treh_to_today_real'] = N_reh_today
for zeq in (3400.0, 5729.0):
    Nrad = N_reh_today - math.log(1+zeq)
    out['N_rad_Treh_to_zeq_%d_with_gs' % zeq] = Nrad
# matter era to matter = dark energy (constant Lambda): (1+z)^3 = OL/OM
z_mL = (OL/OM)**(1/3) - 1
out['z_matter_DE_equality_real'] = z_mL
out['N_mat_real_zeq3400'] = math.log(3401/(1+z_mL))
# --- the quoted model: a pure a^-4 fluid with constant g (no g_s steps in the equations)
# radiation era: from rho_r(T_reh) down to rho_eq; rho_r today fixed by T0 and g_rho0 = 3.363 (photons + massless neutrinos)
rho_r_reh = rho_rad(Treh, G_RH)
rho_r_today = rho_rad(T0, GR0)
for zeq in (3400.0, 5729.0):
    rho_eq = rho_r_today*(1+zeq)**4
    out['N_rad_pure_a4_zeq_%d' % zeq] = 0.25*math.log(rho_r_reh/rho_eq)
# hierarchy identity: ln(rho_c/V_DE) = 6 N_kin + 4 N_rad + 3 N_mat (+ O(1) from 2x factors at the era boundaries)
Nk, Nr, Nm, Nd, DN = 6.43, 48.82, 8.00, 19.85, 82.5921
L = 112*math.log(10)
out['identity_N_rad_from_hierarchy'] = (L - 6*Nk - 3*Nm)/4
# with factor 2 at each boundary: rho_c -> K=rho_r: K = rho_c e^{-6Nk}(approx); E = 2K -> radiation: rho_r e^{-4Nr} = rho_m; E=2 rho_m; -> rho_m e^{-3Nm} = rho_phi ~ V
out['identity_exact_boundaries_lnV_over_rhoc_log10'] = -(6*Nk + 4*Nr + 3*Nm)/math.log(10)
out['sum_of_eras'] = Nk + Nr + Nm + Nd
out['sum_minus_DeltaN (contraction e-folds)'] = Nk + Nr + Nm + Nd - DN
out['hot_era_48.82+8.00'] = Nr + Nm
# kination: K = rho_c e^{-6N} (ignoring the short phase near the bounce) = rho_r(T_reh)
out['N_kin_needed_for_Treh_1.01e12'] = math.log(rho_c/rho_r_reh)/6
out['T_reh_from_N_kin_6.43_GeV'] = (rho_c*math.exp(-6*Nk)*30/(math.pi**2*G_RH))**0.25
# max Omega_m for a matter era of N_mat e-folds between rho_r = rho_m and rho_m = rho_L (constant): maximise over a
def max_Om(Nm):
    best = 0
    for i in range(1, 20000):
        x = Nm*i/20000.0     # e-folds after equality
        rm = math.exp(-3*x); rr = math.exp(-4*x); rl = math.exp(-3*Nm)
        best = max(best, rm/(rm+rr+rl))
    return best
out['max_Omega_m_for_N_mat_8.00'] = max_Om(8.00)
out['max_Omega_m_real_universe_N_mat_%.3f' % out['N_mat_real_zeq3400']] = max_Om(out['N_mat_real_zeq3400'])
# z of matter-DE equality in the quoted model: z_eq = 5729, N_mat = 8.00, today when Omega_phi = 0.685
# a_eq/a_mde = e^-8; today: rho_m/rho_L = 0.315/0.685 -> a_today/a_mde = (0.685/0.315)^(1/3) (constant DE)
a_today_over_mde = (OL/OM)**(1/3)
out['model_z_of_matter_DE_equality'] = a_today_over_mde - 1
out['model_z_eq_implied_by_N_mat_8.00_and_constant_DE'] = math.exp(8.00)*a_today_over_mde - 1
out['N_mat_implied_by_z_eq_5729_constant_DE'] = math.log(5730/a_today_over_mde)
out['matter_per_photon_excess_5729_over_3400'] = 5730/3401
# gamma
out['gamma_exp_-3DN'] = '10^%.3f' % (-3*DN/math.log(10)); out['exp_-4DN'] = '10^%.3f' % (-4*DN/math.log(10))
# scales
for E in (3.2e16, 2.25e16, 4.36e16, 1e17):
    Hb = E**2/(math.sqrt(12)*MPL)
    out['H_b_max_GeV_at_E_b_%.3g' % E] = Hb
    out['Mstar_over_H_b_at_E_b_%.3g' % E] = 7.70e14/Hb
out['E_b_where_H_b_equals_Mstar'] = math.sqrt(7.70e14*math.sqrt(12)*MPL)
out['Mstar_check_sqrt(1e-7)*M_Pl'] = math.sqrt(1e-7)*MPL
out['T_reh_window_orders'] = math.log10(1.54e14/2.20e8); out['upper_edge_over_Mstar'] = 1.54e14/7.70e14
out['fNL_sigma_distance'] = abs(-0.364 + 0.9)/5.1
json.dump(out, open('v1_budget.json', 'w'), indent=1)
for k, v in out.items(): print('%-55s %s' % (k, v))
