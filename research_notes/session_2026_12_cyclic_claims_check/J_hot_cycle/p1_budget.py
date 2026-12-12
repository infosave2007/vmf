#!/usr/bin/env python3
"""P1: internal consistency of the quoted budget of 'V4 Hot Big Bang'. Pure bookkeeping, no dynamics.
Units: GeV, reduced Planck mass. Constants as fixed in declared.json."""
import json
import numpy as np
MPL = 2.435e18; T0 = 2.3487e-13; GS_RH = 106.75; G_RH = 106.75; GS0 = 3.909; GR0 = 3.363
h = 0.674; OM, OL = 0.315, 0.685
GEV_PER_HZ = 6.582e-25          # hbar in GeV s
out = {}
# --- scales
Eb = 3.2e16; rho_c = Eb**4
H0 = 100*h*1e3/3.0857e22*GEV_PER_HZ              # GeV
rho_crit = 3*H0**2*MPL**2; rho_L = OL*rho_crit
VDE = 1e-112*rho_c
out['scales'] = {'E_b GeV': Eb, 'rho_c GeV^4': rho_c, 'rho_c / M_Pl^4': rho_c/MPL**4,
                 'V_DE = 1e-112 rho_c, GeV^4': VDE, 'V_DE^(1/4) meV': VDE**0.25*1e12,
                 'H0 GeV': H0, 'rho_Lambda real GeV^4': rho_L, 'rho_Lambda^(1/4) real meV': rho_L**0.25*1e12,
                 'V_DE / rho_Lambda real': VDE/rho_L, 'real rho_Lambda / rho_c': rho_L/rho_c, 'orders (real)': float(-np.log10(rho_L/rho_c)),
                 'H_b = sqrt(rho_c/12)/M_Pl GeV': np.sqrt(rho_c/12)/MPL}
Hb = np.sqrt(rho_c/12)/MPL
Ms = 7.70e14
out['uv_scales'] = {'M_* bound quoted GeV': Ms, 'sqrt(1e-7) M_Pl GeV': float(np.sqrt(1e-7)*MPL), 'M_*/H_b at E_b = 3.2e16': Ms/Hb,
                    'M_*/H_b at E_b = 2.25e16': Ms/(np.sqrt(2.25e16**4/12)/MPL), 'E_b where H_b = M_* (GeV)': float(np.sqrt(Ms*np.sqrt(12)*MPL)),
                    'H_b at E_b = 1e17 GeV': float(np.sqrt(1e17**4/12)/MPL), 'kinetic scale (2 rho_c)^(1/4) / M_*': (2*rho_c)**0.25/Ms,
                    'E_b / M_*': Eb/Ms}
# --- e-folds from T_reh to today
Trh = 1.01e12
def efolds(T1, T2, gs1, gs2):   # a2/a1 with entropy conservation
    return float(np.log(T1/T2) + np.log(gs1/gs2)/3)
N_to_today = efolds(Trh, T0, GS_RH, GS0)
def split(zeq, a_mL):
    Teq = T0*(1 + zeq)
    N_rad = efolds(Trh, Teq, GS_RH, GS0)
    N_rad_pure = float(0.25*np.log(G_RH*Trh**4/(GR0*Teq**4)))      # pure a^-4 fluid, no g* steps, energy bookkeeping
    N_rad_nog = float(np.log(Trh/Teq))
    N_mat = float(np.log(a_mL*(1 + zeq)))
    return {'z_eq': zeq, 'a at matter-DE equality': a_mL, 'N_rad with entropy g_s': N_rad, 'N_rad pure a^-4 fluid (106.75 -> 3.363 in energy)': N_rad_pure,
            'N_rad with no g at all': N_rad_nog, 'N_matter (eq -> rho_m = rho_DE)': N_mat, 'N_matter to today': float(np.log(1 + zeq)),
            'hot era (with g_s)': N_rad + N_mat, 'hot era (pure fluid)': N_rad_pure + N_mat}
a_mL_real = (OM/OL)**(1/3)
out['T_reh_to_today'] = {'T_reh GeV': Trh, 'e-folds T_reh -> today (entropy)': N_to_today, 'without g_s factor': float(np.log(Trh/T0)),
                         'real universe z_eq = 3400': split(3400, a_mL_real),
                         'quoted z_eq = 5729, real Omega_m/Omega_L at a = 1': split(5729, a_mL_real),
                         'quoted': {'radiation': 48.82, 'matter': 8.00, 'sum': 48.82 + 8.00, 'quoted hot era': 56.82}}
# what a_mL makes matter = 8.00 with z_eq = 5729, and what it implies
a_mL_8 = float(np.exp(8.00)/(1 + 5729)); OL_8 = 1/(1 + a_mL_8**3)
# model reading: today fixed by T0; rho_m scaled by (1+z_eq)/(3401); rho_DE = V_DE (4.2 times the real one)
rm_ratio = (1 + 5729)/3401.0
a_mL_model = float((OM*rm_ratio/(OL*VDE/rho_L))**(1/3))
out['matter_era_8.00'] = {'a_mL needed for 8.00 e-folds at z_eq = 5729': a_mL_8, 'redshift of matter-DE equality': 1/a_mL_8 - 1,
                          'Omega_DE at a = 1 implied': OL_8,
                          'model reading (rho_m today = real*(5730/3401), rho_DE = 1e-112 rho_c): a_mL': a_mL_model,
                          'N_matter in this reading': float(np.log(a_mL_model*5730)),
                          'omega_m = Omega_m h^2 implied by z_eq = 5729': 0.315*h*h*rm_ratio, 'real omega_m': 0.315*h*h,
                          'meaning': 'z_eq is set by the ratio c_m/c_r (two free couplings); 5729 instead of 3400 means 1.68 times too much matter per photon; nothing in the model fixes it'}
# max Omega_m for a_mL/a_eq = e^8 (LCDM-like)
x = np.exp(8.0)
a_star = (x**3/3)**0.25
out['max_Omega_m'] = {'for 8.00 e-folds (constant DE)': float(1/(1 + 1/a_star + (a_star/x)**3)), 'quoted': 0.9953,
                      'real universe (a_mL/a_eq = %.0f)' % (a_mL_real*3401): float(1/(1 + 1/((a_mL_real*3401)**3/3)**0.25 + (((a_mL_real*3401)**3/3)**0.25/(a_mL_real*3401))**3))}
# --- kination
Nk = 6.43
f = float(np.exp(-2*Nk))                     # rho_r/K at the bounce if K ~ a^-6, rho_r ~ a^-4, equality after Nk e-folds
rho_eq = rho_c*np.exp(-6*Nk)                 # K = rho_r at the end of kination
Trh_pred = (30*rho_eq/(np.pi**2*G_RH))**0.25
Tmax = (30*f*rho_c/(np.pi**2*G_RH))**0.25
out['kination'] = {'N_kin quoted': Nk, 'f = rho_r/rho_c at the bounce = exp(-2 N_kin)': f,
                   'T_reh predicted from rho_c a^-6 after 6.43 e-folds (GeV)': float(Trh_pred), 'T_reh quoted': Trh, 'ratio': float(Trh_pred/Trh),
                   'N_kin that gives exactly 1.01e12 GeV': float(np.log(rho_c*30/(np.pi**2*G_RH*Trh**4))/6),
                   'temperature of the radiation AT the bounce if thermal (GeV)': float(Tmax), 'T_bounce / M_* bound': float(Tmax/Ms),
                   'T_reh / M_* bound': Trh/Ms}
# reheating diagram points
pts = {}
for c, T in ((3e-2, 2.15e15), (1e-1, 4.63e15), ('main', 1.01e12)):
    Nk_c = float(np.log(rho_c*30/(np.pi**2*G_RH*T**4))/6)
    pts[str(c)] = {'T_reh GeV': T, 'N_kin implied by rho ~ a^-6': Nk_c, 'field travel sqrt(6) N_kin (M_Pl)': float(np.sqrt(6)*Nk_c), 'T_reh / M_*': T/Ms}
pts['scaling'] = {'T ratio between c = 3e-2 and 1e-1': 4.63e15/2.15e15, 'c ratio ^ (3/4)': (0.1/0.03)**0.75,
                  'c implied for T_reh = 1.01e12 if T ~ c^(3/4) from the point (3e-2, 2.15e15)': float(3e-2*(1.01e12/2.15e15)**(4/3))}
out['reheating_diagram_points'] = pts
# --- totals
eras = {'kination': 6.43, 'radiation': 48.82, 'matter': 8.00, 'dark energy': 19.85}
tot = sum(eras.values()); dN = 82.5921
out['total'] = {'sum of quoted eras': tot, 'Delta N quoted': dN, 'difference (contraction e-folds if eras are the whole expansion)': tot - dN,
                'ekpyrotic contraction expected for c_ek = 10 between H_turn and H_b: (2/c^2) ln(H_b/H_turn)': float(2/100*np.log(Hb/(H0*np.sqrt(OL*1e-3)))),
                'c_ek for which the ekpyrotic contraction alone is 0.51 e-folds': float(np.sqrt(2*np.log(Hb/(H0*np.sqrt(OL*1e-3)))/0.51)),
                'field travel in the ekpyrotic phase (2/c) ln(H_b/H_turn), c = 10 (M_Pl)': float(2/10*np.log(Hb/(H0*np.sqrt(OL*1e-3)))),
                'gamma = exp(-3 Delta N)': '10^%.3f' % (-3*dN/np.log(10)), 'gamma mantissa': float(10**((-3*dN/np.log(10)) % 1)),
                'exp(-4 Delta N) (radiation energy density)': '10^%.3f' % (-4*dN/np.log(10))}
# --- dark-energy era: what could set 19.85
out['dark_energy_era'] = {'if rho_DE ~ a^(-lam^2) (scaling of an exponential slope lam) and the turnaround is at 1e-3 of today: N = ln(1e3)/lam^2':
                          {('lam=%.2f' % l): float(np.log(1e3)/l**2) for l in (0.5, 0.59, 0.75, 1.0, 1.4)},
                          'lam that gives 19.85': float(np.sqrt(np.log(1e3)/19.85)),
                          'thawing estimate 1 + w0 = 0.4428 lam^2/3 at Omega = 0.685': {('lam=%.2f' % l): float(-1 + 0.4428*l*l/3) for l in (0.5, 0.75, 1.0, 1.4)},
                          'quoted w0 range for c_de 0.5 and 1.4': [-0.9904, -0.9330], 'quoted wa': [-0.0127, -0.0930],
                          'wa/(1+w0) quoted': [-0.0127/(1 - 0.9904), -0.0930/(1 - 0.9330)]}
# --- GW peak side check (V2), order of magnitude only
fb = Hb/(2*np.pi)*np.exp(-6.43)*(GS0/GS_RH)**(1/3)*T0/Trh/GEV_PER_HZ
out['gw_side_check'] = {'f of the mode k = a_b H_b today (Hz)': float(fb), 'quoted f_b (Hz)': 5.18e9}
json.dump(out, open('p1_budget.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
