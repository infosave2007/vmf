#!/usr/bin/env python3
"""Q1/Q2/Q4 arithmetic: BBN limit on T_reh, window, Horava correction at the peak, strain, edges, H_b ratios.
Uses q1_gw.json (own spectra). Scaling: Omega_GW h^2 ~ (rho_c/rho_reh)^(1/3) ~ T_reh^(-4/3) at fixed g*, f ~ T_reh^(1/3)."""
import json, math
M_PL = 2.435e18
o = json.load(open('q1_gw.json'))
out = {}
bbn = 5.6e-6*0.3
out['BBN_limit_integrated_Omega_GW_h2 (1801.04268 eq. 125, Delta N_eff < 0.30 from 1807.06209 sec. 7.5.1)'] = bbn
T1 = 1e12


def tmin(om_at_1e12):
    return T1*(om_at_1e12/bbn)**0.75


rows = {}
rows['quoted peak 2.23e-11 taken as the bound quantity'] = dict(Omega=2.23e-11, T_reh_min_GeV=tmin(2.23e-11))
A = o['variantA_summary']
rows['own variant A (stiff both sides), peak'] = dict(Omega=A['Omega_GW_h2_peak'], T_reh_min_GeV=tmin(A['Omega_GW_h2_peak']))
rows['own variant A, integral over ln f'] = dict(Omega=A['integral_dlnf'], T_reh_min_GeV=tmin(A['integral_dlnf']))
for k in ('rho_end=0.001', 'rho_end=0.1'):
    B = o['variantB'][k]['summary']
    rows['own variant B %s, integral over ln f' % k] = dict(Omega=B['integral_dlnf'], T_reh_min_GeV=tmin(B['integral_dlnf']), f_peak_Hz=B['f_peak_Hz'], peak=B['Omega_GW_h2_peak'])
out['T_reh_lower_limit'] = rows
M_star = math.sqrt(1e-7)*M_PL
out['M_star_max = sqrt(1e-7) M_Pl'] = M_star
out['upper_edge = M_star/5'] = M_star/5
out['quoted_window_orders = log10(1.54e14/2.20e8)'] = math.log10(1.54e14/2.20e8)
out['own_window_orders (variant A integral)'] = math.log10(M_star/5/rows['own variant A, integral over ln f']['T_reh_min_GeV'])
out['own_window_orders (variant B rho_end=0.1 integral)'] = math.log10(M_star/5/rows['own variant B rho_end=0.1, integral over ln f']['T_reh_min_GeV'])
# H_b ratios
tab = {}
for E in (2.25e16, 3.2e16, 4.36e16, 8.0e16, 1e17):
    Hb = E**2/(math.sqrt(12)*M_PL)
    tab['%.3g' % E] = dict(H_b_GeV=Hb, M_star_over_H_b=M_star/Hb)
out['H_b_table'] = tab
out['E_b at which H_b = M_star (GeV)'] = math.sqrt(M_star*math.sqrt(12)*M_PL)
# physical wavenumber of the own peak at the bounce relative to M_*: kappa_peak*sqrt(rho_c)/M_Pl = kappa_peak*sqrt(12) H_b
for E in (3.2e16, 2.25e16):
    Hb = E**2/(math.sqrt(12)*M_PL)
    for kap, nm in ((A['kappa_peak'], 'own peak'), (0.364, 'quoted peak (5.18 GHz)')):
        kph = kap*math.sqrt(12)*Hb
        out['E_b=%.3g %s: k_phys(a_b)/M_star_max, (k/M)^2, (k/M)^4' % (E, nm)] = [kph/M_star, (kph/M_star)**2, (kph/M_star)**4]
# strain: h_c = 1.26e-18 (Hz/f) sqrt(Omega h^2)  (standard relation Omega h^2 = (2 pi^2/3 H_100^2) f^2 h_c^2; H_100 = 3.2408e-18 s^-1)
H100 = 3.2408e-18
hc = lambda f, om: math.sqrt(3*H100**2*om/(2*math.pi**2))/f
out['h_c quoted (5.18 GHz, 2.23e-11)'] = hc(5.18e9, 2.23e-11)
out['h_c own variant A peak'] = hc(A['f_peak_Hz'], A['Omega_GW_h2_peak'])
out['h_c at BBN bound, 5 GHz'] = hc(5e9, bbn)
out['own Omega_GW h2 at the quoted frequency 5.18 GHz (variant A, interpolated)'] = None
import numpy as np
f = np.array([s['f_Hz'] for s in o['variantA_spectrum']]); om = np.array([s['Omega_GW_h2'] for s in o['variantA_spectrum']])
out['own Omega_GW h2 at the quoted frequency 5.18 GHz (variant A, interpolated)'] = float(np.exp(np.interp(math.log(5.18e9), np.log(f), np.log(om))))
out['ratios own/quoted'] = dict(f_peak=A['f_peak_Hz']/5.18e9, Omega_peak=A['Omega_GW_h2_peak']/2.23e-11)
json.dump(out, open('q1b_bbn_window.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
