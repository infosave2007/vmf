#!/usr/bin/env python3
"""V5: arithmetic of the quoted numbers and of the builder's Y5, with mpmath; ghost-band edges of the chi-foliation HL variant;
two definitions of G_cosmo/G_N for the '12 digits at 1e-4' statement; amplitude estimate."""
import json
import mpmath as mp
import numpy as np
from scipy.optimize import brentq
mp.mp.dps = 30
out = {}
dN = mp.mpf('73.4161')
out['exp(73.4161)'] = mp.nstr(mp.e**dN, 6)
out['exp(73.4)'] = mp.nstr(mp.e**mp.mpf('73.4'), 6)
out['gamma=exp(-3*73.4161)'] = mp.nstr(mp.e**(-3*dN), 6)
out['radiation_dilution_per_cycle exp(-4*73.4161)'] = mp.nstr(mp.e**(-4*dN), 4)
nt = mp.mpf('2.1688'); ns = mp.mpf('0.96510')
eps = nt/(nt - 2); c = mp.sqrt(2*eps)
out['eps_from_n_t=2eps/(eps-1)'] = mp.nstr(eps, 6); out['c=sqrt(2 eps)'] = mp.nstr(c, 6)
out['Delta_from_n_s (non-minimal entropic)'] = mp.nstr((1 - ns)/nt, 6)
out['alternative: standard entropic n_s - 1 = 2/eps - dln eps/dN needs dln eps/dN ='] = mp.nstr(2/eps - (ns - 1), 6)
tilt = nt - (ns - 1)
out['r(k) exponent n_t - (n_s - 1)'] = mp.nstr(tilt, 6)
rr = mp.mpf('4.84e-3')/mp.mpf('4.49e-5')
out['r_max/r_min'] = mp.nstr(rr, 6)
out['k_max/k_min'] = mp.nstr(rr**(1/tilt), 5); out['efolds_of_k'] = mp.nstr(mp.log(rr)/tilt, 5)
out['r 10 efolds of k below lower value'] = mp.nstr(mp.mpf('4.49e-5')*mp.e**(-10*tilt), 4)
out['r 60 efolds of k below lower value'] = mp.nstr(mp.mpf('4.49e-5')*mp.e**(-60*tilt), 4)
g1 = mp.mpf('4.93e-12')/mp.mpf('2.03e-15'); g2 = mp.mpf('4.93e-8')/mp.mpf('2.16e-11')
out['lattice ratio amp 1e-5'] = mp.nstr(g1, 6); out['lattice ratio amp 1e-3'] = mp.nstr(g2, 6)
out['net efolds per cycle if rho_grad ~ a^-2 (8 cycles)'] = mp.nstr(mp.log(g1)/2/8, 4)
out['net efolds per cycle if rho_grad ~ a^-4 (8 cycles)'] = mp.nstr(mp.log(g1)/4/8, 4)
out['orders of magnitude per cycle expected at 73.4161 efolds, a^-2'] = mp.nstr(2*dN/mp.log(10), 5)
out['final rho_grad ratio (1e-3 vs 1e-5) over 1e4'] = mp.nstr(mp.mpf('2.16e-11')/mp.mpf('2.03e-15')/1e4, 5)
out['32/3 = 16(1+r) at r=-1/3'] = str(mp.mpf(16)*(1 - mp.mpf(1)/3) - mp.mpf(32)/3)
out['chi-foliation variant: 16(1+2r) at r=-1/3'] = mp.nstr(mp.mpf(16)*(1 - mp.mpf(2)/3), 6)
# G_cosmo definitions, builder-type exponential screening and my rational screening, rho = 1e-4
def exp_law(rho, rho_c, rho_t, rho_w, s):
    d1 = rho_w*(1 - s - 2*rho_t/rho_c); d0 = rho_t*(1 - rho_t/rho_c)
    f = rho - rho**2/rho_c - d0 - d1*(1 - mp.e**(-(rho - rho_t)/rho_w))
    fp = 1 - 2*rho/rho_c - (d1/rho_w)*mp.e**(-(rho - rho_t)/rho_w)
    return f, fp
rows = []
for rho_c in (mp.mpf(1), mp.mpf('1e9')):
    for rho_t in (mp.mpf('1e-6'), mp.mpf('3e-6'), mp.mpf('1e-16')):
        f, fp = exp_law(mp.mpf('1e-4'), rho_c, rho_t, rho_t, mp.mpf(1)/3)
        rows.append({'rho_c': mp.nstr(rho_c, 3), 'rho_t=rho_w': mp.nstr(rho_t, 3), '1 - f/rho': mp.nstr(1 - f/mp.mpf('1e-4'), 4), '1 - fprime': mp.nstr(1 - fp, 4)})
out['G_cosmo_two_definitions_at_rho=1e-4'] = rows
out['G_cosmo_note'] = "With G_cosmo/G_N = 3H^2/rho the bound 1 - G >= rho_t/rho holds and 12 digits need rho_t <= 1e-16 (builder's point). With G_cosmo/G_N = f' = -Hdot/P (response of Hdot to matter) and exponential screening, 12 digits at 1e-4 are reached already for rho_w = rho_t <= 3e-6, provided rho_c >= 2e8. The reported definition is unknown."
# ghost band of the C variant: edges kappa_1 (A_C = 0) and kappa_2 (pole), c4 = 0, c6 = 1, units P = 1
ex = []
for (hh, dd, M) in [(1.0, 1.0, 1e3), (1.0, 1.0, 1e1), (0.1, 1.0, 1e3), (1.0, 1e-2, 1e3), (3.0, 0.5, 30.0)]:
    p2 = 2.0; d2 = dd*p2
    c_ = lambda kq: 16*kq**6/M**4
    f1 = lambda kq: 4*hh**2*c_(kq) - d2*(3*p2 + 2*kq**2)
    f2 = lambda kq: 8*hh**4*c_(kq) - d2*(6*hh**2*p2 + 4*hh**2*kq**2 + p2*d2)
    k1 = brentq(f1, 1e-6, 1e9); k2 = brentq(f2, 1e-6, 1e9)
    ex.append({'H/sqrt(P)': hh, 'mu^2 chidot/phidot^2': dd, 'M*/sqrt(P)': M, 'kappa_zero/M*': k1/M, 'kappa_pole/M*': k2/M, 'relative_width': (k2 - k1)/k1})
out['C_variant_ghost_band'] = ex
# amplitude estimate (rough): P_zeta = N_chi^2/(4 pi^2 (1-p)^2 t_end^2) for the exactly scale-invariant case
p = 2/16.0; Nchi = 0.1288
t_end = Nchi/(2*np.pi*(1 - p)*np.sqrt(2.1e-9)); V_end = p*(1 - 3*p)/t_end**2
out['amplitude_estimate'] = {'c': 4.0, 'N_chi (v3b, V1=30, w=0.3)': Nchi, 't_end in Planck times for A_s = 2.1e-9': float(t_end), '|V_end| in M_Pl^4': float(V_end), '|V_end|^(1/4) in M_Pl': float(V_end**0.25),
                            'note': 'two extra numbers fix the amplitude: the depth of the ekpyrotic potential at the end of the phase and the conversion factor N_chi; rough estimate (sharp end of the scaling phase assumed)'}
json.dump(out, open('v5_consistency.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
