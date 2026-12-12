#!/usr/bin/env python3
"""Q7 side check (consistency of the quoted hot-era numbers with the textbook history):
quoted: radiation 48.82 e-folds, matter 8.00 e-folds, max Omega_m = 0.9953, z_eq about 5729, T_reh = 1.01e12 GeV.
Textbook: three components rho_r ~ a^-4, rho_m ~ a^-3, constant dark energy; Planck 2018: z_eq = 3402 +- 26 (1807.06209 table 2, TT,TE,EE+lowE+lensing)."""
import json, math
out = {}
T0 = 2.7255*8.617333e-14
om, ol = 0.315, 0.685


def omega_m_max(R):
    """R = a_DEeq/a_eq (matter era measured between the two equalities); max over a of Omega_m"""
    u = (R**3/3)**0.25
    return 1/(1 + 1/u + (u/R)**3)


for zeq in (3402.0, 5729.0):
    a_eq = 1/(1 + zeq); a_de = (om/ol)**(1/3)
    R = a_de/a_eq
    out['z_eq=%g' % zeq] = dict(matter_era_efolds_between_equalities=math.log(R), efolds_eq_to_today=math.log(1 + zeq), max_Omega_m=omega_m_max(R),
                                T_eq_GeV=T0*(1 + zeq),
                                radiation_era_efolds_from_T_reh=math.log(1.01e12/(T0*(1 + zeq))) + math.log(106.75/3.909)/3)
out['max_Omega_m for a matter era of exactly 8.00 e-folds between equalities'] = omega_m_max(math.exp(8.00))
# which matter-era length gives max Omega_m = 0.9953?
from scipy.optimize import brentq
out['matter era length that gives max Omega_m = 0.9953'] = brentq(lambda N: omega_m_max(math.exp(N)) - 0.9953, 5, 12)
out['if z_eq = 5729 and matter era = 8.00: today is ln(5730) - 8.00 e-folds after matter/DE equality'] = math.log(5730) - 8.00
x = math.log(5730) - 8.00
out['then Omega_DE/Omega_m today = exp(3x) and Omega_m today'] = [math.exp(3*x), 1/(1 + math.exp(3*x))]
out['observed: today is ln(1/a_DEeq) e-folds after equality'] = -math.log((om/ol)**(1/3))
out['ratio (1+5729)/(1+3402)'] = 5730/3403
# origin of 5729: Omega_m h^2 / Omega_gamma h^2 with photons only (no neutrinos)
for h in (0.6706, 0.674):
    out['1+z_eq photons only, Omega_m=0.315, h=%g' % h] = 0.315*h*h/2.473e-5
    out['1+z_eq photons + 3.046 neutrinos, h=%g' % h] = 0.315*h*h/(2.473e-5*(1 + 0.2271*3.046))
json.dump(out, open('q7_zeq_check.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
