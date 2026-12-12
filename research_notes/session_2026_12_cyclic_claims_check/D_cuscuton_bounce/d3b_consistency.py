#!/usr/bin/env python3
"""D3b: internal consistency of the quoted numbers (no access to the reported run)."""
import json
import math
from scipy import constants as C

out = {}
# shear scaling Omega_sigma ~ a^-6/H^2
dN, F = 0.429, 15.6
out['Omega_sigma factor = exp(6*0.429)/15.6^2'] = math.exp(6*dN)/F**2
out['quoted'] = 0.0537
out['range for rounding of 0.429 (0.4285..0.4295)'] = [math.exp(6*0.4285)/F**2, math.exp(6*0.4295)/F**2]
out['efolds needed for exactly 0.0537'] = math.log(0.0537*F**2)/6
out['15.60/0.0537'] = 15.60/0.0537
out['quoted advantage'] = 290.3
out['mean eps implied = ln(15.6)/0.429'] = math.log(F)/dN
out['mean w implied (GR relation eps = 3(1+w)/2, not valid for the cuscuton law)'] = 2*math.log(F)/dN/3 - 1
# GR power laws: H ~ a^-eps, Omega_sigma ~ a^-6/H^2 ~ |H|^(6/eps - 2)
def expo(w):
    eps = 1.5*(1 + w)
    return 6/eps - 2
out['GR exponent d ln Omega_sigma / d ln|H|'] = {'w=1/3': expo(1/3), 'w=1': expo(1.0), 'w=10': expo(10.0)}
Mpc = 3.0856775814913673e22
H0 = 67.4e3/Mpc
ell = 2201.7
ratio = C.c/(H0*ell)
out['c/(H0 l)'] = ratio; out['log10'] = math.log10(ratio)
out['advantage exponent (w=1/3 minus w=10)'] = expo(1/3) - expo(10.0)
out['log10 advantage H0 -> c/l at w=10 vs w=1/3'] = (expo(1/3) - expo(10.0))*math.log10(ratio)
out['log10 Omega_sigma change at w=10'] = expo(10.0)*math.log10(ratio)
out['log10 Omega_sigma change at w=1/3'] = expo(1/3)*math.log10(ratio)
out['efolds of contraction from H0 to c/l at w=10 (GR, eps=16.5)'] = math.log(ratio)/16.5
out['efolds of contraction from H0 to c/l at w=1/3 (GR, eps=2)'] = math.log(ratio)/2
# tachyonic factor
out['exp(0.2782)'] = math.exp(0.2782)
# recurrence
g1 = math.exp(-3.0)
out['steady state 1/(1-exp(-3))'] = 1/(1 - g1)
out['S_15/DeltaS at DeltaN=1'] = sum(g1**j for j in range(15))
out['S_15/DeltaS at DeltaN=0'] = 15
out['S_15/DeltaS at DeltaN=5'] = sum(math.exp(-15.0)**j for j in range(15))
# horizon numbers
lp = math.sqrt(C.hbar*C.G/C.c**3); tp = lp/C.c
RH = C.c/H0
S_dS = math.pi*RH**2/lp**2
out['pi R_H^2/l_P^2 (k_B), H0=67.4'] = S_dS
out['quoted capacity'] = 2.265e122
out['quoted fill * capacity (k_B)'] = 1.368e-18*2.265e122
out['note_fill'] = 'equals 3.1e104 k_B, the Egan-Lineweaver (2010) entropy of the observable universe (from memory)'
q = 1.5*0.315 - 1
out['bits per Planck time: (2 pi R_H/l_P)(1+q)/ln2, q = 1.5*0.315-1'] = 2*math.pi*(RH/lp)*(1 + q)/math.log(2)
out['quoted rate'] = 3.637e61
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
