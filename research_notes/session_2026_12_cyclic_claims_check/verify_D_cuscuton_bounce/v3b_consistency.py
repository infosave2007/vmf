#!/usr/bin/env python3
"""V3b: internal consistency of the quoted numbers (own arithmetic). H0 = 67.4 km/s/Mpc and Omega_m = 0.315 are from memory (Planck 2018)."""
import json
import numpy as np
import scipy.constants as sc
out = {}
# shear arithmetic
out['exp(6*0.429)/15.6^2'] = float(np.exp(6*0.429)/15.6**2)
out['band for 0.4285..0.4295'] = [float(np.exp(6*0.4285)/15.6**2), float(np.exp(6*0.4295)/15.6**2)]
out['quoted Omega factor'] = 0.0537
out['e-folds that give exactly 0.0537'] = float(np.log(0.0537*15.6**2)/6)
out['15.60/0.0537'] = 15.60/0.0537
out['band 15.60/(0.05365..0.05375)'] = [15.60/0.05375, 15.60/0.05365]
out['quoted advantage'] = 290.3
# GR power laws: rho ~ a^{-2 eps}, eps = 3(1+w)/2; H^2 ~ rho; Omega_sigma ~ a^-6/H^2 ~ |H|^(6/eps - 2)
def expo(w):
    eps = 1.5*(1 + w)
    return 6/eps - 2
out['GR exponent of Omega_sigma in |H|: w=1/3, 1, 10'] = [expo(1/3), expo(1.0), expo(10.0)]
out['w = 1/3: Omega_sigma growth while |H| grows 15.6 times'] = 15.6**expo(1/3)
Mpc = 3.0856775814913673e22
H0 = 67.4e3/Mpc
l = 2201.7
ratio = sc.c/(H0*l)
out['log10(c/(H0 l))'] = float(np.log10(ratio))
out['exponent difference w=1/3 minus w=10'] = expo(1/3) - expo(10.0)
out['log10 advantage from H0 to c/l'] = float((expo(1/3) - expo(10.0))*np.log10(ratio))
out['note 1e60'] = 'uses the GR law H^2 ~ rho over 22.8 decades of |H|; in the Gaussian cuscuton model H^2 ~ rho^2 ln(1/rho), so the law does not apply; l enters only here'
# tachyonic and recurrence arithmetic
out['exp(0.2782)'] = float(np.exp(0.2782))
S = 0.0
for n in range(15):
    S = 1.0*S + 1.0
out['S_15/DeltaS for Delta N = 0'] = S
tab = {}
for dN in (1, 2, 3, 5):
    gam = np.exp(-3*dN); S = 0.0
    for n in range(15):
        S = gam*S + 1.0
    tab[str(dN)] = [float(S), float(1/(1 - gam))]
out['S_15/DeltaS and fixed point 1/(1-gamma) for Delta N = 1,2,3,5'] = tab
# horizon numbers
lP = np.sqrt(sc.hbar*sc.G/sc.c**3)
RH = sc.c/H0
cap = np.pi*RH**2/lP**2
out['horizon capacity pi R_H^2/l_P^2 [k_B]'] = float(cap)
out['fill fraction for S = 3.1e104 k_B (Egan-Lineweaver, from memory)'] = 3.1e104/cap
out['S needed for the quoted 1.368e-18'] = 1.368e-18*cap
Om = 0.315; q = Om/2 - (1 - Om)
out['bits per Planck time (2 pi R_H/l_P)(1+q)/ln 2'] = float(2*np.pi*RH/lP*(1 + q)/np.log(2))
out['same with q = 0 (no cosmology input)'] = float(2*np.pi*RH/lP/np.log(2))
out['quoted'] = {'capacity': 2.265e122, 'fill': 1.368e-18, 'bits per Planck time': 3.637e61}
# inferred parameter set
r = 0.1962*np.e
out['r from ceiling'] = float(r); out['mu^4 from denominator'] = 0.0875/(3*(1 - r)); out['Hdot_b check 0.05*0.1/0.0875'] = 0.05*0.1/0.0875
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
