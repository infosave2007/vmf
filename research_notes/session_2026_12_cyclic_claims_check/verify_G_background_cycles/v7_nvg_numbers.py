#!/usr/bin/env python3
"""v7: NVG scales if rho_c is set to lambda W0^4/4; own constants and own formulae. Also text counts in the re-fetched arXiv sources
(read as data with plain file reads, never executed)."""
import json, math, sys, re
hbar_GeV_s = 6.582119569e-25; c_km = 299792.458; Mpl = 2.435323e18     # reduced Planck mass, GeV
lam, W0, l_km = 1.05, 0.859, 2.2017
o = {}
rc = lam*W0**4/4
o['rho_c = lambda W0^4/4 [GeV^4]'] = rc
Hm = c_km/(2*l_km)*hbar_GeV_s                                         # GeV
o['H_max = c/(2l) [1/s]'] = c_km/(2*l_km)
o['rho_c = 12 H_max^2 Mpl^2 [GeV^4] (LQC law: max of rho(1-rho/rho_c)/3 at rho_c/2)'] = 12*Hm**2*Mpl**2
o['relative difference of the two rho_c'] = 12*Hm**2*Mpl**2/rc - 1
o['rho_c^(1/4) [MeV]'] = rc**0.25*1e3
o['l/c [microseconds]'] = l_km/c_km*1e6
for g in (61.75, 17.25, 10.75):
    o['T_max [MeV] if all rho_c goes to radiation, g* = %g' % g] = (30*rc/(math.pi**2*g))**0.25*1e3
T0 = 2.7255*8.617333e-14                                              # GeV
Treh = (30*rc/(math.pi**2*61.75))**0.25
N = math.log(Treh/T0) + math.log(61.75/3.909)/3
o['e-folds from T_max (g*=61.75) to today'] = N
o['extra dark-energy e-folds to reach 73.4'] = 73.4 - N
H0 = 67.4/3.0857e19; HL = H0*math.sqrt(0.685)
o['time for these e-folds at H_Lambda [Gyr]'] = (73.4 - N)/HL/3.156e16
rho_de = 0.685*3*(H0*hbar_GeV_s)**2*Mpl**2
o['rho_DE today [GeV^4]'] = rho_de; o['contrast rho_c/rho_DE'] = rc/rho_de; o['ln contrast'] = math.log(rc/rho_de)
o['Ijjas-Steinhardt: T needed for 60 e-folds to today [GeV] (g ratio 106.75/3.909)'] = T0*math.exp(60)/(106.75/3.909)**(1/3)
o['contrast for reheating at 1e15 GeV, g*=106.75'] = (math.pi**2/30*106.75*1e60)/rho_de
# kinetic coasting needed at the NVG contrast: Delta phi about 0.408 ln(contrast)
o['kinetic coasting Delta phi at NVG contrast (0.408 ln C) in reduced Planck units'] = 0.408*math.log(rc/rho_de)
lit = {}
for name, path in (('2609.35222', 'lit/p2609.35222/x/main.tex'), ('1904.08022', 'lit/p1904.08022/x/new_cyc_final.tex'), ('2108.07101', 'lit/p2108.07101/x/EntropicNewCyclic.tex')):
    t = open(path, encoding='utf-8', errors='replace').read()
    body = t.split('\\begin{thebibliography}')[0]
    lit[name] = {'chars': len(t), 'counts in body (lower case)': {w: body.lower().count(w) for w in ('turnaround', 'ekpyro', 'dark energy', 'spectral index', 'lattice', 'bianchi', 'reheat', 'cyclic', 'defer', 'degenerate', 'e-fold')},
                 'occurrences of 73 in body': len(re.findall(r'73', body)), 'contexts of 73 in body': [body[max(0, m.start()-50):m.start()+30].replace('\n', ' ') for m in re.finditer(r'73', body)][:6]}
o['literature_counts'] = lit
json.dump(o, open(__file__.replace('.py', '.json'), 'w'), indent=1); print(json.dumps(o, indent=1))
