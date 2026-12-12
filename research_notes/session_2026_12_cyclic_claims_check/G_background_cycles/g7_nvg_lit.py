#!/usr/bin/env python3
"""X7: NVG scales if rho_c is set to the NVG value, and literature notes (text read from lit/, stored as data)."""
import json, hashlib, os
import numpy as np
c = 2.99792458e8; G = 6.67430e-11; hbar = 1.054571817e-34; eV = 1.602176634e-19
hbarc_m = hbar*c/(1e9*eV)                      # GeV * m
GeV4 = (1e9*eV)/hbarc_m**3                     # J/m^3 per GeV^4
out = {}
W0, lam, l = 0.859, 1.05, 2201.7
rho_c = lam*W0**4/4                            # GeV^4 (repo: U_W(0) = 1.429e11 MeV^4, source_complete_solution_audit_report.md:11, session_2026_12_w0_vacuum/BRIEF.md:13)
rho_c_from_l = 3*c**4/(8*np.pi*G*l**2)/GeV4    # from H_max = c/(2 l) and 3H^2 = 8 pi G rho (1 - rho/rho_c)
gs = {'g*=61.75 (above the QCD transition)': 61.75, 'g*=17.25 (pions, muons, e, nu, gamma)': 17.25, 'g*=10.75': 10.75}
T = {k: float((30*rho_c/(np.pi**2*g))**0.25*1e3) for k, g in gs.items()}
T0 = 2.7255*8.617333e-5*1e-9                   # GeV
rho_de = 0.685*3*(67.4e3/3.0857e22)**2/(8*np.pi*G)*c**2/GeV4
Treh = T['g*=61.75 (above the QCD transition)']*1e-3
N_reh_today = float(np.log(Treh/T0) + np.log(61.75/3.91)/3)
out['NVG_scales'] = {
 'rho_c = lambda W0^4/4 [GeV^4]': rho_c, 'rho_c from l = 2.2017 km via H_max = c/(2l) [GeV^4]': float(rho_c_from_l), 'rho_c^(1/4) [MeV]': float(rho_c**0.25*1e3),
 'H_max = c/(2 l) [1/s]': c/(2*l), 'bounce time scale l/c [microseconds]': l/c*1e6, 'NEC-violating window 0.667 l/c [microseconds] (D report)': 0.667*l/c*1e6,
 'maximal reheating temperature if all of rho_c becomes radiation [MeV]': T,
 'comparison': {'BBN needs T above about 1 to 4 MeV': 'satisfied by a factor of order 100', 'QCD transition about 155 MeV': 'reheating at most just above it',
                'electroweak scale about 1e5 MeV (sphaleron baryogenesis)': 'not reached by a factor of order 300',
                'Ijjas and Steinhardt reheating about 1e15 GeV (A report)': 'NVG value lower by 18 to 19 orders'},
 'rho_DE today [GeV^4]': float(rho_de), 'contrast rho_c/rho_DE': float(rho_c/rho_de), 'ln(contrast)': float(np.log(rho_c/rho_de)),
 'e-folds from reheating at T_max to today (a ~ g*s^(-1/3)/T)': N_reh_today,
 'e-folds of future dark-energy expansion needed to reach 73.4 before the turnaround': float(73.4 - N_reh_today),
 'time for that at H0*sqrt(0.685) [Gyr]': float((73.4 - N_reh_today)/(np.sqrt(0.685)*67.4e3/3.0857e22)/3.156e16),
 'Ijjas-Steinhardt split': '60 e-folds to today plus 10 of dark energy, needs T_reheat/T0 about e^60, i.e. T about 3e13 GeV',
 'reported contrast 4000 versus needed': 'NVG: %.1e; Ijjas-Steinhardt reheating scale: about 1e108 to 1e112' % (rho_c/rho_de),
 'NVG quantities in my reconstruction of the V2 equations': 'none: rho_c (or H_m), V_DE, P, sigma, r, V0, kappa are free numbers in Planck units; W0, lambda, l, m_A do not enter'}
# literature
lit = {}
p = 'lit/p2609/x/main.tex'
if os.path.exists(p):
    txt = open(p, encoding='utf-8', errors='replace').read()
    lit['2609.35222'] = {'sha256 of main.tex': hashlib.sha256(txt.encode('utf-8', 'replace')).hexdigest(), 'chars': len(txt),
        'title': 'A Cuscuton Representation of the Loop Quantum Cosmology Bounce (Afshordi, Giesel), 8 pages, 2 figures, v1 28 Sep 2026',
        'content_read_in_full_source': {
            'background': 'L = -sqrt(rho_c/3)(1-cos theta) X_theta + (rho_c/4)(1-cos theta)^2; H = (1/2)sqrt(rho_c/3) sin theta; rho = rho_c sin^2(theta/2); 3H^2 = rho(1-rho/rho_c); |thetadot| = sqrt(3/rho_c)(rho+p); canonical field chi with dchi/dtheta = sqrt(rho_c/3)(1-cos theta)',
            'cycle': 'one sentence: the full homogeneous LQC cycle is covered by 0 <= theta <= 2 pi. No turnaround dynamics, no multi-cycle solution, no dark energy, no ekpyrosis, no net expansion per cycle.',
            'theta = 2 pi n': 'stated: both A and W_theta vanish and the cuscuton equation becomes degenerate; the LQC branch reaches its zero-density endpoints by continuity, but the action also admits separate degenerate GR sectors with theta fixed',
            'NEC': 'regular solution requires rho + p > 0; NEC-violating LQC trajectories are not reproduced',
            'perturbations': 'not computed: "we defer the explicit perturbation calculation"; "Stability results for other cuscuton potentials cannot substitute for that test"; quotes existing cuscuton-bounce results: strongly blue single-field scalar spectrum, spectator entropy modes can be scale invariant, tensors typically blue',
            'anisotropy': '"Agreement with effective anisotropic LQC is likewise not established by the flat-FLRW reconstruction"',
            'other': 'Legendre equivalence with limiting-curvature mimetic gravity (homogeneous only); branched f(K) form; link to Horava-Lifshitz language via the preferred CMC foliation'},
        'counts': {w: txt.lower().count(w) for w in ('turnaround', 'ekpyro', 'dark energy', 'spectral', 'n_s', 'lattice', 'bianchi', 'entropy', 'reheat', 'cyclic')}}
a = '../A_cyclic_recurrence/lit/1904.08022.txt'; b = '../A_cyclic_recurrence/lit/2108.07101.txt'
for name, f in (('1904.08022', a), ('2108.07101', b)):
    if os.path.exists(f):
        t = open(f, encoding='utf-8', errors='replace').read()
        import re
        hits = [m.start() for m in re.finditer(r'73', t)]
        lit[name] = {'occurrences of "73"': len(hits), 'contexts': [t[max(0, h-60):h+40].replace('\n', ' ') for h in hits],
                     'conclusion': '73 appears only inside reference lists (journal volume or page numbers), never as a number of e-folds'}
lit['e-folds in Ijjas-Steinhardt (from the A report of this session, read there in full text)'] = 'expansion e^70 (60 to today plus 10 of dark energy), contraction by a factor O(10): net 67.6 (2019) or 70 (2021)'
out['literature'] = lit
out['novelty_relative_to_2609.35222'] = {
 'same as the paper': 'the bounce law from an angular cuscuton, theta parametrisation, rho_c as an input',
 'not in the paper (would be new if correct)': 'periodic V(phi) with plateau and ekpyrotic well, multi-cycle solution with net expansion, two-field conversion and spectrum, Horava-Lifshitz terms, lattice',
 'what the paper warns about and V2 must face': 'degenerate point theta = 2 pi n (turnaround), perturbations not determined by the background, anisotropic sector not established'}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
