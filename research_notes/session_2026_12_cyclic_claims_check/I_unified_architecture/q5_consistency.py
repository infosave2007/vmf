# Q5: internal consistency of the quoted U4 numbers. Nothing is tuned; candidate identifications are labelled as conjectures.
import json, math
out = {}
M_Pl = 2.435e18       # GeV reduced
M_Pl_full = 1.2209e19 # GeV
E_b = 3.20e16
A_s = 2.1e-9

# f_NL against Planck 2018 IX (1905.05697 abstract: f_NL^local = -0.9 +- 5.1)
out['f_NL'] = {'quoted': -4.30, 'Planck': [-0.9, 5.1], 'pull_sigma': (-4.30 + 0.9) / 5.1,
               'literature_entropic (1404.1265 abstract)': 'f_NL ~ 5 from conversion; O(1) for efficient conversion'}
# n_s against Planck 2018 X (1807.06211 abstract: 0.9649 +- 0.0042)
out['n_s'] = {'quoted': 0.96510, 'Planck': [0.9649, 0.0042], 'pull_sigma': (0.96510 - 0.9649) / 0.0042,
              'digits_quoted_vs_error': 'five digits quoted, the measurement error is 0.0042'}
# tensors: contraction a ~ (-t)^(1/eps): n_t = 2 eps/(eps-1) (tensor index of a power-law contraction), about +2
def nt(eps): return 2 * eps / (eps - 1)
out['n_t(eps)'] = {str(e): nt(e) for e in (10, 12.85, 30, 100, 1000)}
out['eps_if_n_t=2.1688 (value quoted in the earlier summary of the same model)'] = 2.1688 / (2.1688 - 2)
eps = 2.1688 / 0.1688
kap2 = 4 * math.pi**2 * A_s / ((E_b / M_Pl)**4) / eps      # from A_s = kappa^2 eps |V_end|/(4 pi^2) with |V_end| = E_b^4
out['kappa_needed_if_V_end=E_b^4_and_this_eps'] = math.sqrt(kap2)
# primordial tensor ratio at CMB scales: P_t(k) = (2/pi^2)(H_end/M_Pl)^2 (k/k_end)^n_t ; A_s = (kappa eps H_end/2pi)^2
kappa = math.sqrt(kap2)
r_end = 8.0 / (kappa * eps)**2
out['r_at_last_mode (k = k_end)'] = r_end
out['r_at_CMB_scales'] = {f'N={N}': r_end * math.exp(-nt(eps) * N) for N in (40, 50, 60)}
out['r_bound_quoted'] = 0.0049
out['r_data (1807.06211 abstract)'] = 'r_0.002 < 0.056 (Planck 2018 + BK15)'
out['r_note'] = ('with n_t about +2 the primary tensor amplitude at CMB scales is tens of orders below any bound; '
                 '"r < 0.0049" is true and carries no information; the origin of 0.0049 is unknown')

# UV window 1.22e14 < M_* < 7.70e14 GeV
lo, hi = 1.22e14, 7.70e14
rho_b = E_b**4
H_b3 = math.sqrt(rho_b / 3) / M_Pl          # H if 3 H^2 = rho at rho_c
H_max = math.sqrt(rho_b / 12) / M_Pl        # max of 3H^2 = rho(1-rho/rho_c), reached at rho_c/2
out['window'] = {
 'quoted': [lo, hi], 'width_factor': hi / lo,
 'candidate_upper: sqrt(1e-7)*M_Pl_reduced (BPS 1007.3503 eq 5.16-5.17, alpha at PPN limit 1e-7)': math.sqrt(1e-7) * M_Pl,
 'rel_dev_upper': math.sqrt(1e-7) * M_Pl / hi - 1,
 'candidate_lower_A: H_max = sqrt(rho_c/12)/M_Pl for rho_c = (3.2e16 GeV)^4': H_max,
 'rel_dev_lower_A': H_max / lo - 1,
 'candidate_lower_B: 1e-5 * M_Pl(non-reduced 1.2209e19)': 1e-5 * M_Pl_full,
 'rel_dev_lower_B': 1e-5 * M_Pl_full / lo - 1,
 'sqrt(rho_c/3)/M_Pl': H_b3,
 'status': 'conjectural identifications after the fact; two candidates fit the lower edge, so its origin is not determined',
}
out['literature_windows'] = {
 'Blas-Pujolas-Sibiryakov 1007.3503 (5.17),(5.21)': 'M_* <~ 1e15..1e16 GeV (from M_* <~ sqrt(alpha) M_P and PPN); M_*^(mat) >~ 1e10..1e11 GeV if the matter scale is the same',
 'Sotiriou 1010.3218 eq (34)': '1e15 GeV >~ M_* >~ 1e11 GeV',
 'Liberati 1304.5795': 'O(1) meV < M_* < 1e16 GeV; if the scale is universal for matter, Crab synchrotron excludes M_LIV <~ 2e16 GeV: window closed without a suppression mechanism',
 'Gumrukcuoglu-Saravani-Sotiriou 1711.08845': '|beta| <~ 1e-15 from GW170817; M_* > meV (direct); universal scale would need M_* > 2e16 GeV; M_* < M_SC',
}
out['bounce_vs_M*'] = {
 'E_b/M_*': [E_b / hi, E_b / lo],
 'rho_b/M_*^4': [(E_b / hi)**4, (E_b / lo)**4],
 'H_max/M_*': [H_max / hi, H_max / lo],
 '(H_max/M_*)^2': [(H_max / hi)**2, (H_max / lo)**2],
 '(H_max/M_*)^4': [(H_max / hi)**4, (H_max / lo)**4],
 'T_thermal(g=106.75)/M_*': [(30 * rho_b / (math.pi**2 * 106.75))**0.25 / hi, (30 * rho_b / (math.pi**2 * 106.75))**0.25 / lo],
 'universal_matter_bound_2e16/M_*': [2e16 / hi, 2e16 / lo],
}
# lattice
n = 16
out['lattice_16^3'] = {'points': n**3, 'k_max/k_min along an axis (Nyquist)': n // 2, 'diagonal': (n // 2) * math.sqrt(3),
                       'decades_of_scale': math.log10(n // 2),
                       'independent real Fourier amplitudes': n**3,
                       'e-folds of expansion before the box mode leaves the resolved band': math.log(n // 2),
                       'needed_for_one_cycle_of_73.4_efolds': 'a comoving mode is stretched by e^73.4 = 7.7e31; a 16^3 box resolves a factor 8'}
out['Bianchi_IX_number'] = {'quoted': 6.5e-14,
   'e-folds N if exp(-6N)': -math.log(6.5e-14) / 6,
   'e-folds N if a^(2 eps - 6) with eps=12.85': -math.log(6.5e-14) / (2 * eps - 6),
   'status': 'definition not given; not checkable'}
# cycles
out['cycles'] = {'85/79/59': 'numbers of completed cycles in three runs; no physical content without the entropy bookkeeping',
                 '79/85': 79 / 85, '59/85': 59 / 85}
json.dump(out, open('q5_consistency.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
