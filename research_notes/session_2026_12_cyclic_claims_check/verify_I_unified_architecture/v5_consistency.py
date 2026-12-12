# Verifier, Q5 / Q7 consistency numbers, own script.
import json, math
out = {}
MPl = 2.435e18; mP = 1.220890e19
A_s = 2.1e-9
# pulls
out['f_NL_pull_sigma'] = (-4.30 - (-0.9)) / 5.1
out['n_s_pull_sigma'] = (0.96510 - 0.9649) / 0.0042
out['n_s_digits'] = {'last quoted digit': 1e-5, 'Planck error': 0.0042, 'ratio': 0.0042 / 1e-5}
# primary tensors in a contracting phase a ~ (-t)^(1/eps): P_t(k) = (2/pi^2) H_end^2 (k/k_end)^(n_t), n_t = 3 - |3 - ... | ; own: mode eq. v'' + (k^2 - a''/a) v = 0,
# a ~ (-tau)^(b), b = p/(1-p): a''/a = b(b-1)/tau^2 -> nu = |b - 1/2| = 1/2 - b, n_t = 3 - 2 nu = 2 + 2b = 2 + 2/(eps-1)
rt = {}
for eps in (10, 100, 1000):
    nt = 2 + 2 / (eps - 1)
    # H_end from A_s with kappa = 0.2: A_s = (kappa eps H/(2 pi))^2
    H = 2 * math.pi * math.sqrt(A_s) / (0.2 * eps)
    Pt_end = 2 * H**2 / math.pi**2
    rt[str(eps)] = {'n_t': nt, 'r at k_end': Pt_end / A_s, **{f'r at CMB, N={N}': Pt_end / A_s * math.exp(-nt * N) for N in (40, 50, 60)}}
out['tensor_ratio'] = rt
out['r_quoted_bound'] = 0.0049
out['r_candidates_after_the_fact'] = {'4(1-n_s)^2 with n_s = 0.96510': 4 * (1 - 0.96510)**2, '0.07^2': 0.07**2, '3(1-n_s)^2 (R^2 inflation)': 3 * (1 - 0.9651)**2}
# UV window
lo, hi = 1.22e14, 7.70e14
def fits(v, q):   # agreement within the rounding of a 3-digit quote
    return abs(v - q) <= 0.005 * 10**math.floor(math.log10(q))
E = 3.2015e16       # unrounded E_GUT implied by both 7.35e66 and 3.57e-67 (see v1_numbers.json)
cands_hi = {'sqrt(1e-7)*M_Pl(2.435e18)': math.sqrt(1e-7) * MPl, 'sqrt(1e-7)*M_Pl(2.4353e18)': math.sqrt(1e-7) * 2.4353e18, 'sqrt(4e-7)*M_Pl/2': math.sqrt(4e-7) * MPl / 2,
            '2 pi * 1e-5 m_P': 2 * math.pi * 1e-5 * mP, 'H_max*2pi (E=3.2015e16)': 2 * math.pi * E**2 / (math.sqrt(12) * MPl)}
cands_lo = {'H_max = E^2/(sqrt12 M_Pl), E = 3.20e16': 3.20e16**2 / (math.sqrt(12) * MPl), 'H_max, E = 3.2015e16': E**2 / (math.sqrt(12) * MPl),
            '1e-5 m_P (1.2209e19)': 1e-5 * mP, 'M_Pl/2e4': MPl / 2e4, 'sqrt(1e-7)*M_Pl/(2 pi)': math.sqrt(1e-7) * MPl / (2 * math.pi),
            'sqrt(2.5e-9)*M_Pl': math.sqrt(2.5e-9) * MPl, 'sqrt(A_s)*M_Pl': math.sqrt(A_s) * MPl}
out['window_upper_candidates'] = {k: {'value': v, 'fits_3_digits': bool(fits(v, hi))} for k, v in cands_hi.items()}
out['window_lower_candidates'] = {k: {'value': v, 'fits_3_digits': bool(fits(v, lo))} for k, v in cands_lo.items()}
out['window_ratio'] = {'quoted hi/lo': hi / lo, 'range allowed by rounding': [7.695 / 1.225, 7.705 / 1.215], '2 pi': 2 * math.pi}
out['window_note'] = 'a 3-digit number cannot be matched "to 5 digits"; several simple expressions fit each edge within rounding, so every identification is a conjecture'
out['bounce_vs_Mstar'] = {'E_b/M_*': [3.2e16 / hi, 3.2e16 / lo], 'H_max/M_*': [E**2 / (math.sqrt(12) * MPl) / hi, E**2 / (math.sqrt(12) * MPl) / lo],
                          'T(g=106.75, rho = E^4)/M_*': [(30 / (math.pi**2 * 106.75))**0.25 * 3.2e16 / hi, (30 / (math.pi**2 * 106.75))**0.25 * 3.2e16 / lo],
                          'Crab bound 2e16 GeV / M_* (if one scale for matter and gravity)': [2e16 / hi, 2e16 / lo]}
# alpha implied by the upper edge if M_* <= sqrt(alpha) M_Pl
out['alpha_if_upper_edge_is_sqrt(alpha)M_Pl'] = (hi / MPl)**2
out['PPN_alpha1_if_beta=0'] = -4 * (hi / MPl)**2
# lattice
out['lattice'] = {'points': 16**3, 'modes per axis (Nyquist)': 8, 'e-folds resolved': math.log(8), 'exp(73.4)': math.exp(73.4), 'decades needed': 73.4 / math.log(10), 'decades resolved': math.log10(8)}
# claim text counting (only items named in the task text)
named = ['cuscuton potential U (function)', 'rho_c', 'plateau', 'contrast', 'M_*', 'c4', 'c6', 'second field (potential or kinetic coupling, function)', 'conversion (profile, function)', 'reheating (function or efficiency)', 'ekpyrotic potential (function, sets eps)']
out['parameter_count_from_the_claim_text'] = {'named_items': named, 'n_named': len(named), 'equalities_matched': 2, 'inequalities': 2,
                                             'note': 'the count 14 of the checker cannot be verified without the files; for any count above 2 the conclusion (fit, not prediction) is the same'}
json.dump(out, open('v5_consistency.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
