# Collect verdicts of group I (unified architecture). Verdict rule: declared.json (written before any calculation).
import json
q1 = json.load(open('q1_q6_numbers.json')); q2 = json.load(open('q2_amplitude_band.json'))
q3 = json.load(open('q3_null_decomposition.json')); q4 = json.load(open('q4_cuscuton_stress.json'))
q5 = json.load(open('q5_consistency.json')); q7 = json.load(open('q7_architecture.json'))
s = {
 'Q1': {'verdict': 'PARTLY_TRUE',
        'numbers': {'E_NVG_GeV': q1['E_NVG_GeV'], 'ratio': q1['ratio_density_GUT_over_NVG'], 'quoted_ratio': 7.35e66,
                    'T_max_GeV': q1['T_max_GeV'], 'T_EW_GeV_from_memory': 160.0},
        'why': 'arithmetic reproduced; the conflict of an NVG-scale bounce with early-universe physics is already in the repo; "proved" is a model-dependent estimate'},
 'Q2': {'verdict': 'PARTLY_TRUE',
        'numbers': {'band_V_end_GeV': q2['band_V_end^(1/4)_GeV'], 'band_rho_end_GeV': q2['band_rho_end^(1/4)_GeV'],
                    'kappa2_eps_at_3.2e16': q2['kappa^2*eps if |V_end|=E^4']},
        'why': 'GUT-scale end of ekpyrosis is the literature estimate; "MUST be 3.20e16 GeV by Planck" is one point of a band; A_s is fitted'},
 'Q3': {'verdict': 'FALSE',
        'numbers': q3['B_random_test'],
        'why': 'the decomposition is an identity for every unit timelike vector (algebra TRUE); it is not a property of NVG or of the cuscuton; the repo postulates no null vector field'},
 'Q4': {'verdict': 'PARTLY_TRUE',
        'numbers': q4['C_residuals'],
        'why': 'T is not zero but the cosmological value on each slice; residual 1e-75 (NVG scale) or 1e-142 (GUT scale) of the solar density; exact zero only in the static K = 0 limit; khronon terms with alpha != 0 are not zero'},
 'Q5': {'verdict': 'NOT_CHECKABLE',
        'numbers': {'f_NL_pull': q5['f_NL']['pull_sigma'], 'r_at_CMB': q5['r_at_CMB_scales'], 'window': q5['window'], 'bounce_vs_M*': q5['bounce_vs_M*']},
        'why': 'author files not available; internal consistency: f_NL fits, r bound is empty, the window is a construction, M_* lies 42 to 262 times below the bounce energy scale'},
 'Q6': {'verdict': 'PARTLY_TRUE',
        'numbers': {'(m_omega/E_GUT)^4': q1['x_nuc_candidates']['(m_omega/E_GUT)^4'], 'eps_sat/E_GUT^4': q1['x_nuc_candidates']['eps_sat(n0=0.16, E/A=-16 MeV)/E_GUT^4'],
                    'rho_c_NVG/E_GUT^4': q1['x_nuc_candidates']['rho_c_NVG/rho_GUT = (E_NVG/E_GUT)^4']},
        'why': 'the number is (m_omega/E_GUT)^4, not a nuclear density; compatibility by 67 orders of separation is a triviality; nothing in the RMF block is NVG-specific by the repo audit'},
 'Q7': {'verdict': 'PARTLY_TRUE',
        'numbers': q7['core_scale'],
        'why': 'no contradiction only because the blocks share nothing but G, hbar, c; three models, not one theory; 14 or more parameters against 2 equalities; 12/12 is the author\'s own script'},
 'Q8': {'verdict': 'NOT_CHECKABLE',
        'why': 'gain is the honest separation of sectors; every numerical claim of Blocks 1 and 2 needs the author files'},
}
json.dump(s, open('summary.json', 'w'), indent=1)
print(json.dumps({k: v['verdict'] for k, v in s.items()}, indent=1))
