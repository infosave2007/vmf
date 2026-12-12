#!/usr/bin/env python3
"""Collect the main numbers of group K (observables) into summary.json. Reads the result files of this directory only."""
import json, math
g = json.load(open('q1_gw.json')); b = json.load(open('q1b_bbn_window.json')); a3 = json.load(open('q3_analysis.json'))
t5 = json.load(open('q5_thawing.json')); bao = json.load(open('q5b_bao_direct.json')); f6 = json.load(open('q6_future.json')); z7 = json.load(open('q7_zeq_check.json'))
S = {}
A = g['variantA_summary']
S['Q1'] = dict(
    quoted=dict(f_GHz=5.18, Omega_h2=2.23e-11, T_reh_min_GeV=2.20e8),
    formula_reproducing_quoted_f='H_b/(2 pi) redshifted through kination that starts at rho = 3 H_b^2 M_Pl^2 = rho_c/4: %.4g Hz' % g['simple_estimates_Hz']['f = H_b/(2 pi) redshifted as if kination started at rho = 3 H_b^2 M_Pl^2 = rho_c/4 (GR relation)'],
    own_peak={k: dict(f_Hz=v['f_peak_Hz'], Omega_h2=v['Omega_GW_h2_peak'], integral=v['integral_dlnf']) for k, v in
              [('A stiff both sides', A), ('B eps=50 ends at rho/rho_c=1e-3', g['variantB']['rho_end=0.001']['summary']), ('B ends at 0.1', g['variantB']['rho_end=0.1']['summary']),
               ('B ends at 0.5 (peak beyond the k grid, lower bound)', g['variantB']['rho_end=0.5']['summary'])]},
    own_at_quoted_frequency=b['own Omega_GW h2 at the quoted frequency 5.18 GHz (variant A, interpolated)'],
    ratio_own_over_quoted=b['ratios own/quoted'],
    BBN_limit=b['BBN_limit_integrated_Omega_GW_h2 (1801.04268 eq. 125, Delta N_eff < 0.30 from 1807.06209 sec. 7.5.1)'],
    T_reh_min={k: v['T_reh_min_GeV'] for k, v in b['T_reh_lower_limit'].items()},
    window_orders=dict(quoted=b['quoted_window_orders = log10(1.54e14/2.20e8)'], own_A=b['own_window_orders (variant A integral)'], own_B01=b['own_window_orders (variant B rho_end=0.1 integral)']),
    k_peak_over_M_star_max={k: v for k, v in b.items() if 'k_phys' in k},
    strain=dict(quoted=b['h_c quoted (5.18 GHz, 2.23e-11)'], own=b['h_c own variant A peak'], BBN_5GHz=b['h_c at BBN bound, 5 GHz'],
                best_concepts_2011_12414='1e-30..1e-26 at about 10 GHz (theory, enhanced magnetic conversion); built devices 1e-21..1e-12'),
    Delta_N_eff_at_T_reh_1e12=dict(own=A['integral_dlnf']/5.6e-6, quoted_peak=2.23e-11/5.6e-6),
    T_reh_below_which_DeltaNeff_gt_0p06_own_GeV=1e12*(A['integral_dlnf']/(5.6e-6*0.06))**0.75)
S['Q2'] = dict(M_star_max_GeV=b['M_star_max = sqrt(1e-7) M_Pl'], upper_edge=b['upper_edge = M_star/5'], E_b_where_H_b_eq_M_star=b['E_b at which H_b = M_star (GeV)'],
               H_b_table=b['H_b_table'], M_star_if_pulsar_alpha2_hat_limit=math.sqrt(1.6e-9)*2.435e18,
               matter_LV_bound_GeV='> 2e16 (1304.5795 sec. 7; 1711.08845 sec. III) if the scale is universal')
S['Q3'] = dict(declared_maps={k: {kk: vv for kk, vv in v.items() if kk not in ('rows', 'rows_converged')} for k, v in a3['declared_maps'].items()},
               extension={k: dict(zero=v['zero_crossings_A'], width_abs_lt_1=v['width_A_abs_lt_1'], width_Planck=v['width_A_inside_Planck'], width_near_quoted=v['width_A_within_0p05_of_m0p364'],
                                  efolds=v['conversion_efolds_at_A0p8'], fmin=min(v['fNL']), fmax=max(v['fNL'])) for k, v in a3['extension_c10'].items()})
S['Q4'] = dict(kappa_for_edges=a3['kappa_for_quoted_edges_eps50_no_tilt'], own_E_end_sat=a3['declared_maps']['sat_w0.6'].get('E_end_band_GeV_inside_Planck'),
               own_E_end_exp=a3['declared_maps']['exp_w0.3'].get('E_end_band_GeV_inside_Planck'), E_vs_c=a3['E_end_vs_c_at_A0p8_sat_w0p6_GeV'], tilt_factor=a3['tilt_factor exp(-(1-ns)*60)'])
S['Q5'] = dict(slope_match=t5['slope_that_reproduces_quoted_w0'], table={str(r['lam']): dict(F1=r['F1'], F3=r['F3'], ratio=r['wa_over_(1+w0)_F1']) for r in t5['table'] if r['lam'] in (0.25, 0.5, 0.65, 0.7, 1.0, 1.4)},
               bao_direct=bao)
S['Q6'] = f6
S['Q7'] = z7
json.dump(S, open('summary.json', 'w'), indent=1)
print(json.dumps(S['Q1'], indent=1)[:3000])
print(json.dumps(S['Q2'], indent=1)[:600])
