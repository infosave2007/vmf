# Verifier summary: collects decisive numbers and verdicts into vsummary.json
import json
d = __file__.rsplit('/', 1)[0]
g = json.load(open(d + '/vq1_gw.json')); a = json.load(open(d + '/vq2467_arith.json')); t = json.load(open(d + '/vq5_thawing.json'))
n3 = json.load(open(d + '/vq3_analysis.json')); w3 = json.load(open(d + '/vq3b_windows.json'))
B = g['routeB']; A = g['routeA']['summary_Treh_1e12']
out = dict(
 overall="CONFIRMED_WITH_CAVEAT",
 deviations_from_declared=["Q3: declared walls 1/d^2 and 1/sinh^2 d give only sharp reflections with negligible conversion; maps were made for two steep non-exponential walls (Wd, We) and for scattering off a Gaussian hill near the end of the ekpyrotic phase (five parameter sets). Chosen after seeing the sharp-wall result, not tuned to an f_NL target.",
                           "Q3: turning angle is an output of the hill maps (axis is the impact parameter), not a calibrated input.",
                           "Q5: radiation neglected in the scalar-field dynamics (start at z about 300); exact in the distance integrals."],
 Q1=dict(verdict="PARTLY_TRUE", f_hubble_GHz=g['f_Hubble_scale_GHz'], routeA=A,
         routeB=[{k: v for k, v in b.items() if k not in ('k', 'n')} for b in B],
         peak_GHz_range=[min(b['f_peak_GHz'] for b in B + [A]), max(b['f_peak_GHz'] for b in B + [A])],
         peak_Omh2_range=[min(b['Omh2_peak'] for b in B + [A]), max(b['Omh2_peak'] for b in B + [A])],
         ratio_peak_range=[min(b['ratio_peak_to_quoted'] for b in B + [A]), max(b['ratio_peak_to_quoted'] for b in B + [A])],
         ratio_at_5p18_range=[min(b['ratio_at_5p18_to_quoted'] for b in B + [A]), max(b['ratio_at_5p18_to_quoted'] for b in B + [A])],
         Tmin_range=[min(b['T_reh_min_GeV'] for b in B + [A]), max(b['T_reh_min_GeV'] for b in B + [A])],
         k_over_Mstar_at_peak=[min(b['kphys_over_Hb_at_bounce'] for b in B + [A])/6.343, max(b['kphys_over_Hb_at_bounce'] for b in B + [A])/6.343],
         reverse_engineering="Omega = (H_b/M_Pl)^2/(36 pi^2) at rho = rho_c/4, grown as a^2 to reheating, gives 2.19e-11 (1.6% below the quoted 2.23e-11); a guess, not a derivation"),
 Q2=dict(verdict="PARTLY_TRUE", **a['Q2']),
 Q3=dict(verdict="PARTLY_TRUE", maps={k: {x: y for x, y in v.items() if not isinstance(y, (list, dict))} for k, v in n3.items() if isinstance(v, dict) and k.startswith(('hill', 'Wd', 'We'))},
         efficiency_bands={k: v for k, v in w3.items() if k != 'zero_crossings'},
         windows={k: dict(frac_abs_lt_1=v['mean_fraction_abs_lt_1'], frac_target_pm_0p05=v['mean_fraction_target'], n_crossings=len(v['crossings'])) for k, v in w3['zero_crossings'].items()},
         null_test_exponential_wall=n3['Wc_null'][:2]),
 Q4=dict(verdict="PARTLY_TRUE", **a['Q4']),
 Q5=dict(verdict="PARTLY_TRUE", quoted_ends=t['quoted_ends'], gaussian=t['gaussian_distance'],
         direct={k: dict(lcdm_chi2=v['lcdm']['chi2'], cpl_chi2=v['cpl_free']['chi2'], dchi2_cpl=v['dchi2_cpl'], cpl_best=v['cpl_free']['params'][3:],
                         thaw_free_lambda=v['thaw_free']['params'][3], dchi2_thaw_free=v['dchi2_thaw_free'],
                         thaw_fixed={str(x['fixed']): x['dchi2_vs_lcdm'] for x in v['thaw_fixed']}) for k, v in t['direct_chi2'].items() if isinstance(v, dict)},
         F3=t['F3_distance_fit']),
 Q6=dict(verdict="PARTLY_TRUE", exponential=a['Q6_exponential'], plateau_cliff=a['Q6_plateau_cliff']),
 Q7=dict(verdict="PARTLY_TRUE", **a['Q7']),
)
json.dump(out, open(d + '/vsummary.json', 'w'), indent=1)
print('ok', out['Q1']['peak_GHz_range'], out['Q1']['peak_Omh2_range'], out['Q1']['ratio_peak_range'], out['Q1']['ratio_at_5p18_range'], out['Q1']['Tmin_range'], out['Q1']['k_over_Mstar_at_peak'])
print(a['Q2'])
