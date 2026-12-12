#!/usr/bin/env python3
"""Y3b: baseline run. c = 5.07, Delta = b/c - 1 = 0.0161 (set from the analytic formula to target 0.9651: declared tuning),
bending strength V1 from the rule V1 = 0.5 phidot^2(phi_c)/w measured in a run without bending (rule fixed before the run).
Outputs entropy spectrum at the end of the ekpyrotic phase, curvature spectrum after the turn, tensor spectrum, r(k)."""
import json
import sys
import numpy as np
from y3lib import Model, fit_index


def calibrate_V1(c, Delta, phi_c=-1.5, w=0.5, Vm_factor=1.0):
    m0 = Model(c=c, Delta=Delta, V1=0.0, phi_c=phi_c, w=w, Vm_factor=Vm_factor)
    s = m0.background_only(phi_c)
    pd = s.y[1, -1]
    return 0.5*pd*pd/w, float(pd), float(s.t[-1])


def spectrum(c=5.07, Delta=0.0161, ks=None, phi_c=-1.5, w=0.5, V1_factor=1.0, Vm_factor=1.0, verbose=False):
    if ks is None:
        ks = np.logspace(-3, -1, 9)
    V1, pd_c, t_c = calibrate_V1(c, Delta, phi_c, w, Vm_factor)
    m = Model(c=c, Delta=Delta, V1=V1*V1_factor, phi_c=phi_c, w=w, Vm_factor=Vm_factor)
    marks = [('ek_end', m.phi_e), ('before_turn', phi_c + 2.5*w), ('after_turn_4w', phi_c - 4*w), ('final_6w', phi_c - 6*w)]
    rows = []
    for k in ks:
        r = m.run_mode(k, marks)
        rows.append(r)
        if verbose:
            print('k=%.4g PS_ekend=%.4e PR_final=%.4e (4w: %.4e) PR_phi_vac=%.3e PT=%.3e theta_fin=%.3f eps_fin=%.2f' % (
                k, r['ek_end']['P_S'], r['final_6w']['P_R'], r['after_turn_4w']['P_R'], r['final_6w']['P_R_from_phi_vacuum'], r['final_6w']['P_T'],
                r['final_6w']['theta'], r['final_6w']['eps']), flush=True)
    get = lambda mark, key: np.array([r[mark][key] for r in rows])
    eps = c*c/2
    out = {'c': c, 'eps': eps, 'Delta': Delta, 'b': m.b, 'V1': m.V1, 'V_m': m.Vm, 'phi_c': phi_c, 'w': w, 'ks': list(map(float, ks)),
           'n_s_analytic_scaling': 1 - 2*Delta*eps/(eps - 1), 'n_t_analytic_scaling': 2*eps/(eps - 1)}
    for mark, key, name in (('ek_end', 'P_S', 'entropy_at_ek_end'), ('final_6w', 'P_R', 'curvature_final'), ('after_turn_4w', 'P_R', 'curvature_after_turn_4w'),
                            ('final_6w', 'P_R_from_chi_vacuum', 'curvature_final_converted_part'), ('final_6w', 'P_R_from_phi_vacuum', 'curvature_final_adiabatic_vacuum_part'),
                            ('final_6w', 'P_T', 'tensor_final'), ('ek_end', 'P_T', 'tensor_at_ek_end'), ('before_turn', 'P_R', 'curvature_before_turn')):
        P = get(mark, key)
        sl, ic, loc = fit_index(np.array(ks), P)
        out[name] = {'P': P.tolist(), 'slope_dlnP_dlnk': sl, 'local_slopes': loc}
    out['n_s_entropy'] = 1 + out['entropy_at_ek_end']['slope_dlnP_dlnk']
    out['n_s_curvature'] = 1 + out['curvature_final']['slope_dlnP_dlnk']
    out['n_s_curvature_local_range'] = [1 + min(out['curvature_final']['local_slopes']), 1 + max(out['curvature_final']['local_slopes'])]
    out['n_t'] = out['tensor_final']['slope_dlnP_dlnk']
    out['n_t_at_ek_end'] = out['tensor_at_ek_end']['slope_dlnP_dlnk']
    out['n_t_at_ek_end_local'] = out['tensor_at_ek_end']['local_slopes']
    PR, PT = get('final_6w', 'P_R'), get('final_6w', 'P_T')
    out['r_of_k'] = (PT/PR).tolist()
    out['r_slope'] = fit_index(np.array(ks), PT/PR)[0]
    out['R_plateau_check_P(6w)/P(4w)'] = (get('final_6w', 'P_R')/get('after_turn_4w', 'P_R')).tolist()
    out['conversion_P_R_final/P_S_ek_end'] = (PR/get('ek_end', 'P_S')).tolist()
    out['theta_final'] = rows[0]['final_6w']['theta']
    out['H_ek_end'] = rows[0]['ek_end']['H']
    out['P_R_at_k_mid'] = float(PR[len(ks)//2])
    return out


if __name__ == '__main__':
    o = spectrum(verbose=True)
    json.dump(o, open(__file__.replace('.py', '.json'), 'w'), indent=1)
    for kk in ('n_s_analytic_scaling', 'n_s_entropy', 'n_s_curvature', 'n_s_curvature_local_range', 'n_t_analytic_scaling', 'n_t', 'n_t_at_ek_end', 'n_t_at_ek_end_local', 'r_of_k', 'r_slope', 'R_plateau_check_P(6w)/P(4w)',
               'conversion_P_R_final/P_S_ek_end', 'theta_final', 'V1', 'V_m', 'H_ek_end'):
        print(kk, o[kk])
    print('entropy local slopes', o['entropy_at_ek_end']['local_slopes'])
    print('adiabatic vacuum part slope', o['curvature_final_adiabatic_vacuum_part']['slope_dlnP_dlnk'], 'curvature before turn slope', o['curvature_before_turn']['slope_dlnP_dlnk'])
