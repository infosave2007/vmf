#!/usr/bin/env python3
"""Y5: internal consistency of the quoted perturbation numbers (the reported model's files are not available)."""
import json
import numpy as np
import mpmath as mp

out = {}
nt = 2.1688
eps = nt/(nt - 2)                      # n_t = 2 eps/(eps - 1) for vacuum tensors in a ~ (-t)^(1/eps)
c = np.sqrt(2*eps)
out['from_n_t'] = {'n_t': nt, 'eps': eps, 'p=1/eps': 1/eps, 'c=sqrt(2 eps)': c, 'n_t_for_c=5.07': 2*(5.07**2/2)/(5.07**2/2 - 1), 'w_ek=2eps/3-1': 2*eps/3 - 1}
ns = 0.96510
out['from_n_s'] = {'n_s': ns, 'Delta=b/c-1 needed (non-minimal entropic, Fertig et al eq. 11)': (1 - ns)*(eps - 1)/(2*eps),
                   'identity': 'n_s - 1 = -Delta * n_t in the scaling solution', 'minimal entropic (Lehners et al eq. 5.1): d ln eps/dN needed': 2/eps - (ns - 1),
                   'minimal entropic: 2/eps (blue part)': 2/eps}
r1, r2 = 4.49e-5, 4.84e-3
slope = nt - (ns - 1)
out['r_range'] = {'r_min': r1, 'r_max': r2, 'ratio': r2/r1, 'slope_of_r(k)=n_t-(n_s-1)': slope, 'k_max/k_min implied': (r2/r1)**(1/slope),
                  'e-folds_of_k implied': float(np.log(r2/r1)/slope),
                  'r_at_k_smaller_by_N_efolds_than_r_min_point': {str(N): float(r1*np.exp(-slope*N)) for N in (5, 10, 30, 60)},
                  'comment': 'a k-independent r is impossible with n_t = 2.17 and n_s = 0.965: r changes by a factor e^2.2 = 9.1 per e-fold of k'}
dN = 73.4161
out['gamma'] = {'dN': dN, 'exp(-3 dN)': float(mp.exp(-3*dN)), 'log10': float(-3*dN/mp.log(10)), 'exp(dN)': float(mp.exp(dN)), 'exp(73.4)': float(mp.exp(73.4)),
                'quoted': {'gamma': 2.23e-96, 'growth': 7e31}}
out['HL_coefficient'] = {'derived': 'omega^2 -> 16 (1 + r) Y c6 kappa^4/M^4 at H = 0 (y2_action_hl.json), Y = phidot^2/2, r = Hdot/Y, kappa = k/a',
                         'at r=-1/3': '32 Y c6 kappa^4/(3 M^4): equals the quoted limit if K = kappa^2 = k^2/a^2',
                         'at r=-1 (GR turnaround)': 0.0,
                         'wording': "'z = 3 scaling proportional to K^3' is omega^2 ~ K^3 = kappa^6, i.e. omega ~ k^3: consistent only with K = k^2/a^2; at H = 0 the scaling is z = 2 (omega ~ k^2), not z = 3"}
g1 = (4.93e-12, 2.03e-15); g2 = (4.93e-8, 2.16e-11)
out['lattice'] = {'ratio_amp_1e-5': g1[0]/g1[1], 'ratio_amp_1e-3': g2[0]/g2[1], 'initial_scaling_amp^2': g2[0]/g1[0], 'final_scaling': g2[1]/g1[1],
                  'per_cycle_factor_if_8_cycles': (g1[0]/g1[1])**(1/8),
                  'net_efolds_per_cycle_if_rho_grad~a^-2 (frozen long wave)': float(np.log(g1[0]/g1[1])/(2*8)),
                  'net_efolds_per_cycle_if_rho_grad~a^-4 (free short wave)': float(np.log(g1[0]/g1[1])/(4*8)),
                  'expected_log10_drop_per_cycle_for_dN=73.4_and_a^-2': float(2*dN/np.log(10)),
                  'comment': 'a drop by 2400 in 8 cycles corresponds to about 0.5 net e-folds per cycle for a comoving wave, not 73.4: the lattice run cannot have used the 73-e-fold cycle, or rho_grad is defined differently'}
out['cs2_at_reported_turnaround'] = {'r': -1/3, 'cs2_IR(H=0) = -1/3 + 2r/3': -1/3 + 2*(-1/3)/3, 'cs2_UV(H=0) = 1 + 2r': 1 + 2*(-1/3),
                                     'band_edge kappa/sqrt(Y) = sqrt((1-2r)/(1+2r))': float(np.sqrt((1 + 2/3)/(1 - 2/3)))}
out['GR_deviation_bound'] = {'statement': 'with cuscuton velocity > 0, dU/dt = 3 mu^2 H chidot: -U grows with density on both branches, so |U| >= rho_t above the turnaround density and 1 - G_cosmo/G_N >= rho_t/rho',
                             'consequence_for_quoted_12_digits_at_1e-4': 'rho_turnaround <= 1e-16 in the same units (if 1e-4 is a density), or the argument 1e-4 is not a density'}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
