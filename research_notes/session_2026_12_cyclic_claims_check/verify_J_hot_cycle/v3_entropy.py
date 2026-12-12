#!/usr/bin/env python3
"""P3 and the timing of radiation production (P2 'delayed transfer'). Declared first-attempt model, own engine."""
import json, math, warnings
import numpy as np
from scipy.integrate import solve_ivp
warnings.filterwarnings('ignore')
from vhot import Pot, Hot, T_of_rho, S3

MPL = 2.435e18; EB = 3.2e16; MSTAR = 7.70e14
out = {}
pot = Pot()

def analyse(c_r, c_m, n=4, K_d=None, rr0=1e-30, nb=5, label=''):
    m = Hot(pot, c_r=c_r, c_m=c_m, n=n, K_d=K_d, rtol=1e-11)
    res = m.run(u_b=1.0, rr0=rr0, n_bounces=nb, traj=True)
    ev = res['events']; cyc = res['cycles']
    tr = res['traj']
    N = np.array([s[0] for s in tr]); rr = np.array([s[3] for s in tr]); rm = np.array([s[4] for s in tr]); vv = np.array([s[2] for s in tr])
    bN = [e[1] for e in ev if e[0] == 'bounce']
    minima = [0] + [j for j in range(1, len(N) - 1) if N[j] < N[j - 1] and N[j] <= N[j + 1]]   # sample index of each bounce (local minimum of ln a)
    def pre(i, Nb):
        # comoving radiation (a = 1 at the bounce) during the contraction before bounce i, as a function of x = N - Nb > 0
        xs, Rs = [], []
        for j in range(minima[i], 0, -1):
            x = tr[j][0] - Nb
            if x > 3: break
            xs.append(x); Rs.append(tr[j][3]*math.exp(4*x))
        o = np.argsort(xs); return np.array(xs)[o], np.array(Rs)[o]
    rows = []
    for i, c in enumerate(cyc):
        Nb = bN[i]; Nb_next = bN[i + 1]
        # comoving radiation normalised to a = 1 at the bounce that starts the cycle
        seg = (N >= Nb - 6) & (N <= Nb + c.get('N_kin', 3.0) + 2)
        # time ordering: samples are chronological; take those of this cycle's start: indices between the previous turnaround and K = rho_r
        idx = np.where(seg)[0]
        r = dict(cycle=i + 1, Delta_N=c['Delta_N'])
        if 'N_kin' in c:
            Rfin = c['rho_r_reh']*math.exp(4*c['N_kin'])          # comoving radiation at K = rho_r
            # final comoving radiation well after production: at the end of the radiation era
            r['R_at_reh'] = Rfin
            r['rr_at_bounce'] = c['rr_b']
            r['fraction_present_at_bounce'] = c['rr_b']/Rfin
            # chronological slice (process note: the first version selected samples by the value of N only; the cumulative N of the
            # next expansion overlaps with the end of the previous dark-energy era, which polluted the interpolation. Fixed: by index.)
            j0 = minima[i]
            post = []
            for j in range(j0, len(tr)):
                x = tr[j][0] - Nb
                if x > c['N_kin'] + 1: break
                if x >= 0: post.append((x, tr[j][3]*math.exp(4*x)))
            xs = np.array([0.0] + [p[0] for p in post]); Rs = np.array([c['rr_b']] + [p[1] for p in post])
            o = np.argsort(xs); xs, Rs = xs[o], Rs[o]
            r['fraction_present_1_efold_BEFORE_bounce'] = float(np.interp(1.0, *pre(i, Nb))/Rfin) if i > 0 else None
            for dn in (0.1, 0.25, 0.5, 1.0, 2.0):
                r['fraction_present_%.2f_efold_after_bounce' % dn] = float(np.interp(dn, xs, Rs)/Rfin)
            r['rr_max_after_bounce'] = float(max(c['rr_b'], max([tr[j][3] for j in range(j0, min(j0 + 400, len(tr))) if 0 <= tr[j][0] - Nb <= 1.0] or [0])))
            r['T_bounce_GeV'] = T_of_rho(c['rr_b']); r['T_max_GeV'] = T_of_rho(r['rr_max_after_bounce']); r['T_reh_GeV'] = c['T_reh_GeV']
            r['T_max_over_Mstar'] = r['T_max_GeV']/MSTAR; r['T_reh_over_Mstar'] = c['T_reh_GeV']/MSTAR
            r['entropy_made_comoving_R^(3/4)'] = Rfin**0.75
        if 'rr_today' in c:
            Tg = T_of_rho(c['rr_today'], g=3.363)
            H = math.sqrt(c['E_today']/3.0)*EB**2/MPL
            r['T_today_GeV'] = Tg; r['H_today_GeV'] = H
            r['S_Hubble_today'] = (2*math.pi**2/45)*3.909*Tg**3*(4*math.pi/3)/H**3
            r['E_today'] = c['E_today']
        if 'rr_turn' in c:
            old = c['rr_turn']*math.exp(-4*c['N_contraction'])      # N_contraction < 0: blueshift of the old radiation up to the next bounce
            r['old_radiation_at_next_bounce'] = old; r['new_radiation_at_next_bounce'] = c['rr_b_next']; r['old_over_new'] = old/c['rr_b_next']
            oldm = c['rm_turn']*math.exp(-3*c['N_contraction']); r['old_dust_at_next_bounce'] = oldm
            # pure dilution prediction: rr_reh * exp(-4 (Delta_N - N_kin))
            if 'N_kin' in c:
                r['old_radiation_predicted_exp(-4(DN-Nkin))'] = c['rho_r_reh']*math.exp(-4*(c['Delta_N'] - c['N_kin']))
        r['gamma_volume_exp(-3DN)_log10'] = -3*c['Delta_N']/math.log(10)
        rows.append(r)
    return dict(label=label, c_r=c_r, c_m=c_m, n=n, K_d=K_d, rr0=rr0, status=res['status'], rows=rows)

a = analyse(1e-5, 1e-29, rr0=1e-2, label='declared model, start with rho_r0 = 1e-2')
out['base'] = a
rs = a['rows']
for r in rs:
    print({k: (('%.5g' % v) if isinstance(v, float) else v) for k, v in r.items() if k in ('cycle','Delta_N','R_at_reh','fraction_present_at_bounce','fraction_present_1_efold_BEFORE_bounce','fraction_present_0.25_efold_after_bounce','fraction_present_0.50_efold_after_bounce','fraction_present_2.00_efold_after_bounce','T_max_GeV','T_bounce_GeV','T_reh_GeV','S_Hubble_today','old_over_new')})
vals = [r['entropy_made_comoving_R^(3/4)'] for r in rs[1:]]
out['entropy_per_cycle_spread_cycles2to5'] = (max(vals) - min(vals))/vals[-1]
vals = [r['S_Hubble_today'] for r in rs[1:]]
out['S_Hubble_today_spread_cycles2to5'] = (max(vals) - min(vals))/vals[-1]
out['S_Hubble_today_cycle1_over_limit'] = (rs[0]['S_Hubble_today']/rs[-1]['S_Hubble_today']) if 'S_Hubble_today' in rs[0] else 'no today event in cycle 1'
print('spread entropy per cycle', out['entropy_per_cycle_spread_cycles2to5'], 'spread S_H', out['S_Hubble_today_spread_cycles2to5'], 'first/limit', out['S_Hubble_today_cycle1_over_limit'])

# --- time-reversal test near the bounce (own T-mode integration)
def reversal(c_r):
    m = Hot(pot, c_r=c_r, c_m=0.0)
    V, _ = pot.VVp(1.6491236)
    y0 = np.array([1.6491236, math.sqrt(2*(1 - V - 1e-20)), math.pi, 0.0, 1e-20, 1e-30])
    f = lambda s, y: m.rhsT(s, y, 1.0)
    a = solve_ivp(f, (0, 3.0), y0, method='DOP853', rtol=1e-12, atol=1e-16)
    y1 = a.y[:, -1].copy()
    y1[1] = -y1[1]; y1[2] = 2*math.pi - y1[2]       # v -> -v, H -> -H
    b = solve_ivp(f, (0, 3.0), y1, method='DOP853', rtol=1e-12, atol=1e-16)
    y2 = b.y[:, -1]
    return dict(c_r=c_r, forward_end=dict(phi=y1[0], v=-y1[1], N=y1[3], rr=y1[4]), back_end=dict(phi=y2[0], v=-y2[1], theta=2*math.pi - y2[2], N=y2[3], rr=y2[4]),
                return_error_phi=abs(y2[0] - y0[0]), return_error_v=abs(-y2[1] - y0[1]), return_error_N=abs(y2[3]), rr_start=y0[4], rr_mid=y1[4], rr_end=y2[4])
out['time_reversal'] = [reversal(0.0), reversal(1e-5), reversal(1e-2)]
for r in out['time_reversal']:
    print('reversal c_r', r['c_r'], 'err phi %.2e v %.2e N %.2e' % (r['return_error_phi'], r['return_error_v'], r['return_error_N']), 'rr start/mid/end %.3e %.3e %.3e' % (r['rr_start'], r['rr_mid'], r['rr_end']))
json.dump(out, open('v3_entropy.json', 'w'), indent=1, default=float)
