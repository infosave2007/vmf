#!/usr/bin/env python3
"""P3 (+ the 'delayed transfer' question of P2): when is the radiation made, how hot is it at the bounce, entropy per cycle,
Hubble-volume entropy at fixed H in successive cycles, fate of old radiation and dust, time-reversal test of the Q term.
Reference model = declared first attempt (V_DE = 1e-112, c_r = 1e-6, c_m = 1e-30). Units rho_c = 1; GeV via E_b = 3.2e16 GeV."""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from hotlib import Pot, Hot, T_of_rho
MPL, EB, MSTAR = 2.435e18, 3.2e16, 7.70e14
out = {}
pot = Pot()
m = Hot(pot, c_r=1e-6, c_m=1e-30, rtol=1e-11)
r0 = m.run(m.bounce_state(1.5), n_bounces=3)
c = r0['cycles'][-1]
# restart exactly at the converged bounce with a trajectory
m2 = Hot(pot, c_r=1e-6, c_m=1e-30, rtol=1e-11, max_step=0.02)
res = m2.run(m2.bounce_state(c['u_b_next'], c['rho_r_b_next'], c['rho_m_b_next']), n_bounces=1, traj=True)
cy = res['cycles'][0]
tr = res['traj']
N = np.array([s[1] for s in tr]); rr = np.array([s[8] for s in tr]); rm = np.array([s[9] for s in tr]); E = np.array([s[5] for s in tr]); K = np.array([s[6] for s in tr])
Rc = rr*np.exp(4*N)                       # comoving radiation energy, a = 1 at the starting bounce
iturn = int(np.argmax(N))
Rfin = Rc[iturn]                          # value at the turnaround (before the next pre-bounce burst)
prof = {'rho_r at the bounce / rho_c (made during the contraction before the bounce)': float(rr[0]),
        'fraction of the cycle radiation already present AT the bounce': float(Rc[0]/Rfin)}
for dn in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 6.06):
    i = int(np.searchsorted(N[:iturn], dn)); prof['fraction made by N = %.2f after the bounce' % dn] = float(Rc[i]/Rfin)
# when (in N) before the bounce is it made: use the contraction part of the same trajectory (turnaround -> next bounce)
Ncon = (N[iturn:] - N[-1])[::-1]; Rcon = (rr[iturn:]*np.exp(4*(N[iturn:] - N[-1])))[::-1]       # ln(a/a_bounce) >= 0, increasing after the flip
# (first version searched a decreasing array and returned the turnaround value for every entry: fixed, recorded)
for dn in (2.0, 1.0, 0.5, 0.25, 0.1, 0.03):
    i = int(np.searchsorted(Ncon, dn)); prof['pre-bounce: fraction of the at-bounce radiation present when ln(a/a_b) = %.2f (contracting)' % dn] = float(Rcon[i]/Rcon[0])
Tb = T_of_rho(rr[0]); Tmax = T_of_rho(rr.max()); Trh = cy['T_reh_GeV(E_b=3.2e16)']
prof.update({'T of the radiation at the bounce if thermal (GeV)': Tb, 'max T in the cycle (GeV)': Tmax, 'N of max rho_r relative to the bounce': float(N[int(np.argmax(rr))]),
             'T_reh (K = rho_r) GeV': Trh, 'N_kin': cy['N_kin'], 'T_bounce/T_reh': Tb/Trh, 'T_bounce / M_* bound': Tb/MSTAR, 'T_reh / M_* bound': Trh/MSTAR,
             'kinetic scale (2K)^(1/4) at the bounce / M_*': EB*(2*K[0])**0.25/MSTAR,
             'relation': 'T_max = (T_reh (0.411 E_b)^2)^(1/3) for rho_r ~ a^-4, K ~ a^-6',
             'T_reh for which T_bounce = M_* bound (GeV)': MSTAR**3/((30/(math.pi**2*106.75))**0.5*EB**2),
             'T_reh for which T_bounce = M_*/10 (GeV)': (MSTAR/10)**3/((30/(math.pi**2*106.75))**0.5*EB**2)})
out['when_is_radiation_made'] = prof
out['reference_cycle'] = {k: cy.get(k) for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'z_eq', 'bounce_err', 'turn_err', 'rho_r_turn', 'rho_m_turn')}
out['reference_cycle']['max constraint residual in integrated windows'] = res['max_constraint_residual_in_integrated_windows']

# --- entropy bookkeeping
g = 106.75
def s_of_rho(r):            # entropy density in units E_b^3
    T = (30*r/(math.pi**2*g))**0.25
    return 2*math.pi**2/45*g*T**3
def S_hubble(rho_r, Etot):  # entropy in one Hubble volume, H = sqrt(E/3) E_b^2/M_Pl
    H = math.sqrt(Etot/3)*EB**2/MPL
    return 4*math.pi/3*s_of_rho(rho_r)*EB**3/H**3
dN = cy['Delta_N']
ent = {'gamma_S = exp(-3 Delta_N)': '10^%.2f' % (-3*dN/math.log(10)), 'gamma_E = exp(-4 Delta_N) for comoving radiation energy': '10^%.2f' % (-4*dN/math.log(10)),
       'S in one Hubble volume at T_reh (K = rho_r)': S_hubble(cy['rho_r_reh'], 2*cy['rho_r_reh']),
       'S in one Hubble volume at equality': S_hubble(cy['rho_eq'], 2*cy['rho_eq']),
       'S in one Hubble volume today (model, g = 106.75 fluid)': S_hubble(cy['rho_r_today'], cy['E_today']),
       'real universe, photons + neutrinos, Hubble volume today (from memory)': 'about 3e88 to 1e89'}
# successive cycles from a seeded start: S_H at fixed E* in the radiation era
Estar = 1e-40
m3 = Hot(pot, c_r=1e-6, c_m=1e-30, rtol=1e-11)
r3 = m3.run(m3.bounce_state(1.5, 1e-2, 0.0), n_bounces=5, traj=True)
tr3 = r3['traj']; N3 = np.array([s[1] for s in tr3]); E3 = np.array([s[5] for s in tr3]); rr3 = np.array([s[8] for s in tr3]); md3 = [s[3] for s in tr3]; H3 = np.array([s[4] for s in tr3])
rows = []
for i in range(1, len(tr3)):
    if H3[i] > 0 and E3[i-1] > Estar >= E3[i] and E3[i] > 0:
        w = (math.log(Estar) - math.log(E3[i-1]))/(math.log(E3[i]) - math.log(E3[i-1]))
        lr = math.log(rr3[i-1]) + w*(math.log(rr3[i]) - math.log(rr3[i-1]))
        rows.append({'N at E = 1e-40': float(N3[i-1] + w*(N3[i] - N3[i-1])), 'rho_r/E there': math.exp(lr)/Estar, 'S_H': S_hubble(math.exp(lr), Estar)})
for j in range(1, len(rows)):
    rows[j]['S_H / S_H(previous)'] = rows[j]['S_H']/rows[j-1]['S_H']; rows[j]['S_H/S_H(last) - 1'] = rows[j]['S_H']/rows[-1]['S_H'] - 1
ent['Hubble-volume entropy at fixed E = 1e-40 rho_c in successive cycles (start seeded with rho_r0 = 1e-2)'] = rows
ent['Delta_N by cycle (seeded start)'] = [cc['Delta_N'] for cc in r3['cycles']]
ent['comoving radiation energy made per cycle (rho_r at the next bounce, a = 1 there)'] = [cc['rho_r_b_next'] for cc in r3['cycles']]
ent['relative spread of the radiation made in cycles 2..5'] = float(np.ptp([cc['rho_r_b_next'] for cc in r3['cycles'][1:]])/r3['cycles'][-1]['rho_r_b_next'])
ent['recurrence'] = ('exact in the bookkeeping: comoving radiation energy R_n = exp(-4 Delta_N) R_(n-1) + Delta_R (a = 1 at each turnaround); entropy density at fixed H: '
                     's_n = exp(-3 Delta_N) s_(n-1) + s_new if old and new gas are counted separately; Delta_R, s_new constant on the limit cycle. '
                     'The passive-dilution part is an identity of the fluid equation, not a test of the model.')
# old radiation and dust at the next bounce
ncon = -cy['N_contraction']
ent['old radiation at the next bounce / rho_c'] = cy['rho_r_turn']*math.exp(4*ncon)
ent['old dust at the next bounce / rho_c'] = cy['rho_m_turn']*math.exp(3*ncon)
ent['new radiation at the bounce / rho_c'] = cy['rho_r_b_next']; ent['new dust at the bounce / rho_c'] = cy['rho_m_b_next']
ent['old/new radiation at the bounce'] = ent['old radiation at the next bounce / rho_c']/cy['rho_r_b_next']
ent['temperature of old radiation at the turnaround (GeV), g = 3.363'] = T_of_rho(cy['rho_r_turn'], g=3.363)
ent['temperature of old radiation at the next bounce (GeV)'] = T_of_rho(ent['old radiation at the next bounce / rho_c'], g=3.363)
out['entropy'] = ent

# --- time reversal: integrate forward from the bounce, flip (v, H), integrate the same tau again
def trev(c_r, tau1=3.0):
    mm = Hot(pot, c_r=c_r, c_m=0.0, rtol=1e-11); mm.mode = 'i'
    y0 = mm.bounce_state(2.1728)
    y0[4] = 1e-30; y0[5] = 1e-30
    f = lambda t, y: mm.rhs(t, y)
    a = solve_ivp(f, (0, tau1), y0, method='DOP853', rtol=1e-12, atol=1e-18)
    yA = a.y[:, -1].copy(); yR = yA.copy(); yR[1] *= -1; yR[2] *= -1
    b = solve_ivp(f, (0, tau1), yR, method='DOP853', rtol=1e-12, atol=1e-18, dense_output=True)
    # reversed run in proper time is not the same tau map when sigma differs; find the point of closest return in phi
    ts = np.linspace(0, tau1, 20001); Y = b.sol(ts)
    j = int(np.argmin(np.abs(Y[0] - y0[0])))
    yB = Y[:, j]
    rho = lambda y: y[4]*math.exp(-4*y[3])
    return {'c_r': c_r, 'forward: N, v, rho_r at tau1': [float(yA[3]), float(yA[1]), rho(yA)],
            'after reversal, at the return to phi_b: v + v_b': float(yB[1] + y0[1]), 'H there': float(yB[2]), 'N there': float(yB[3]),
            'rho_r there': rho(yB), 'rho_r at the start': rho(y0), 'returns to the reversed bounce state': bool(abs(yB[1] + y0[1]) < 1e-8 and abs(yB[2]) < 1e-8)}
out['time_reversal_test'] = {'no reheating': trev(0.0), 'with reheating c_r = 1e-2': trev(1e-2),
                             'statement': 'the term -c v^3 in the field equation and +c v^4 in the fluid equations are odd under t -> -t relative to the reversible terms: '
                                          'radiation energy grows in both time directions; the arrow of time is the sign of c, put in by hand'}
json.dump(out, open('p3_entropy.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
