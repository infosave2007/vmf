#!/usr/bin/env python3
"""P4: turnaround, screening function, sound speed. Own analysis (no builder code).
(1) sound speed at H = 0 from the published cuscuton quadratic action (Boruah, Kim, Rouben, Geshnizjani, arXiv 1802.06818, eqs. cs, z2
    as read in the TeX source), with Hdot = -g P (P = phidot^2/2, g = F'(E) at the turnaround);
(2) sign of the cuscuton velocity mu^2 chidot = (1 - F')(E + P) for an exponentially screened law;
(3) general inequality for any monotone-clock law;
(4) e-folds from today to the density E_s = 1e-3 E_today in my own cycle."""
import json, math, warnings
import numpy as np
import sympy as sp
from scipy.optimize import brentq
warnings.filterwarnings('ignore')
out = {}

# ---------- (1) published c_s^2, specialised to H = 0
K2, H, Hd, Hdd, P, g, q = sp.symbols('K2 H Hd Hdd P g q', real=True)     # K2 = (k/a)^2
A1 = P*(6*H**2 + Hd + P); A2 = 3*P**2*(3*H**2 + Hd + P)
B1 = P*(12*H**2 + 3*Hd + P) + Hd*(2*Hd + H*Hdd/Hd)
B2 = P**2*(15*H**2 - P + Hd) - P*Hd*(12*H**2 - 2*Hd + 3*H*Hdd/Hd)
cs2 = (K2**2*H**2 + K2*B1 + B2)/(K2**2*H**2 + K2*A1 + A2)
cs2_0 = sp.simplify(cs2.subs({H: 0}).subs({Hd: -g*P, K2: 2*q**2*P}))       # (k/a)^2 = q^2 phidot^2 = 2 q^2 P
closed = (2*q**2*(1 - 2*g) - (1 + 2*g))/(3 + 2*q**2)
out['cs2_at_H0_from_published_action'] = str(sp.factor(cs2_0))
out['difference_from_builder_closed_form'] = str(sp.simplify(cs2_0 - closed))
z2den = (K2*H**2 + P*(3*H**2 + P + Hd)).subs({H: 0, Hd: -g*P})
out['kinetic_coefficient_denominator_at_H0'] = str(sp.factor(z2den)) + '  (positive iff g < 1: no ghost at the turnaround when gravity is weakened)'
f = sp.lambdify((q, g), closed)
out['cs2_values_g_1/3'] = {'q->0': f(0.0, 1/3), 'q=1': f(1.0, 1/3), 'q=1.58': f(1.5811, 1/3), 'q=10': f(10.0, 1/3), 'q->inf': 1 - 2/3}
out['q_zero_g_1/3'] = math.sqrt((1 + 2/3)/(2*(1 - 2/3)))
# maximal growth rate omega^2 = -c_s^2 (k/a)^2 = -c_s^2 q^2 phidot^2 over q, for g = 1/3
qq = np.linspace(1e-3, 1.58, 4000); om2 = -f(qq, 1/3)*qq**2
out['max_growth_rate_over_|phidot|_g_1/3'] = float(np.sqrt(om2.max())); out['q_of_max_growth'] = float(qq[om2.argmax()])
out['bounce_check_g_-1 (LQC at E = rho_c)'] = {'q->0': f(0.0, -1.0), 'q=1': f(1.0, -1.0), 'q->inf': 3.0}
for gg in (0.2, 1/3, 0.45, 0.5, 0.6):
    out['cs2_UV_and_IR_g_%.3f' % gg] = [1 - 2*gg, -(1 + 2*gg)/3]

# ---------- (2) exponentially screened law A: F = E (1 - E)/(1 + 2 d0 exp(-E/Es))
E_today = 1e-112/0.685
Es = 1e-3*E_today; d0 = 1.0
def one_minus_dF(x):       # x = E/Es
    # cancellation-free form of 1 - F' = (s + 2E)/(1 + s) - x s (1 - E)/(1 + s)^2
    # (process note: the first version computed 1 - dF directly; 2E = 1e-112 is lost against 1 in double precision and the upper root was wrong)
    E = x*Es; s = 2*d0*math.exp(-x)
    return (s + 2*E)/(1 + s) - x*s*(1 - E)/(1 + s)**2
x1 = brentq(one_minus_dF, 0.5, 3.0); x2 = brentq(one_minus_dF, 100.0, 400.0)
out['law_A'] = dict(F_prime_at_0=1/(1 + 2*d0), chidot_negative_for_E_over_Es_between=[x1, x2], E_today_over_Es=1000.0,
                    deviation_today=2*d0*math.exp(-1000.0), log10_exp_minus_1000=-1000/math.log(10),
                    min_of_one_minus_dF=min(one_minus_dF(x) for x in np.linspace(1.5, 30, 2000)))
# ---------- (3) general inequality. D(E) = E - F(E) must be non-decreasing (1 - F' >= 0 wherever E + P > 0), D(0) = 0.
# If F'(E) <= g_w on [0, E_w] then D(E_w) >= (1 - g_w) E_w and for every E > E_w:
#     relative deviation from the LQC law  delta(E) = (D(E) - E^2)/E >= ((1 - g_w) E_w - E^2)/E.
def bound(Ew_over_today, gw=1/3):
    return (1 - gw)*Ew_over_today - E_today
out['inequality'] = {'statement': 'delta_today >= (1 - g_w) E_w/E_today - E_today for any law with a monotone cuscuton clock',
                     'E_w = 1e-3 E_today, g_w = 1/3': bound(1e-3), 'E_w = 1e-3 E_today, g_w = 0.9 (weak weakening over the whole range)': bound(1e-3, 0.9),
                     'E_w needed for delta_today < 1e-300 (g_w = 1/3), in units of E_today': 1e-300/(1 - 1/3)}
# explicit monotone laws: B_eps: F = E(1-E) - (1-g) eps (1 - exp(-E/eps)); F'(0) = g, 1 - F' = 2E + (1-g) exp(-E/eps) > 0
for eps_rel in (1e-3, 1e-30, 1e-300):
    out['law_B_eps_%g' % eps_rel] = dict(deviation_today=(1 - 1/3)*eps_rel, G_R_at_turnaround=1/3, clock_monotone=True)
# numerical test of the inequality on random monotone-clock laws: D'(E) = (1 - g) w(E/E_w) + 2E with arbitrary 0 <= w <= 1, w = 1 on [0, 1]
rng = np.random.default_rng(1)
worst = 1e9
for trial in range(2000):
    Ew = 1e-3*E_today
    xs = np.linspace(0, 1000, 20001)                    # E/E_w up to today
    w = np.where(xs <= 1, 1.0, rng.random()*np.exp(-(xs - 1)/10**rng.uniform(-2, 2)))
    D = np.concatenate([[0], np.cumsum(0.5*(w[1:] + w[:-1])*np.diff(xs))])*(1 - 1/3)*Ew + (xs*Ew)**2
    delta_today = (D[-1] - (xs[-1]*Ew)**2)/(xs[-1]*Ew)
    worst = min(worst, delta_today)
out['inequality_numerical_min_delta_today_over_2000_random_monotone_laws'] = worst

# ---------- (4) e-folds and time from today to E = 1e-3 E_today in my own cycle, for several plateau slopes
from vhot import Pot, Hot
rows = []
for lam, P in ((0.5, 75.0), (0.75, 75.0), (1.0, 75.0), (1.4, 75.0), (1.0, 97.5)):
    m = Hot(Pot(lam=lam, P=P), c_r=1e-5, c_m=1e-29, rtol=1e-10)
    res = m.run(u_b=1.65, n_bounces=2, traj=True)
    c = res['cycles'][-1]
    ev = res['events']; nb = [e[1] for e in ev if e[0] == 'bounce'][-2]
    tr = res['traj']; N = np.array([s[0] for s in tr])
    j0 = [j for j in range(1, len(N) - 1) if N[j] < N[j - 1] and N[j] <= N[j + 1]][-2] if len([j for j in range(1, len(N) - 1) if N[j] < N[j - 1] and N[j] <= N[j + 1]]) >= 2 else 0
    Nt = nb + c['N_today']; Et = c['E_today']
    xs, Es_, ts = [], [], []
    t = 0.0; prevN = None; prevH = None
    hit = None; tt = None
    for j in range(j0, len(tr)):
        s = tr[j]; K, V, rr, rm, E, ra = m.dens(s[1], s[2], s[3], s[4])
        if s[0] < Nt or E <= 0: 
            continue
        Hh = math.sqrt(max(E*(1 - E), 0)/3)
        if prevN is not None and Hh > 0 and s[0] > prevN:
            t += (s[0] - prevN)*0.5*(1/Hh + 1/prevH)
        if s[0] < prevN if prevN is not None else False:
            break
        prevN, prevH = s[0], Hh
        if hit is None and E < 1e-3*Et:
            hit = s[0] - Nt; tt = t
    H0 = math.sqrt(Et/3)
    rows.append(dict(lam=lam, P=P, N_DE=c['N_DE'], w_today=c['w_today'], N_today_to_turnaround=c['N_today_to_turn'], N_from_today_to_E_s=hit,
                     time_to_E_s_in_Gyr=(tt*H0*14.51 if tt is not None else None)))
    print(rows[-1])
out['when_does_density_reach_x_s'] = rows
json.dump(out, open('v4_screening.json', 'w'), indent=1, default=float)
for k, v in out.items():
    if k != 'when_does_density_reach_x_s': print(k, ':', v)
