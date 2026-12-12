#!/usr/bin/env python3
"""P4: turnaround and screening. Reconstructions (the author's function is not available):
  A: F = E(1-E)/(1 + 2 d0 exp(-E/Es))                turnaround at E = 0 (needs V < 0), G_R(0) = 1/(1+2 d0)
  B: F = E(1-E) - (1-g) Es (1 - exp(-E/Es))          turnaround at E = 0, monotone deviation, G_R(0) = g
  C: F = E(1-E)(1 - exp(-(E-Et)/Es)), Et = g Es      the screening itself produces the turnaround at Et > 0, G_R(Et) = g
Checks: sign of chidot = (1 - F')(E+P)/mu^2 at the turnaround and along the cycle; G_F = F/E, G_R = F'; deviation today/CMB/BBN;
c_s^2 at H = 0 from the single-field quadratic action of group D (copied json), closed form rederived; WKB growth through the turnaround.
Units rho_c = 1. Es = x_s * E_today with x_s = 1e-3, E_today from the reference LQC cycle."""
import json, math
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.optimize import brentq
from hotlib import Pot, Hot, LawLQC, LawScreenA, LawScreenB
out = {}
# ---------- 1. closed form of c_s^2 at H = 0
d5 = json.load(open('copy_groupD_d5_quadratic_action.json'))
H, H1, H2, a, k, p, p1 = sp.symbols('H H1 H2 a k p p1', real=True)
loc = dict(H=H, H1=H1, H2=H2, a=a, k=k, p=p, p1=p1)
cs2 = sp.sympify(d5['cs2_general'], locals=loc); Acoef = sp.sympify(d5['A'], locals=loc)
g, q = sp.symbols('g q', positive=True)
at0 = sp.simplify(cs2.subs(H, 0).subs(H1, -g*p**2/2).subs(k, q*a*p))
target = (2*q**2*(1 - 2*g) - (1 + 2*g))/(3 + 2*q**2)
A0 = sp.simplify(Acoef.subs(H, 0).subs(H1, -g*p**2/2).subs(k, q*a*p))
out['closed_form_at_H=0'] = {'c_s^2': str(sp.factor(at0)), 'difference from [2 q^2 (1-2g) - (1+2g)]/(3+2q^2)': str(sp.simplify(at0 - target)),
                             'q': 'k/(a |phidot|)', 'g': 'G_R = F\'(E) at the turnaround (Hdot = -g phidot^2/2)',
                             'UV limit': '1 - 2g  (> 0 iff g < 1/2)', 'IR limit': '-(1+2g)/3  (< 0 for every g > -1/2)',
                             'unstable band': 'q^2 < (1+2g)/(2(1-2g))', 'kinetic coefficient A at H=0': str(sp.factor(A0)), 'ghost-free at H=0': 'A > 0 iff g < 1',
                             'g = 1/3': {'UV': 1/3, 'IR': -5/9, 'band edge q': math.sqrt(2.5)}, 'g = 1 (GR turnaround)': {'UV': -1, 'IR': -1, 'note': 'formula degenerate: chidot = 0, A diverges'},
                             'values at g = 1/3': {('q=%g' % qq): float(target.subs({g: sp.Rational(1, 3), q: qq})) for qq in (0.01, 0.3, 1.0, 1.5811, 3.0, 10.0, 100.0)}}
f_cs2 = sp.lambdify((H, H1, H2, a, k, p, p1), cs2, 'numpy')

# ---------- 2. laws
class LawC:
    def __init__(self, Es, g=1/3):
        self.Es, self.g, self.Et = Es, g, g*Es; self.name = 'screen C: E(1-E)(1-exp(-(E-Et)/Es)), Es=%g, Et=g Es' % Es
    def FdF(self, E):
        y = (E - self.Et)/self.Es
        ey = math.exp(-y) if y < 700 else 0.0
        return E*(1 - E)*(-math.expm1(-y) if y < 700 else 1.0), (1 - 2*E)*(1 - ey) + E*(1 - E)*ey/self.Es
def one_minus_dF(law, E):
    """analytic 1 - F' without cancellation"""
    if isinstance(law, LawScreenA):
        x = E/law.Es; s = 2*law.d0*math.exp(-x) if x < 700 else 0.0
        return (s + 2*E)/(1 + s) - E*(1 - E)*(s/law.Es)/(1 + s)**2
    if isinstance(law, LawScreenB):
        x = E/law.Es; return 2*E + (1 - law.g)*(math.exp(-x) if x < 700 else 0.0)
    if isinstance(law, LawC):
        y = (E - law.Et)/law.Es; ey = math.exp(-y) if y < 700 else 0.0
        return 2*E + (1 - 2*E)*ey - E*(1 - E)*ey/law.Es
    return 2*E
def d2F(law, E):
    h = 1e-4*max(E, getattr(law, 'Es', E))
    return -(one_minus_dF(law, E + h) - one_minus_dF(law, E - h))/(2*h)

# ---------- 3. reference LQC cycle: E_today
pot = Pot()
kw = dict(c_r=1e-6, c_m=1e-30, rtol=1e-11)
m = Hot(pot, **kw); r = m.run(m.bounce_state(1.5), n_bounces=3); ref = r['cycles'][-1]
E_today = ref['E_today']; xs = 1e-3; Es = xs*E_today
SEC = 2.435e18/3.2e16**2*6.582e-25     # one time unit in seconds
YR = 3.156e7
out['reference'] = {'E_today/rho_c': E_today, 'Es = x_s E_today': Es, 'time unit (s)': SEC,
                    'densities/rho_c': {'BBN (T = 1 MeV, g = 10.75)': math.pi**2/30*10.75*(1e-3)**4/3.2e16**4, 'CMB (z = 1100)': E_today*0.315*1101**3*(1 + 1101/3401),
                                        'today': E_today}}
dens = out['reference']['densities/rho_c']

def analyse(law, label, need_window=True):
    o = {'law': law.name}
    # (a) static properties of the law
    Et = getattr(law, 'Et', 0.0)
    o['E at the turnaround'] = Et
    o['G_R at the turnaround = F\''] = law.FdF(Et)[1] if Et > 0 else law.FdF(1e-9*Es)[1]
    o['chidot mu^2/(E+P) at the turnaround = 1 - G_R'] = one_minus_dF(law, Et if Et > 0 else 1e-9*Es)
    grid = np.geomspace(max(Et, 1e-6*Es)*(1 + 1e-12), 0.9, 400000)
    om = np.array([one_minus_dF(law, float(e)) for e in grid])
    neg = om < 0
    if neg.any():
        i0, i1 = int(np.argmax(neg)), int(len(neg) - 1 - np.argmax(neg[::-1]))
        lo = brentq(lambda e: one_minus_dF(law, e), grid[i0-1], grid[i0]); hi = brentq(lambda e: one_minus_dF(law, e), grid[i1], grid[i1+1])
        o['chidot < 0 window'] = {'E/Es from': lo/Es, 'E/Es to': hi/Es, 'E/E_today from': lo/E_today, 'E/E_today to': hi/E_today,
                                  'most negative (1 - F\')': float(om.min()), 'at E/Es': float(grid[int(np.argmin(om))]/Es)}
    else:
        o['chidot < 0 window'] = None; o['min (1 - F\') on E in (E_t, 0.9 rho_c)'] = float(om.min())
    dev = {}
    for nm, E in dens.items():
        F, dF = law.FdF(E)
        dev[nm] = {'1 - G_F (double precision)': 1 - F/E, 'LQC part E/rho_c': E, '1 - G_R = 1 - F\'': one_minus_dF(law, E)}
        x = mp.mpf(E)/mp.mpf(Es)
        if isinstance(law, LawScreenA): dev[nm]['log10 of the screening part of 1 - G_F (mpmath)'] = float(mp.log10(2*law.d0*mp.e**(-x)/(1 + 2*law.d0*mp.e**(-x))))
        if isinstance(law, LawC): dev[nm]['log10 of the screening part of 1 - G_F (mpmath)'] = float(mp.log10(mp.e**(-(x - law.g))))
        if isinstance(law, LawScreenB): dev[nm]['log10 of the screening part of 1 - G_F (mpmath)'] = float(mp.log10((1 - law.g)*mp.mpf(Es)/mp.mpf(E)*(1 - mp.e**(-x))))
    o['deviation from GR'] = dev
    # (b) the cycle with this law
    mm = Hot(pot, law=law, **kw)
    rr = mm.run(mm.bounce_state(1.5), n_bounces=3)
    if not rr['cycles']:
        o['cycle'] = {'status': rr['status'], 'final': rr['final']}; out[label] = o; return
    cy = rr['cycles'][-1]
    o['cycle'] = {kk: cy.get(kk) for kk in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'z_eq', 'u_turn', 'E_turn', 'G_R_turn', 'turn_err', 'bounce_err_next', 'N_today_to_turn')}
    o['cycle']['Delta_N_all'] = [c['Delta_N'] for c in rr['cycles']]
    # (c) fine pass through one cycle: chidot sign in time, G_eff along the cycle, c_s^2 near the turnaround
    m2 = Hot(pot, law=law, c_r=1e-6, c_m=1e-30, rtol=1e-11, max_step=0.01)
    r2 = m2.run(m2.bounce_state(cy['u_b_next'], cy['rho_r_b_next'], cy['rho_m_b_next']), n_bounces=1, traj=True)
    tr = r2['traj']
    tau = np.array([s[0] for s in tr]); N = np.array([s[1] for s in tr]); Y = np.array([s[2] for s in tr]); Hh = np.array([s[4] for s in tr])
    E = np.array([s[5] for s in tr]); K = np.array([s[6] for s in tr]); V = np.array([s[7] for s in tr]); rr_ = np.array([s[8] for s in tr]); rm_ = np.array([s[9] for s in tr])
    sig = np.sqrt((K + np.abs(V) + rr_ + rm_)/3); dt = np.diff(tau)/(0.5*(sig[1:] + sig[:-1])); t = np.concatenate([[0], np.cumsum(dt)])
    om_t = np.array([one_minus_dF(law, float(e)) for e in E])
    ev = {e[0]: e for e in r2['events'] if e[0] in ('today', 'turnaround')}
    it = int(np.argmin(np.abs(tau - ev['turnaround'][1]))); N_t = ev['turnaround'][2]; t_t = t[it]
    i_today = int(np.argmin(np.abs(tau - ev['today'][1])))
    o['timing'] = {'e-folds from today to the turnaround': float(N_t - N[i_today]), 'time from today to the turnaround (Gyr)': float((t_t - t[i_today])*SEC/YR/1e9),
                   'H0^-1 of the model (Gyr)': float(1/math.sqrt(E_today/3)*SEC/YR/1e9)}
    exp_side = np.arange(len(E)) <= it
    for thr_name, thr in (('E = 100 Es', 100*Es), ('E = 10 Es', 10*Es), ('E = Es', Es)):
        idx = np.where(exp_side & (np.arange(len(E)) > i_today) & (E < thr))[0]
        if len(idx):
            o['timing']['e-folds from today until %s' % thr_name] = float(N[idx[0]] - N[i_today]); o['timing']['Gyr from today until %s' % thr_name] = float((t[idx[0]] - t[i_today])*SEC/YR/1e9)
    negt = om_t < 0
    if negt.any():
        seg = np.where(negt)[0]
        o['chidot < 0 along the cycle'] = {'fraction of samples': float(negt.mean()), 'first: e-folds after today (expansion side)': float(N[seg[0]] - N[i_today]),
                                           'first: Gyr after today': float((t[seg[0]] - t[i_today])*SEC/YR/1e9),
                                           'last on the expansion side: e-folds before the turnaround': float(N_t - N[seg[seg <= it][-1]]) if (seg <= it).any() else None,
                                           'also on the contraction side': bool((seg > it).any()), 'sign changes of chidot per cycle': int(np.sum(np.diff(np.sign(om_t)) != 0))}
    else:
        o['chidot < 0 along the cycle'] = None
    GF = np.where(E > 0, np.array([law.FdF(float(e))[0] for e in E])/np.where(E > 0, E, 1), np.nan)
    o['G_eff along the cycle'] = {'G_F = F/E at today': float(GF[i_today]), 'G_R at today': float(1 - om_t[i_today]),
                                  'max G_R over the cycle': float((1 - om_t).max()), 'min G_R (bounce)': float((1 - om_t).min()),
                                  'G_F one e-fold before the turnaround': float(GF[np.where(exp_side & (N > N_t - 1))[0][0]]),
                                  'G_R one e-fold before the turnaround': float(1 - om_t[np.where(exp_side & (N > N_t - 1))[0][0]])}
    # ghost check for long waves: kinetic coefficient A_IR = 3 a^3 p^2/(6H^2 + 2Hdot + p^2), denominator = 6H^2 + (1 - F') p^2 (single field)
    vv = Y[:, 1]; den = 6*Hh**2 + om_t*vv*vv
    late = (rr_ + rm_) < 1e-3*K                      # where the single-field formula applies
    o['ghost check (long waves, field-dominated part of the cycle)'] = {'min of [6H^2 + (1-F\') phidot^2]/phidot^2': float((den[late]/(vv[late]**2)).min()),
                                                                        'A_IR > 0 everywhere there': bool((den[late] > 0).all()), 'samples': int(late.sum())}
    # c_s^2 in a window around the turnaround (single-field formula; rho_r, rho_m are 1e-25 of the field energy there)
    v = Y[:, 1]
    Vp = np.array([pot.VVp(float(ph))[1] for ph in Y[:, 0]])
    dF = 1 - om_t; F2 = np.array([d2F(law, float(e)) for e in E])
    vd = -3*Hh*v - Vp
    Hd = -0.5*v*v*dF
    Hdd = -v*vd*dF - 0.5*v*v*F2*(-3*Hh*v*v)
    vt = abs(v[it]); aa = np.exp(N - N_t)
    win = np.abs(t - t_t) < 6.0/vt                      # +- 6 time units of 1/|phidot_turn|
    o['turnaround state'] = {'|phidot|': float(vt), 'H_today/|phidot_turn|': float(math.sqrt(E_today/3)/vt), 'rho_m/K at the turnaround': float(rm_[it]/K[it]),
                             'window: e-folds covered': [float(N[win][0] - N_t), float(N[win][-1] - N_t)], 'samples in the window': int(win.sum())}
    modes = {}
    for qv in (0.01, 0.3, 1.0, 1.5, 2.0, 3.0, 10.0, 100.0):
        kk = qv*vt
        with np.errstate(all='ignore'):
            # rescaled to units of |phidot_turn| (first version evaluated p^7 ~ 1e-406 in raw units: underflow, wrong numbers; fixed, recorded)
            c2 = f_cs2(Hh[win]/vt, Hd[win]/vt**2, Hdd[win]/vt**3, aa[win], qv, v[win]/vt, vd[win]/vt**2)
        ok = np.isfinite(c2); tw = t[win][ok]; c2 = c2[ok]; aw = aa[win][ok]
        j0 = int(np.argmin(np.abs(tw - t_t)))
        integrand = np.where(c2 < 0, np.sqrt(np.abs(c2))*kk/aw, 0.0)
        Ew = float(np.trapezoid(integrand, tw))
        gT = float(dF[it])
        modes['q=%g' % qv] = {'c_s^2 at H = 0 (numeric, general formula)': float(c2[j0]), 'closed form': float((2*qv**2*(1 - 2*gT) - (1 + 2*gT))/(3 + 2*qv**2)),
                              'min c_s^2 in the window': float(c2.min()), 'time with c_s^2 < 0 in units 1/|phidot_turn|': float(np.sum(np.diff(tw)[(c2 < 0)[:-1]])*vt),
                              'WKB growth factor through the window': float(math.exp(min(Ew, 700)))}
    o['c_s^2 around the turnaround'] = modes
    out[label] = o
    print(label, json.dumps({kk: o[kk] for kk in o if kk not in ('deviation from GR',)}, default=float)[:2500], flush=True)
    json.dump(out, open('p4_screening.json', 'w'), indent=1, default=float)

analyse(LawLQC(), 'LQC law, no screening (turnaround at E = 0 by V < 0)')
analyse(LawScreenA(Es, 1.0), 'A: exponential screening, turnaround at E = 0, delta0 = 1')
analyse(LawScreenB(Es, 1/3), 'B: monotone deviation, turnaround at E = 0, g = 1/3')
analyse(LawC(Es, 1/3), 'C: screening produces the turnaround at Et = Es/3 > 0')
for d0 in (0.25, 0.5, 2.0):
    law = LawScreenA(Es, d0)
    gT = 1/(1 + 2*d0)
    out['A, delta0 = %g' % d0] = {'G_R at the turnaround': gT, 'UV c_s^2 = 1 - 2g': 1 - 2*gT, 'IR c_s^2 = -(1+2g)/3': -(1 + 2*gT)/3,
                                  'unstable band edge q': math.sqrt((1 + 2*gT)/(2*(1 - 2*gT))) if gT < 0.5 else 'all q'}
# theorem and the bound for a monotone clock
out['theorem (verify_G, restated)'] = {
 'statement': 'mu^2 chidot = (1 - F\'(E)) (E+P). With d(E) = E - F(E): chidot > 0 everywhere iff d is increasing. A turnaround at E_t >= 0 with G_R < 1 has d\'(E_t) > 0 and d(E_t) = E_t. '
              'If the deviation is switched off exponentially (d -> E^2/rho_c only) then d must decrease somewhere above E_t: chidot < 0 there. '
              'If chidot > 0 is kept, then d(E) >= d(E_s) for E > E_s, i.e. 1 - G_F(E) >= d(E_s)/E: a deviation of order x_s today, equivalent to a negative constant in the Friedmann equation.',
 'law B: 1 - G_F today': (1 - 1/3)*Es/E_today, 'law B: equivalent shift of the dark-energy density, in units of E_today': -(1 - 1/3)*xs,
 'exp(-1/x_s) for x_s = 1e-3': '10^%.1f' % (-1000/math.log(10)), 'x_s below which exp(-1/x_s) < 1e-300': 1/(300*math.log(10)),
 'free inputs added': 'one function of E (its shape) and two numbers (x_s, delta0); nothing fixes them: any x_s < 1.4e-3 gives < 1e-300 today, any delta0 > 1/2 gives G < 1/2'}
json.dump(out, open('p4_screening.json', 'w'), indent=1, default=float)
