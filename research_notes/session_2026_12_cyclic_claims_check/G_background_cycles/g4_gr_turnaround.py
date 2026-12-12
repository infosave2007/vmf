#!/usr/bin/env python3
"""X4: GR recovery, the cuscuton at the turnaround, energy conditions, and a 'screened turnaround' variant.
Part A: symbolic identities (general cuscuton with potential U(chi), mu = 1, M_Pl = 1; formulas of D1 in D_cuscuton_bounce).
Part B: numbers on the tuned LQC cycle (attempt 2).
Part C: variant with a screening function q(theta): dtheta/dt = S/(2 H_m q), E'(theta) = 6 H_m^2 sin(theta) q(theta)."""
import json
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from glib import Pot, Model, cycle_table, TWO_PI

out = {}
# ---------- Part A
S, U2, mu = sp.symbols('S Upp mu', real=True)
den = 3*mu**4 - 2*U2
Hdot = U2*S/den
chidot = 3*mu**2*S/den
r = sp.symbols('r', real=True)                     # r = 2 U''/(3 mu^4), the symbol used in the earlier report (D2)
A = {}
A['Raychaudhuri identity 2 Hdot + S - mu^2 chidot'] = str(sp.simplify(2*Hdot + S - mu**2*chidot))
GR = sp.simplify((-2*Hdot/S).subs(U2, r*3*mu**4/2))
A['G_R = -2 Hdot/(rho+p) as a function of r = 2U\'\'/(3 mu^4)'] = str(GR)
A['G_R at r = -1/3'] = str(GR.subs(r, sp.Rational(-1, 3)))
A['mu^2 chidot/(rho+p) at r = -1/3'] = str(sp.simplify((mu**2*chidot/S).subs(U2, r*3*mu**4/2)).subs(r, sp.Rational(-1, 3)))
A['r needed for |1 - G_R| = 1e-12'] = str(sp.solve(sp.Eq(GR, 1 - sp.Rational(1, 10**12)), r))
th = sp.symbols('theta', real=True); Hm = sp.symbols('H_m', positive=True)
x = sp.sin(th/2)**2
H = -Hm*sp.sin(th); rho = 12*Hm**2*x
dchi = 2*Hm*(1 - sp.cos(th))                        # dchi/dtheta, mu = 1
thdot = S/(2*Hm)
Upp_lqc = sp.simplify(3*sp.diff(H, th)/dchi)
A['LQC: chidot/(rho+p)'] = str(sp.simplify(dchi*thdot/S)) + ' = 2 rho/rho_c'
A['LQC: U\'\'(theta)'] = str(Upp_lqc)
A['LQC: r(theta) = 2U\'\'/3'] = str(sp.simplify(2*Upp_lqc/3)) + ' ; tends to -infinity at theta = 2 pi n (rho = 0)'
A['LQC: G_R = cos(theta) = 1 - 2 rho/rho_c'] = str(sp.simplify(-2*sp.diff(H, th)*thdot/S))
A['LQC: G_F = 3H^2/rho'] = str(sp.simplify(3*H**2/rho)) + ' = 1 - rho/rho_c'
e = sp.symbols('epsilon', positive=True)
chi_ser = sp.series(sp.integrate(dchi, (th, 0, e)), e, 0, 6)
U_ser = sp.series((-12*Hm**2*sp.sin(e/2)**4), e, 0, 6)
A['LQC near the turnaround: chi - chi_n'] = str(chi_ser); A['LQC near the turnaround: U'] = str(U_ser)
A['LQC: U as a function of chi near the turnaround'] = 'U ~ -(3/4) H_m^2 eps^4, chi - chi_n ~ H_m eps^3/3, so U ~ -c |chi - chi_n|^(4/3): U\'\' diverges to -infinity, chidot = 0, X = 0: the non-analytic point of sqrt(X)'
A['dichotomy'] = ('At any turnaround (H = 0, Hdot < 0) with matter rho + p > 0: 2 Hdot = -(rho + p) + mu^2 chidot. Either chidot = 0 there (GR turnaround, U\'\' = -infinity, X = 0) '
                  'or chidot > 0 and the Raychaudhuri coupling is G_R = 1 - mu^2 chidot/(rho+p) < 1 (screened). "min Psidot > 0" and "Einstein at the lowest density" cannot both hold at the turnaround.')
out['A_symbolic'] = A

# ---------- Part B
SIG_STAR = json.load(open('g2c_scans.json'))['tuned_to_73.4161']['sigma_star']
TUNED = dict(V_DE=0.003, P=12.0, r=0.9, sigma=SIG_STAR, V0=0.6, kappa=20.0)
m = Model(Pot(**TUNED)); pot = m.pot
s = m.run(m.bounce_state(1.675046268), 4, rtol=1e-12, atol=1e-14, dense=True)
rows = cycle_table(m, s)
ph, pd, thn, N, rr = s.y
xx = np.sin(thn/2)**2
chid_steps = 2*xx*pd*pd
B = {'cycles': len(rows), 'Delta_N': [r_['Delta_N'] for r_ in rows], 'max_abs_residual': float(np.max(np.abs(m.residual(s.y))))}
B['min phidot on solver steps'] = float(pd.min())
B['min chidot on solver steps (what a printed "min Psidot" would show)'] = float(chid_steps.min())
B['chidot at the 4 turnaround events (exact formula 2 x phidot^2)'] = [float(2*np.sin(y[2]/2)**2*y[1]**2) for y in s.y_events[2]]
tt = s.t_events[2][1]
dts = np.array([-1.0, -0.1, -0.01, -0.001, 0.001, 0.01, 0.1, 1.0])
Yt = s.sol(tt + dts)
B['chidot near turnaround: dt, chidot, chidot/dt^2'] = [[float(a), float(2*np.sin(y2/2)**2*y1**2), float(2*np.sin(y2/2)**2*y1**2/a**2)] for a, y1, y2 in zip(dts, Yt[1], Yt[2])]
# plateau numbers
tg = np.linspace(rows[0]['t_bounce'], rows[1]['t_bounce'], 400001); Y = s.sol(tg)
xg = np.sin(Y[2]/2)**2; Kg = 0.5*Y[1]**2; Vg = pot.V(Y[0]); Hg = m.H(Y[2])
plat = (Kg < Vg) & (Vg > 0)
B['plateau: rho/rho_c at start, middle, end'] = [float(xg[plat][0]), float(xg[plat][len(xg[plat])//2]), float(xg[plat][-1])]
B['plateau: 1 - G_F = rho/rho_c (same three points)'] = B['plateau: rho/rho_c at start, middle, end']
B['plateau: 1 - G_R = 2 rho/rho_c'] = [2*v for v in B['plateau: rho/rho_c at start, middle, end']]
i4 = np.where((xg[:-1] > 1e-4) & (xg[1:] <= 1e-4))[0]
B['where rho/rho_c crosses 1e-4 on the expanding side: N since bounce, G_F, G_R'] = [[float(Y[3][i]-Y[3][0]), float(1-xg[i]), float(np.cos(Y[2][i]))] for i in i4]
B['U\'\' on the plateau (middle)'] = float(-1.5*np.cos(Y[2][plat][len(xg[plat])//2])/(1-np.cos(Y[2][plat][len(xg[plat])//2])))
B['digits of agreement with GR on the plateau'] = float(-np.log10(xg[plat][len(xg[plat])//2]))
# energy conditions along the cycle
Hd = -m.Hm*np.cos(Y[2])*Y[1]**2/(2*m.Hm)
acc = Hd + Hg*Hg
B['energy_conditions'] = {
 'matter NEC (rho+p = phidot^2 >= 0)': 'holds everywhere, min phidot^2 = %.3e' % float((Y[1]**2).min()),
 'effective NEC (-2 Hdot >= 0)': 'violated only where cos(theta) < 0, i.e. rho > rho_c/2: fraction of cycle time %.2e, e-folds %.3f' % (float(np.mean(Hd > 0)), float(np.sum(np.abs(np.diff(Y[3]))[(Hd > 0)[:-1]]))),
 'effective SEC (addot <= 0)': 'violated on the plateau (dark energy) and near the bounce: fraction of cycle time %.4f' % float(np.mean(acc > 0)),
 'at the turnaround': 'Hdot = -phidot^2/2 < 0, addot < 0: neither NEC nor SEC is violated; what is needed is rho_total = 0, i.e. negative potential energy (matter WEC violated: V = %.4f at the turnaround)' % float(pot.V(s.y_events[2][1][0])),
 'at the bounce': 'Hdot = +phidot^2/2 > 0: effective NEC violated (flat space); matter NEC holds; the violation is carried by the cuscuton: rho_chi + p_chi = -chidot = -2 (rho+p) at rho = rho_c'}
B['plateau value'] = 'V_DE is an input (third free number of V); rho_DE/rho_c = 1/4000 was set by hand; the model does not select it'
out['B_tuned_cycle'] = B

# ---------- Part C: screened turnaround variant
def run_screened(mexp, amp, n_cycles, phi_b=1.675, par=TUNED, rtol=1e-12, atol=1e-14):
    """q(theta) = 1 + amp u^mexp, u = cos^2(theta/2). E(theta) = rho_c [(1-u) + amp (1 - u^(mexp+1))/(mexp+1)], E = 0 at the turnaround.
    G_R = cos(theta)/q -> 1/(1+amp) at the turnaround; chidot = S (1 - cos(theta)/q)."""
    p = Pot(**par); Hm_ = 1.0; rc_ = 12.0
    q = lambda th_: 1 + amp*np.cos(th_/2)**(2*mexp)
    E = lambda th_: rc_*((1 - np.cos(th_/2)**2) + amp*(1 - np.cos(th_/2)**(2*(mexp+1)))/(mexp+1))
    K0 = E(np.pi) - p.V(phi_b)
    y0 = [phi_b, np.sqrt(2*K0), np.pi, 0.0]
    def rhs(t, y):
        ph_, pd_, th_, N_ = y
        Hh = -Hm_*np.sin(th_)
        return [pd_, -3*Hh*pd_ - p.Vp(ph_), pd_*pd_/(2*Hm_*q(th_)), Hh]
    e_end = lambda t, y: y[2] - (np.pi + TWO_PI*n_cycles); e_end.terminal = True
    e_b = lambda t, y: np.cos(y[2]/2); e_t = lambda t, y: np.sin(y[2]/2); e_p = lambda t, y: y[1]
    sol = solve_ivp(rhs, (0, 4e5), y0, method='DOP853', rtol=rtol, atol=atol, events=[e_end, e_b, e_t, e_p], max_step=50.0)
    ph_, pd_, th_, N_ = sol.y
    res = 0.5*pd_**2 + p.V(ph_) - E(th_)
    chid = pd_**2*(1 - np.cos(th_)/q(th_))
    Nb = [0.0] + [y[3] for y in sol.y_events[1] if y[2] > np.pi + 1]
    turn = sol.y_events[2]
    xs = E(th_)/rc_
    GFv = (rc_/3*np.sin(th_)**2/4*4/ (E(th_) + 1e-300))  # 3H^2/rho = 3 H_m^2 sin^2 / E
    GF = 3*Hm_**2*np.sin(th_)**2/np.maximum(E(th_), 1e-300)
    GRv = np.cos(th_)/q(th_)
    sel = (th_ > np.pi) & (np.mod(th_, TWO_PI) > np.pi)
    def at_x(x0):
        i = np.argmin(np.abs(np.log(np.maximum(xs, 1e-300)) - np.log(x0)) + 1e3*(~sel))
        return {'rho/rho_c': float(xs[i]), '1 - G_F': float(1 - GF[i]), '1 - G_R': float(1 - GRv[i])}
    return {'mexp': mexp, 'amp': amp, 'bounces': len(sol.t_events[1]), 'turnarounds': len(turn), 'phidot sign changes': len(sol.t_events[3]),
            'Delta_N per cycle': np.diff(Nb).tolist(), 'max_abs_residual': float(np.max(np.abs(res))),
            'min chidot on solver steps': float(chid.min()), 'chidot/(rho+p) at turnarounds': [float(1 - np.cos(y[2])/q(y[2])) for y in turn],
            'G_R at turnarounds': [float(np.cos(y[2])/q(y[2])) for y in turn], 'rho_total at turnarounds': [float(E(y[2])) for y in turn],
            'V at turnarounds': [float(p.V(y[0])) for y in turn],
            'coupling at rho/rho_c = 1e-4': at_x(1e-4), 'coupling at rho/rho_c = 2.5e-4': at_x(2.5e-4), 'coupling at rho/rho_c = 1e-5': at_x(1e-5), 'coupling at rho/rho_c = 1e-6': at_x(1e-6)}
C = {'definition': 'q(theta) = 1 + 3 cos^(2m)(theta/2): G_R = 1/4 at the turnaround (same as r = -1/3), q -> 1 at density x >> 1/m',
     'm=3e5 (screening only below x ~ 1e-5)': run_screened(3e5, 3.0, 4),
     'm=2e3 (screening below x ~ 1e-3: reaches the plateau)': run_screened(2e3, 3.0, 4),
     'reference m irrelevant, amp=0 (LQC)': run_screened(10, 0.0, 4)}
C['statement'] = ('A turnaround with chidot > 0 exists by construction and still needs rho_total = 0 (V < 0) unless a constant is added to E. '
                  'It costs one more free function q(theta) with at least two numbers (amplitude, window). To keep 12 digits of GR at x = 1e-4 the window exponent must be m >= 2.9e5, '
                  'so gravity is switched from G to G/4 inside a density window more than four orders below rho_c. GR then fails at the lowest densities of the cycle by a factor 4.')
out['C_screened_variant'] = C
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
