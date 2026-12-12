#!/usr/bin/env python3
"""X6: anisotropy through several cycles.
Part A (Bianchi I): rho_sigma = S0 exp(-6N) with back-reaction; cycle-by-cycle bookkeeping (restart at each bounce, N reset).
Part B (Bianchi IX, Misner variables): cuscuton constraint U'(chi) = 3 mu^2 H with H the mean expansion; the LQC clock is applied to
   E = rho_phi + sigma^2 - R3/2 = rho_c sin^2(theta/2),  sigma^2 = 3 (bp'^2 + bm'^2),
   R3 = exp(-2N)/a0^2 * [sum exp(-2 b_i) - (1/2) sum exp(4 b_i)],  b_1,2 = bp +- sqrt(3) bm, b_3 = -2 bp,
   b'' + 3 H b' = (1/12) dR3/db,   dtheta/dt = [phidot^2 + 2 sigma^2 - R3/3]/(2 H_m).
   (Derived from the minisuperspace Lagrangian a^3[-3H^2 + 3(bp'^2+bm'^2) + phidot^2/2 - V + R3/2]; checked below with sympy.)
   This is the cuscuton theory's own Bianchi IX reduction. Agreement with effective anisotropic LQC is not claimed (2609.35222 says it is not established)."""
import json, time
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from glib import Pot, Model, cycle_table, TWO_PI

Hm, rc = 1.0, 12.0
out = {}
SIG_STAR = json.load(open('g2c_scans.json'))['tuned_to_73.4161']['sigma_star']
low = json.load(open('g2d_attractor.json'))['low_Delta_N_family_sigma0.30']
BG = {'tuned_73': (dict(V_DE=0.003, P=12.0, r=0.9, sigma=SIG_STAR, V0=0.6, kappa=20.0), 1.675046268, 4),
      'low_P6.5': (dict(V_DE=0.003, P=6.5, r=0.9, sigma=0.30, V0=0.6, kappa=20.0), low['P=6.5']['phi_b last 6'][-1], 12),
      'low_P6.0': (dict(V_DE=0.003, P=6.0, r=0.9, sigma=0.30, V0=0.6, kappa=20.0), low['P=6.0']['phi_b last 6'][-1], 12)}

# ---------- Part A
A = {}
for name, (par, pb, nc) in BG.items():
    A[name] = {}
    for f in (1e-6, 1e-3, 0.3, 0.9):
        pot = Pot(**par); phi_b = pb; lf = np.log(f); rows = []
        for i in range(nc):
            fb = np.exp(lf)
            m = Model(pot, S0=fb*rc)
            try:
                s = m.run(m.bounce_state(phi_b), 1, rtol=1e-12, atol=1e-14, t_max=1e5)
            except ValueError as e:
                rows.append({'error': str(e)}); break
            if not len(s.t_events[0]):
                rows.append({'error': 'cycle not completed', 'phidot sign changes': int(len(s.t_events[3]))}); break
            ye = s.y_events[0][0]
            # largest shear fraction in the contracting half (between turnaround and the next bounce)
            th = s.y[2]; rs = fb*rc*np.exp(-6*s.y[3]); E = m.E(th)
            con = th > TWO_PI
            rows.append({'cycle': i+1, 'shear fraction at start bounce rho_sigma/rho_c': float(fb), 'log10': float(lf/np.log(10)), 'Delta_N': float(ye[3]),
                         'log10 fraction at next bounce': float((lf - 6*ye[3])/np.log(10)), 'ratio next/this = exp(-6 Delta_N)': float(np.exp(-6*ye[3])),
                         'min Omega_sigma = rho_sigma/rho_total in the cycle': float(np.min((rs/np.maximum(E, 1e-300))[E > 1e-9])),
                         'e-folds of contraction (turnaround to bounce)': float(ye[3] - s.y_events[2][0][3]) if len(s.t_events[2]) else None,
                         'growth of rho_sigma during the contraction exp(6 N_c)': float(np.exp(-6*(ye[3] - s.y_events[2][0][3]))) if len(s.t_events[2]) else None,
                         'phidot sign changes': int(len(s.t_events[3])), 'max_abs_residual': float(np.max(np.abs(m.residual(s.y))))})
            lf -= 6*ye[3]; phi_b = float(np.mod(ye[0], pot.P))
        A[name]['f=%g' % f] = rows
out['A_Bianchi_I'] = A
out['A_statement'] = ('rho_sigma is passive (a^-6). From bounce to bounce the shear fraction is multiplied by exp(-6 Delta N): it ratchets down when Delta N > 0, stays when Delta N = 0. '
                      'The contraction itself is short (below 1 e-fold), so shear grows there by exp(6 N_c) of order 10 to 100; the ekpyrotic well plays almost no role in the smoothing; the plateau does it.')

# ---------- Part B: symbolic check of the Bianchi IX reduction
t = sp.symbols('t'); a = sp.Function('a')(t); bp = sp.Function('bp')(t); bm = sp.Function('bm')(t); ph = sp.Function('ph')(t)
a0 = sp.symbols('a0', positive=True); Vs = sp.Function('V')
b1, b2, b3 = bp + sp.sqrt(3)*bm, bp - sp.sqrt(3)*bm, -2*bp
R3 = (sp.exp(-2*b1) + sp.exp(-2*b2) + sp.exp(-2*b3) - (sp.exp(4*b1) + sp.exp(4*b2) + sp.exp(4*b3))/2)/(a*a0)**2
Hs = sp.diff(a, t)/a
Lg = a**3*(-3*Hs**2 + 3*(sp.diff(bp, t)**2 + sp.diff(bm, t)**2) + sp.diff(ph, t)**2/2 - Vs(ph) + R3/2)
eq_bp = sp.diff(sp.diff(Lg, sp.diff(bp, t)), t) - sp.diff(Lg, bp)
chk = sp.simplify(eq_bp/(6*a**3) - (sp.diff(bp, t, 2) + 3*Hs*sp.diff(bp, t) - sp.diff(R3, bp)/12))
sig2 = 3*(sp.diff(bp, t)**2 + sp.diff(bm, t)**2)
E_s = sp.diff(ph, t)**2/2 + Vs(ph) + sig2 - R3/2
Ed = sp.diff(E_s, t)
subs = {sp.diff(bp, t, 2): -3*Hs*sp.diff(bp, t) + sp.diff(R3, bp)/12, sp.diff(bm, t, 2): -3*Hs*sp.diff(bm, t) + sp.diff(R3, bm)/12,
        sp.diff(ph, t, 2): -3*Hs*sp.diff(ph, t) - sp.diff(Vs(ph), ph)}
chk2 = sp.simplify(Ed.subs(subs) + 3*Hs*(sp.diff(ph, t)**2 + 2*sig2 - R3/3))
iso = sp.simplify(R3.subs({bp: 0, bm: 0}))
out['B_symbolic'] = {'beta+ equation residual': str(chk), 'dE/dt + 3H(phidot^2 + 2 sigma^2 - R3/3)': str(chk2), 'isotropic R3': str(iso)}

def bix(par, phi_b, bp0, bm0, curv_frac, n_cycles, rtol=1e-11, atol=1e-13, t_max=1e5):
    """Start at a bounce with shape (bp0, bm0), zero shear rate, and curvature energy -R3/2 = curv_frac * rho_c."""
    pot = Pot(**par); s3 = np.sqrt(3.0)
    def Rf(bp_, bm_):
        b = (bp_ + s3*bm_, bp_ - s3*bm_, -2*bp_)
        R = sum(np.exp(-2*x) for x in b) - 0.5*sum(np.exp(4*x) for x in b)
        dRp = (-2*np.exp(-2*b[0]) - 2*np.exp(-2*b[1]) + 4*np.exp(-2*b[2])) - 0.5*(4*np.exp(4*b[0]) + 4*np.exp(4*b[1]) - 8*np.exp(4*b[2]))
        dRm = s3*(-2*np.exp(-2*b[0]) + 2*np.exp(-2*b[1])) - 0.5*s3*(4*np.exp(4*b[0]) - 4*np.exp(4*b[1]))
        return R, dRp, dRm
    R0, _, _ = Rf(bp0, bm0)
    ia2 = (-2*curv_frac*rc)/R0 if curv_frac != 0 else 0.0            # 1/a0^2 (must be positive)
    if ia2 < 0:
        return {'error': 'sign of curv_frac incompatible with the shape: R3 has sign %+d' % np.sign(R0)}
    K0 = rc - pot.V(phi_b) - curv_frac*rc
    y0 = [phi_b, np.sqrt(2*K0), bp0, bm0, 0.0, 0.0, np.pi, 0.0]
    def rhs(t_, y):
        ph_, pd_, p_, m_, pv, mv, th_, N_ = y
        H = -Hm*np.sin(th_); e2 = np.exp(-2*N_)*ia2
        R, dRp, dRm = Rf(p_, m_)
        s2 = 3*(pv*pv + mv*mv)
        return [pd_, -3*H*pd_ - pot.Vp(ph_), pv, mv, -3*H*pv + e2*dRp/12, -3*H*mv + e2*dRm/12, (pd_*pd_ + 2*s2 - e2*R/3)/(2*Hm), H]
    e_end = lambda t_, y: y[6] - (np.pi + TWO_PI*n_cycles); e_end.terminal = True
    e_b = lambda t_, y: np.cos(y[6]/2); e_t = lambda t_, y: np.sin(y[6]/2)
    e_bad = lambda t_, y: y[6] - (np.pi - 3.0); e_bad.terminal = True
    s = solve_ivp(rhs, (0, t_max), y0, method='DOP853', rtol=rtol, atol=atol, events=[e_end, e_b, e_t, e_bad])
    ph_, pd_, p_, m_, pv, mv, th_, N_ = s.y
    R = np.array([Rf(x, z)[0] for x, z in zip(p_, m_)])*np.exp(-2*N_)*ia2
    s2 = 3*(pv*pv + mv*mv)
    res = 0.5*pd_**2 + pot.V(ph_) + s2 - R/2 - rc*np.sin(th_/2)**2
    thd = (pd_**2 + 2*s2 - R/3)/(2*Hm)
    rows = []
    for tb_, y in [(0.0, np.array(y0))] + [(t_, y) for t_, y in zip(s.t_events[1], s.y_events[1]) if y[6] > np.pi + 1]:
        Rb = Rf(y[2], y[3])[0]*np.exp(-2*y[7])*ia2
        rows.append({'t': float(tb_), 'N': float(y[7]), 'beta+': float(y[2]), 'beta-': float(y[3]), 'sigma^2/rho_c': float(3*(y[4]**2 + y[5]**2)/rc), 'curvature energy (-R3/2)/rho_c': float(-Rb/2/rc)})
    return {'status': s.message, 'bounces': rows, 'turnarounds': int(len(s.t_events[2])), 'max_abs_residual': float(np.max(np.abs(res))),
            'max sigma^2/rho_total (rho_total > 1e-3)': float(np.max((s2/np.maximum(rc*np.sin(th_/2)**2, 1e-300))[rc*np.sin(th_/2)**2 > 1e-3])),
            'max |beta+|, |beta-|': [float(np.abs(p_).max()), float(np.abs(m_).max())], 'min thetadot': float(thd.min()),
            'theta went backwards (thetadot < 0)': bool((thd < 0).any()), 'final N': float(N_[-1]), 'final theta/2pi': float(th_[-1]/TWO_PI)}
B = {}
for name in ('low_P6.5', 'low_P6.0', 'tuned_73'):
    par, pb, nc = BG[name]
    B[name] = {}
    # curv = (-R3/2)/rho_c at the first bounce: negative for near-isotropic shapes (R3 > 0, closed-like), positive for strongly anisotropic shapes (R3 < 0)
    combos = ((0.0, 0.0, -0.02), (0.3, 0.1, -0.02), (0.3, 0.1, -0.2), (0.3, 0.1, -1e-3), (0.3, 0.1, -1e-4), (0.3, 0.1, -1e-5), (0.3, 0.1, -1e-6), (1.0, 0.3, 0.02), (1.0, 0.3, 0.2), (1.0, 0.3, 1e-4))
    for (bp0, bm0, cf) in combos:
        try:
            B[name]['bp0=%g bm0=%g curv=%g' % (bp0, bm0, cf)] = bix(par, pb, bp0, bm0, cf, 6 if name != 'tuned_73' else 2)
        except Exception as e:
            B[name]['bp0=%g bm0=%g curv=%g' % (bp0, bm0, cf)] = {'error': repr(e)}
out['B_Bianchi_IX'] = B
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out['B_symbolic'], indent=1))
for name, d in A.items():
    for f, rows in d.items():
        print(name, f, [(r.get('cycle'), round(r.get('log10', 0), 2), round(r.get('Delta_N', 0), 4)) if 'cycle' in r else r for r in rows][:5], rows[0].get('growth of rho_sigma during the contraction exp(6 N_c)'))
for name, d in B.items():
    for k, v in d.items():
        if 'bounces' in v:
            print(name, k, v['status'][:20], 'turn', v['turnarounds'], 'res %.1e' % v['max_abs_residual'], 'maxsig %.3g' % v['max sigma^2/rho_total (rho_total > 1e-3)'], 'back', v['theta went backwards (thetadot < 0)'],
                  [(round(b['N'], 3), round(b['beta+'], 3), round(b['beta-'], 3), '%.2e' % b['sigma^2/rho_c'], '%.2e' % b['curvature energy (-R3/2)/rho_c']) for b in v['bounces']][:7])
        else:
            print(name, k, v)
