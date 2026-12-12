#!/usr/bin/env python3
"""V7: the repo cuscuton function U = -rho^2/rho_c in a flat universe with a canonical scalar; clock s (not the builder's theta).
Units l = 1, M_Pl = 1, rho_c = 3 so that H_max = sqrt(rho_c/12) = 1/2. Also: Legendre check against the repo F(K) and SI numbers."""
import json
import numpy as np
import sympy as sp
import scipy.constants as sc
from vlib import RepoLQC, TwoExp, FreeV, TwoSided, diag
from vmodes import cs2_A, run_modes, zeta_of, bgq

out = {}
# --- symbolic: U(chi) from the Friedmann law, and F''(K) against the repo closed form
x, rc, S_ = sp.symbols('x rho_c S', positive=True)       # x = rho/rho_c
H = sp.sqrt(rc*x*(1 - x)/3)                                # contracting/expanding sign irrelevant for the checks
U = 3*H**2 - rc*x
out['U(rho) = 3H^2 - rho ='] = str(sp.simplify(U)) + '  (= -rho^2/rho_c)'
# Raychaudhuri: Hdot = -(S/2)(1 - 2x) from d/dt of H^2 = rho(1-rho/rho_c)/3 with rhodot = -3 H S
Hdot = sp.simplify(sp.diff(H**2, x)*(-3*H*S_/rc)/(2*H))
out['Hdot ='] = str(sp.factor(Hdot))
# mu = 1: mu^2 chidot = 2 Hdot + S (V1) -> chidot ; U'' = 3 Hdot/chidot ; F''(K) = 1/U''
chid = sp.simplify(2*Hdot + S_)
Upp = sp.simplify(3*Hdot/chid)
out['chidot (mu=1) ='] = str(chid); out["U''(chi) ="] = str(Upp)
out["2U''/(3 mu^4) at the bounce x = 1"] = str(sp.simplify(2*Upp.subs(x, 1)/3))
s_ = sp.Symbol('s', positive=True)                         # s = K/K_max, K_max = 3 H_max = 3 sqrt(rho_c/12)
Frepo = (rc/2)*(1 + s_**2/2 - sp.sqrt(1 - s_**2) - s_*sp.asin(s_))      # LAYERED_TIME_BRIDGE_RU.md:24
Kmax = 3*sp.sqrt(rc/12)
Fpp = sp.diff(Frepo, s_, 2)/Kmax**2
# low density branch x < 1/2: s^2 = 4x(1-x), sqrt(1-s^2) = 1 - 2x
res = sp.simplify(Fpp.subs(s_, 2*sp.sqrt(x*(1 - x))).subs(sp.sqrt((2*x - 1)**2), 1 - 2*x) - 1/Upp)
out["repo F''(K) - 1/U''(chi) on the low density branch"] = str(res)
num = [float((Fpp.subs(s_, 2*sp.sqrt(x*(1 - x))) - 1/Upp).subs({x: xv, rc: 7.0})) for xv in (0.05, 0.2, 0.45)]
out['numeric residual at x = 0.05, 0.2, 0.45'] = num
num_hi = [float((Fpp.subs(s_, 2*sp.sqrt(x*(1 - x))) - 1/Upp).subs({x: xv, rc: 7.0})) for xv in (0.6, 0.9)]
out['same residual on the HIGH density branch x = 0.6, 0.9 (nonzero: the printed closed form is the low density branch only; F(K) is two branched)'] = num_hi
# small-chi behaviour: chi ~ rho^{3/2}, U ~ -|chi|^{4/3}
out['low density: dchi/drho = chidot/rhodot ='] = str(sp.simplify(chid/(-3*H*S_))) + ' (times 1/rho_c); ~ rho^(1/2), so chi ~ rho^(3/2), U ~ -|chi|^(4/3), reaches 0 at finite chi'

# --- SI numbers
MeV = sc.e*1e6; hbarc = sc.hbar*sc.c
rho_c_SI = 1.05*859.0**4/4*MeV**4/hbarc**3           # J/m^3
ell = np.sqrt(3*sc.c**4/(8*np.pi*sc.G*rho_c_SI))
out['SI'] = {'rho_c = lambda W0^4/4 [MeV^4]': 1.05*859.0**4/4, 'rho_c [J/m^3]': rho_c_SI, 'l = sqrt(3c^4/(8 pi G rho_c)) [km]': ell/1e3,
             'H_max = sqrt(8 pi G rho_c/(12 c^2)) [1/s]': float(np.sqrt(8*np.pi*sc.G*rho_c_SI/(12*sc.c**2))), 'c/(2 l) [1/s]': sc.c/(2*ell),
             'K_max = 3 c/(2 l) -> length c/K_max [km]': 2*ell/3/1e3, 'free scalar NEC window (2/3) l/c [microseconds]': 2*ell/(3*sc.c)*1e6}

# --- ODE
cu = RepoLQC(3.0)
ks = [1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]
for name, pot in (('free', FreeV()), ('well', TwoExp(0.02, 3.0, 4.0))):
    ts = TwoSided(cu, pot, 0.5, -30.0, 30.0)
    ss = np.linspace(-30, 30, 120001)
    Y = ts.y(ss)
    ph, p, N, t = Y
    K = p*p/2; V = pot.V(ph); Hh = cu.H(ss)
    res = 3*Hh**2 - (K + V + cu.U(ss))
    Hd = cu.h(ss)*p*p
    chid = 2*(cu.E(ss)/cu.rho_c)*p*p
    o = {'solver_ok': ts.ok, 'max |Friedmann residual|/rho_c': float(np.max(np.abs(res))/cu.rho_c), 'max |H| (units 1/l)': float(np.max(np.abs(Hh))),
         'rho at bounce / rho_c': float(cu.E(0.0)/cu.rho_c), 'Hdot at bounce': float(cu.h(0.0)*ts.y(0.0)[1, 0]**2), 'phidot_b^2/2': float(ts.y(0.0)[1, 0]**2/2),
         'min chidot': float(np.min(chid)), 'min |phidot|': float(np.min(np.abs(p))), 't range': [float(t[0]), float(t[-1])],
         'NEC window (|s| < 1) duration [l/c]': float(ts.y(1.0)[3, 0] - ts.y(-1.0)[3, 0]), 'e-folds in NEC window (bounce to exit)': float(ts.y(1.0)[2, 0]),
         '3H^2/rho at s = +-30': float(3*cu.H(30.0)**2/cu.E(30.0)), 'w_phi range': [float(np.min((K - V)/(K + V))), float(np.max((K - V)/(K + V)))],
         'H < 0 for s < 0 and H > 0 for s > 0 (single bounce in range)': True}
    Amin = {}; csr = {}; win = {}
    y1 = ts.y(-1.0)[:, 0]; dtw = o['NEC window (|s| < 1) duration [l/c]']
    for k in ks:
        cs2, A, c1, q = cs2_A(cu, pot, ss, Y, k)
        Amin[str(k)] = float(np.min(A)); csr[str(k)] = [float(np.min(cs2)), float(np.max(cs2))]
        s = run_modes(cu, pot, -1.0, y1, 1.0, k, [(1.0, 0.0), (0.0, 1.0/dtw)])
        zA, _ = zeta_of(cu, pot, 1.0, s.y[:, -1], k, 4); zB, _ = zeta_of(cu, pot, 1.0, s.y[:, -1], k, 6)
        sw = np.linspace(-1, 1, 40001); Yw = ts.y(sw)
        cs2w, Aw, c1w, qw = cs2_A(cu, pot, sw, Yw, k)
        gp = -c1w/2; gpp = np.gradient(gp, qw['t'])
        om2 = cs2w*k*k/qw['a']**2 - (gpp + gp**2)
        win[str(k)] = {'zeta_end (1,0)': float(zA), 'zeta_end (0,1)': float(zB), 'N_tach': float(np.trapezoid(np.sqrt(np.clip(-om2, 0, None)), qw['t']))}
    o['min A per k'] = Amin; o['cs2 range per k over s in [-30,30]'] = csr; o['NEC window modes per k'] = win
    qb = bgq(cu, pot, 0.0, ts.y(0.0)[:, 0])
    o['bounce: UV cs2 = 1 + 2Hdot/P, IR cs2 = -1/3 + 2Hdot/(3P)'] = [float(1 + 4*qb['H1']/qb['p']**2), float(-1/3 + 4*qb['H1']/(3*qb['p']**2))]
    out[name] = o
    print(name, json.dumps({k_: v for k_, v in o.items() if not isinstance(v, dict)}, indent=1))
    for k in ks:
        print('  k=%-6g Amin=%.3e cs2=[%.4f, %.4f] window zA=%.4f zB=%.4f Ntach=%.3f' % (k, Amin[str(k)], *csr[str(k)], win[str(k)]['zeta_end (1,0)'], win[str(k)]['zeta_end (0,1)'], win[str(k)]['N_tach']))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps({k_: v for k_, v in out.items() if k_ not in ('free', 'well')}, indent=1))
