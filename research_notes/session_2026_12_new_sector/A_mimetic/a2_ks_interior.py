"""Candidate A, step 2: Kantowski-Sachs black-hole interior with the mimetic limiting-curvature sector.

ds^2 = -dT^2 + a(T)^2 dr^2 + b(T)^2 dOmega^2, phi = T (mimetic, E = 0 congruence), 8 pi G = c = 1, lengths in km.
Mimetic stress in comoving frame: rho_f = th F' - F, p_f = F - th F' - F'' th_dot (isotropic), th = a'/a + 2 b'/b,
F(th) with th = K sin psi, plus mimetic dust C/(a b^2) (set C = 0, monitored).
"""
import json
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

T = sp.symbols('T')
A = sp.Function('a')(T)
Bf = sp.Function('b')(T)
r, th, ph = sp.symbols('r theta varphi')
coords = [T, r, th, ph]
g = sp.diag(-1, A**2, Bf**2, Bf**2 * sp.sin(th)**2)
ginv = g.inv()
dim = 4
Gam = [[[sp.simplify(sum(ginv[i, l] * (sp.diff(g[l, j], coords[k]) + sp.diff(g[l, k], coords[j]) - sp.diff(g[j, k], coords[l]))
                         for l in range(dim)) / 2) for k in range(dim)] for j in range(dim)] for i in range(dim)]


def Riem(i, j, k, l):  # R^i_{jkl}
    e = sp.diff(Gam[i][j][l], coords[k]) - sp.diff(Gam[i][j][k], coords[l])
    e += sum(Gam[i][k][m] * Gam[m][j][l] - Gam[i][l][m] * Gam[m][j][k] for m in range(dim))
    return sp.simplify(e)

R4 = [[[[Riem(i, j, k, l) for l in range(dim)] for k in range(dim)] for j in range(dim)] for i in range(dim)]
Ric = sp.Matrix(dim, dim, lambda j, l: sp.simplify(sum(R4[i][j][i][l] for i in range(dim))))
Rs = sp.simplify(sum(ginv[i, j] * Ric[i, j] for i in range(dim) for j in range(dim)))
Gmix = sp.simplify(ginv * (Ric - Rs * g / 2))
# Kretschmann: closed form from orthonormal Riemann components of KS (sympy simplify of the full sum is too slow):
# R_TrTr = -a''/a, R_TthTth = R_TphTph = -b''/b, R_rthrth = R_rphrph = a'b'/(ab), R_thphthph = (1 + b'^2)/b^2
ta, tb, add, bdd, bb, aa = sp.symbols('ta tb add bdd b a')
Kr_e = 4 * (add**2 + 2 * bdd**2 + 2 * (ta * tb)**2 + ((1 + (tb * bb)**2) / bb**2)**2)
rep = {sp.Derivative(A, (T, 2)): add * aa, sp.Derivative(Bf, (T, 2)): bdd * bb,
       sp.Derivative(A, T): ta * aa, sp.Derivative(Bf, T): tb * bb}


def R(e):
    e = e.subs(rep).subs({A: aa, Bf: bb})
    return sp.simplify(e)

G_TT, G_rr, G_thth = R(Gmix[0, 0]), R(Gmix[1, 1]), R(Gmix[2, 2])
# check of the Kretschmann closed form on exact Schwarzschild interior b = r, a^2 = r_s/r - 1 (parametrised by r):
rr, rs_ = sp.symbols('rr r_s', positive=True)
bdot = -sp.sqrt(rs_ / rr - 1)
aa_r = sp.sqrt(rs_ / rr - 1)
adot = sp.diff(aa_r, rr) * bdot
bddot = sp.diff(bdot, rr) * bdot
addot = sp.diff(adot, rr) * bdot
Kchk = sp.simplify(Kr_e.subs({ta: adot / aa_r, tb: bdot / rr, add: addot / aa_r, bdd: bddot / rr, bb: rr}) - 12 * rs_**2 / rr**6)
sym = {'G^T_T': str(G_TT), 'G^r_r': str(G_rr), 'G^th_th': str(G_thth), 'Kretschmann': str(Kr_e),
       'Kretschmann_minus_12rs^2/r^6_on_Schwarzschild': str(Kchk)}
Kr_f = sp.lambdify((ta, tb, add, bdd, bb), Kr_e, 'numpy')

# ---------------- numerics ----------------
ell = 2.2017
Km = 1.5 / ell                     # K_max [1/km]
rc = 4.0 / 3.0 * Km**2             # rho_c in 8piG=1 units [1/km^2]
rs_sun = 2.95325                   # km


def Ff(p):
    s = np.sin(p)
    return rc / 2 * (1 + s**2 / 2 - np.cos(p) - p * s)


def Fp(p):
    return rc / (2 * Km) * (np.sin(p) - p)


def rho_f(p):
    return rc * (np.sin(p)**2 / 4 + np.cos(p) / 2 - 0.5)


def rhs(Tt, y):
    lnb, tb_, p, lna = y
    b = np.exp(lnb)
    chi = Km * np.sin(p)
    ta_ = chi - 2 * tb_
    P0 = Ff(p) - chi * Fp(p)          # p_f = P0 - c1 psi', c1 = F'' dchi/dpsi = (2/3)K (cos - 1)
    Q = ta_**2 + ta_ * tb_ - 2 * tb_**2 - 1 / b**2
    psid = (3 / (2 * Km)) * (-P0 - 3 * tb_**2 - 1 / b**2 - (2.0 / 3.0) * Q)
    pf = P0 - (2.0 / 3.0) * Km * (np.cos(p) - 1) * psid
    tbd = (-pf - 3 * tb_**2 - 1 / b**2) / 2
    return [tb_, tbd, psid, ta_]


def diagnostics(Tt, y):
    lnb, tb_, p, lna = y
    b = np.exp(lnb)
    chi = Km * np.sin(p)
    ta_ = chi - 2 * tb_
    d = rhs(Tt, y)
    tbd, psid = d[1], d[2]
    tad = Km * np.cos(p) * psid - 2 * tbd
    add = tad + ta_**2
    bdd = tbd + tb_**2
    K = Kr_f(ta_, tb_, add, bdd, b)
    # mimetic dust density: G^T_T eq: rho_total = 2 ta tb + tb^2 + 1/b^2 ; dust = rho_total - rho_f
    rho_tot = 2 * ta_ * tb_ + tb_**2 + 1 / b**2
    dust = rho_tot - rho_f(p)
    return K, dust, ta_, tb_, b, np.exp(lna)

res = {}
import time
for Msun in [2.0, 10.0, 1e6]:
    t0 = time.time(); print("start", Msun, flush=True)
    rsv = rs_sun * Msun
    b0 = 0.75 * rsv
    a0 = np.sqrt(rsv / b0 - 1)
    tb0 = -np.sqrt(rsv / b0 - 1) / b0
    y0 = [np.log(b0), tb0, 0.0, np.log(a0)]
    # GR proper time from r=0.75 rs to r=0: T = int dr / sqrt(rs/r - 1)
    from scipy.integrate import quad
    T_GR = quad(lambda rr: 1 / np.sqrt(rsv / rr - 1), 0, b0)[0]
    Tend = 3 * T_GR + 200 * ell
    # terminate when directional Hubble rates exceed 1e4 K_max (Kretschmann ~ 1e16 K_max^4): singular approach
    ev = lambda Tt, y: abs(y[1]) + abs(Km * np.sin(y[2]) - 2 * y[1]) - 1e4 * Km
    ev.terminal = True
    sol = solve_ivp(rhs, [0, Tend], y0, method='LSODA', rtol=1e-10, atol=1e-12, events=ev)
    Ts = sol.t
    Kv, dust, tav, tbv, bv, av = [], [], [], [], [], []
    for i in range(len(Ts)):
        k_, d_, ta_, tb_, b_, a_ = diagnostics(Ts[i], sol.y[:, i])
        Kv.append(k_); dust.append(d_ * a_ * b_**2); tav.append(ta_); tbv.append(tb_); bv.append(b_); av.append(a_)
    Kv, dust, tbv, bv, av, tav = map(np.array, (Kv, dust, tbv, bv, av, tav))
    psi = sol.y[2]
    ib = int(np.argmin(bv))
    # turning points of b
    sgn = np.sign(tbv)
    turns = np.where(np.diff(sgn) != 0)[0]
    # turning points of a
    turns_a = np.where(np.diff(np.sign(tav)) != 0)[0]
    res[f'M={Msun:g}'] = {
        'r_s_km': rsv, 'T_GR_to_singularity_km': T_GR, 'T_GR_s': T_GR / 2.998e5,
        'b_min_km': float(bv[ib]), 'T_at_b_min_km': float(Ts[ib]), 'T_at_b_min_s': float(Ts[ib] / 2.998e5),
        'b_min_over_(ell^2 r_s)^(1/3)': float(bv[ib] / (ell**2 * rsv)**(1 / 3)),
        'a_at_b_min': float(av[ib]),
        'K_max_kretschmann_km^-4': float(np.max(Kv)), 'K_kr_max_times_ell^4': float(np.max(Kv) * ell**4),
        'T_of_K_kr_max_km': float(Ts[np.argmax(Kv)]),
        'max_|chi|/K_max': float(np.max(np.abs(Km * np.sin(psi))) / Km),
        'psi_range_over_pi': [float(psi.min() / np.pi), float(psi.max() / np.pi)],
        'max_|dust*a*b^2|': float(np.max(np.abs(dust))),
        'b_turning_times_km': [float(Ts[i]) for i in turns[:8]],
        'b_at_turns_km': [float(bv[i]) for i in turns[:8]],
        'a_turning_times_km': [float(Ts[i]) for i in turns_a[:8]],
        'a_at_turns': [float(av[i]) for i in turns_a[:8]],
        'final': {'T_km': float(Ts[-1]), 'b_km': float(bv[-1]), 'a': float(av[-1]), 'tb': float(tbv[-1]),
                  'ta': float(tav[-1]), 'psi_over_pi': float(psi[-1] / np.pi), 'Kretschmann': float(Kv[-1])},
        'status': sol.status, 'message': sol.message,
        'n_psi_windings': float(abs(psi[-1] - psi[0]) / (2 * np.pi)),
        'T_end_minus_T_GR_km': float(Ts[-1] - T_GR),
        'kretschmann_GR_at_final_b': float(12 * rsv**2 / bv[-1]**6),
        'first_T_|chi|=K_max_km': float(Ts[np.argmax(np.abs(np.sin(psi)) > 0.999)]),
        'b_at_first_|chi|=K_max_km': float(bv[np.argmax(np.abs(np.sin(psi)) > 0.999)]),
        'kretschmann_vs_b_loglog_slope_last_decade': float(np.polyfit(np.log(bv[bv < 10 * bv[-1]]), np.log(Kv[bv < 10 * bv[-1]]), 1)[0]),
    }
    print('done', Msun, time.time() - t0, flush=True)
    # store sampled curve
    idx = np.linspace(0, len(Ts) - 1, 400).astype(int)
    res[f'M={Msun:g}']['curve'] = {'T_km': Ts[idx].tolist(), 'b_km': bv[idx].tolist(), 'a': av[idx].tolist(),
                                   'chi_over_K': (np.sin(psi[idx])).tolist(), 'Kretschmann': Kv[idx].tolist()}

out = {'symbolic': sym, 'ell_km': ell, 'K_max_per_km': Km, 'results': res}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
for k, v in res.items():
    vv = {kk: vv_ for kk, vv_ in v.items() if kk != 'curve'}
    print(k, json.dumps(vv, indent=1, default=float))
print(json.dumps(sym, indent=1))
