"""Candidate C, M4: collapse of cold baryonic matter with the melting gate g = U(W)/U(0).

Oppenheimer-Snyder ball: homogeneous interior (FLRW, mimetic congruence = comoving matter), spatial
curvature term neglected near the high-density end (it scales as (rho0/rho)^(1/3) relative to rho).
NVG mean field (bound action): eps(n, W) = U(W) + g_om^2 n^2/(2 q^2 W^2) + eps_kin(n, M* = g_s W).
W equation with the gated term: U'(W) Sigma + g_s n_s - g_om^2 n^2/(q^2 W^3) = 0.
Then trapped vacuum region, junction, minimum BH mass. Writes c3_collapse.json.
"""
import json
import math
import numpy as np
from scipy.optimize import brentq

HBARC = 197.3269804
W0, LAM, MN, MOM, GOM = 859.0, 1.05, 938.918, 782.6, 10.12
GS, Q = MN / W0, MOM / W0
U0 = LAM * W0**4 / 4
RHO_C = U0
N0 = 0.16 * HBARC**3            # MeV^3
MeV4_to_gcm3 = 1.782662e-27 / (HBARC * 1e-13)**3   # MeV/fm^3 -> g/cm^3 via MeV^4
G_cgs, c_cgs, Msun = 6.674e-8, 2.998e10, 1.989e33
out = {'inputs': {'W0': W0, 'lambda': LAM, 'g_s': GS, 'q_phi': Q, 'g_omega': GOM, 'n0_fm-3': 0.16,
                  'rho_c_MeV4': RHO_C, 'rho_c_g_cm3': RHO_C * MeV4_to_gcm3}}


def U(W):
    return LAM / 4 * (W**2 - W0**2)**2


def dU(W):
    return LAM * W * (W**2 - W0**2)


def gate(W):
    return U(W) / U0


def Phi(p):
    if p < 2e-2:
        return -p**4 / 48 + 11 * p**6 / 1440
    return 0.5 * (1 + math.sin(p)**2 / 2 - math.cos(p) - p * math.sin(p))


def D(p):
    if p < 2e-2:
        return -p**4 / 48 + p**6 / 720 - 3 * p**8 / 80640
    return -(1 - math.cos(p)) / 2 + p * math.sin(p) / 4


def kin(n, Ms, gam):
    kF = (6 * math.pi**2 * n / gam)**(1 / 3)
    EF = math.sqrt(kF**2 + Ms**2)
    L = math.log((kF + EF) / Ms)
    eps = gam / (16 * math.pi**2) * (kF * EF * (2 * kF**2 + Ms**2) - Ms**4 * L)
    ns = gam * Ms / (4 * math.pi**2) * (kF * EF - Ms**2 * L)
    return eps, ns


def eps_tot(n, W, gam):
    return U(W) + GOM**2 * n**2 / (2 * Q**2 * W**2) + kin(n, GS * W, gam)[0]


def forceW_matter(n, W, gam):
    return GS * kin(n, GS * W, gam)[1] - GOM**2 * n**2 / (Q**2 * W**3)


# ---------- 1. W(n) without the gated term ----------
def W_nogate(n, gam):
    f = lambda W: dU(W) + forceW_matter(n, W, gam)
    lo, hi = 1e-3 * W0, 50 * W0
    Ws = np.geomspace(lo, hi, 4000)
    vals = [f(w) for w in Ws]
    roots = []
    for i in range(len(Ws) - 1):
        if np.sign(vals[i]) != np.sign(vals[i + 1]):
            r = brentq(f, Ws[i], Ws[i + 1], xtol=1e-12)
            roots.append(r)
    # pick the minimum of eps
    return min(roots, key=lambda w: eps_tot(n, w, gam))


rows = []
for gam, lab in ((2, 'neutron'), (4, 'symmetric')):
    for nn in [0.5, 1, 2.5, 5, 10, 20, 50, 100, 200, 500, 1000]:
        n = nn * N0
        W = W_nogate(n, gam)
        e = eps_tot(n, W, gam)
        rows.append({'matter': lab, 'n/n0': nn, 'W/W0': W / W0, 'gate_U': gate(W),
                     'gate_x=1-W^2/W0^2': 1 - W**2 / W0**2, 'eps/rho_c': e / RHO_C,
                     'eps*gate/rho_c (scale bounce needs 1)': e * gate(W) / RHO_C})
out['W_of_n_no_backreaction'] = rows


# ---------- 2. self-consistent trace with the gated force ----------
def psi_of(n, W, gam, placement, sheet):
    g = gate(W)
    rm = eps_tot(n, W, gam) / RHO_C
    if placement == 'scale':
        d = 2 * g * rm
    else:
        disc = 1 - 4 * (1 - g) * rm
        if disc < 0:
            return None
        d = 4 * rm / (1 + math.sqrt(disc)) if sheet == 1 else (1 + math.sqrt(disc)) / (1 - g)
    if d > 2 or d < 0:
        return None
    return 2 * math.asin(math.sqrt(d / 2))


def resB(W, n, gam, placement, sheet):
    g = gate(W)
    if g <= 0:
        return None
    p = psi_of(n, W, gam, placement, sheet)
    if p is None:
        return None
    Sig = (1 - Phi(p)) if placement == 'amp' else (1 - D(p) / g**2)
    return (dU(W) * Sig + forceW_matter(n, W, gam)) / (LAM * W0**3), p, g


def roots(n, gam, placement, sheet):
    Ws = np.concatenate([W0 * (1 - np.logspace(-12, -0.01, 800))[::-1], W0 * (1 + np.logspace(-12, 1.3, 1600))])
    sols, prev = [], None
    for w in Ws:
        r = resB(w, n, gam, placement, sheet)
        if r is None:
            prev = None
            continue
        if prev is not None and np.sign(prev[1]) != np.sign(r[0]):
            f = lambda x: (resB(x, n, gam, placement, sheet) or (np.nan,))[0]
            try:
                ws = brentq(f, prev[0], w, xtol=1e-14 * W0)
                rr = resB(ws, n, gam, placement, sheet)
                sols.append({'W/W0': ws / W0, 'psi': rr[1], 'g': rr[2], 'sheet': sheet})
            except Exception:
                pass
        prev = (w, r[0])
    return sols


trace = {}
for placement in ('amp', 'scale'):
    for gam, lab in ((2, 'neutron'), (4, 'symmetric')):
        key = f'{placement}/{lab}'
        path, last = [], None
        for nn in np.geomspace(0.5, 3000, 260):
            n = nn * N0
            sols = []
            for sh in ((1, 2) if placement == 'amp' else (1,)):
                sols += roots(n, gam, placement, sh)
            if not sols:
                break
            s = (min(sols, key=lambda x: x['psi']) if last is None else
                 min(sols, key=lambda x: abs(x['psi'] - last['psi']) + abs(x['W/W0'] - last['W/W0'])))
            if last is not None and abs(s['psi'] - last['psi']) > 0.4:
                break
            s = dict(s)
            s['n/n0'] = float(nn)
            s['eps/rho_c'] = eps_tot(n, s['W/W0'] * W0, gam) / RHO_C
            path.append(s)
            last = s
            if s['psi'] > math.pi - 1e-3:
                break
        end = path[-1]
        pmax = max(path, key=lambda x: x['psi'])
        trace[key] = {'last_n_with_solution_over_n0': end['n/n0'], 'psi_end': end['psi'], 'g_end': end['g'],
                      'W/W0_end': end['W/W0'], 'eps/rho_c_end': end['eps/rho_c'],
                      'psi_max_on_path': pmax['psi'], 'n_at_psi_max_over_n0': pmax['n/n0'],
                      'reaches_bounce': bool(end['psi'] > math.pi - 1e-3),
                      'path_sample': path[::25] + path[-3:]}
out['self_consistent_trace'] = trace

# ---------- 3. trapped vacuum region, junction, minimum mass ----------
def R_of_rho(M, rho_MeV4):
    rho = rho_MeV4 * MeV4_to_gcm3
    return (3 * M / (4 * math.pi * rho))**(1 / 3) / 1e5   # km


ell_km = 2.2017
vac = {}
for Ms in (2.5, 10, 100, 1e6):
    M = Ms * Msun
    rs = 2 * G_cgs * M / c_cgs**2 / 1e5
    Rq = R_of_rho(M, RHO_C / 4)
    vac[f'{Ms:g}Msun'] = {
        'r_s_km': rs,
        'R_ball_at_rho_c/4_km (amp fold)': Rq,
        'fold_inside_horizon': Rq < rs,
        'Kretschmann_vacuum_at_r_ell_over_Kmax^4': 12 * rs**2 / ell_km**6 / (0.6813**4),
        'Kretschmann_vacuum': 'K = 12 r_s^2/r^6 (exact Schwarzschild, gate = 0, W = W0 exact solution): unbounded as r -> 0',
        'junction_mismatch_if_ball_bounced_at_R (Rdot^2 required outside)': 'Rdot^2 = r_s/R - 1 > 0 for R < r_s; interior gives 0',
    }
out['trapped_vacuum_region'] = vac
# minimum mass for which the amplitude fold occurs inside the horizon (ball reaches rho_c/4 at R < r_s)
rho4 = RHO_C / 4 * MeV4_to_gcm3
Mmin = math.sqrt(3 * c_cgs**6 / (32 * math.pi * G_cgs**3 * rho4)) / Msun
out['amp_fold_minimum_mass_inside_horizon_Msun'] = Mmin
out['amp_fold_density_g_cm3'] = rho4

json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
for r in rows:
    print(r)
for k, v in trace.items():
    print(k, {kk: vv for kk, vv in v.items() if kk != 'path_sample'})
print(json.dumps(vac, indent=1, default=float))
print('Mmin', Mmin, 'rho_c/4 g/cm3', rho4)
