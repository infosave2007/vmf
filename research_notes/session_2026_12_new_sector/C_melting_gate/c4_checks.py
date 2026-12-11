"""Candidate C, M5 + sensitivity: gate power n (g = (U/U0)^n, n = 1/2, 1, 2), BBN and solar-system gate
values, c_s^2 along the traced paths, and a direct ODE run showing the amplitude-gate fold (dH/dt -> inf).
Re-uses c2/c3 source by exec (own files in this directory). Writes c4_checks.json.
"""
import json
import math
import numpy as np
from scipy.integrate import solve_ivp

here = __file__.rsplit('/', 1)[0]
c2src = open(here + '/c2_cosmology.py').read()
ns2 = {'__file__': here + '/_unused.py'}
exec(c2src[:c2src.index('table = []')], ns2)
exec(c2src[c2src.index('# ---------------- thermal force'):c2src.index('# ---------------- 2. self-consistent')], ns2)
c3src = open(here + '/c3_collapse.py').read()
ns3 = {'__file__': here + '/_unused.py'}
exec(c3src[:c3src.index('# ---------- 1. W(n) without')], ns3)

W0, LAM, U0 = ns2['W0'], ns2['LAM'], ns2['U0']
Phi, D, U = ns2['Phi'], ns2['D'], ns2['U']
out = {}


def gate_n(W, n):
    return (U(W) / U0)**n


def psi_from(rm, g, placement, sheet=1):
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


def Sigma(p, g, n, placement):
    if placement == 'amp':
        return 1 - n * Phi(p) * g**(1 - 1 / n)
    return 1 - n * D(p) * g**(-1 - 1 / n)


def trace(rm_of, force_of, xgrid, n, placement, Wside):
    """generic: rm_of(x, W) = rho_m/rho_c, force_of(x, W) = non-U force on W; Wside = -1 (W<W0) or +1"""
    from scipy.optimize import brentq
    path, last = [], None
    for x in xgrid:
        Ws = np.concatenate([W0 * (1 - np.logspace(-14, -0.01, 900))[::-1]] + ([W0 * (1 + np.logspace(-14, 1.0, 1200))] if Wside > 0 else []))
        sols, prev = [], None
        for sheet in ((1, 2) if placement == 'amp' else (1,)):
            prev = None
            for w in Ws:
                g = gate_n(w, n)
                p = psi_from(rm_of(x, w), g, placement, sheet) if g > 0 else None
                if p is None:
                    prev = None
                    continue
                r = (LAM * w * (w**2 - W0**2) * Sigma(p, g, n, placement) + force_of(x, w)) / (LAM * W0**3)
                if prev is not None and np.sign(prev[1]) != np.sign(r):
                    def f(z):
                        gz = gate_n(z, n)
                        pz = psi_from(rm_of(x, z), gz, placement, sheet)
                        if pz is None:
                            return np.nan
                        return (LAM * z * (z**2 - W0**2) * Sigma(pz, gz, n, placement) + force_of(x, z)) / (LAM * W0**3)
                    try:
                        z = brentq(f, prev[0], w, xtol=1e-14 * W0)
                        gz = gate_n(z, n)
                        sols.append({'W/W0': z / W0, 'g': gz, 'psi': psi_from(rm_of(x, z), gz, placement, sheet)})
                    except Exception:
                        pass
                prev = (w, r)
        if not sols:
            break
        s = (min(sols, key=lambda q: q['psi']) if last is None else
             min(sols, key=lambda q: abs(q['psi'] - last['psi']) + abs(q['W/W0'] - last['W/W0'])))
        if last is not None and abs(s['psi'] - last['psi']) > 0.4:
            break
        s = dict(s)
        s['x'] = float(x)
        s['rho_m/rho_c'] = rm_of(x, s['W/W0'] * W0)
        path.append(s)
        last = s
        if s['psi'] > math.pi - 1e-3:
            break
    end = path[-1]
    pm = max(path, key=lambda q: q['psi'])
    return {'x_end': end['x'], 'psi_end': end['psi'], 'g_end': end['g'], 'rho_m/rho_c_end': end['rho_m/rho_c'],
            'psi_max': pm['psi'], 'x_at_psi_max': pm['x'], 'reaches_bounce': bool(end['psi'] > math.pi - 1e-3),
            'cs2_min_on_path': min((math.cos(q['psi']) - 1) / 3 for q in path) if placement == 'scale' else None}


# cosmology, full one-loop, g* = 47.5 ; x = T
arad = math.pi**2 / 30 * 47.5
rm_cos = lambda T, W: (arad * T**4 + U(W)) / U0
f_cos = lambda T, W: ns2['thermal_force'](W, T, 'full')
# collapse, neutron matter ; x = n/n0
N0 = ns3['N0']
rm_col = lambda nn, W: ns3['eps_tot'](nn * N0, W, 2) / U0
f_col = lambda nn, W: ns3['forceW_matter'](nn * N0, W, 2)
sens = {}
Tg = np.concatenate([np.linspace(20, 150, 14), np.linspace(155, 1400, 250)])
ng = np.geomspace(0.5, 3000, 200)
for n in (0.5, 1.0, 2.0):
    for pl in ('amp', 'scale'):
        sens[f'n={n}/{pl}/cosmology_g*47.5'] = trace(rm_cos, f_cos, Tg, n, pl, -1)
        sens[f'n={n}/{pl}/collapse_neutron'] = trace(rm_col, f_col, ng, n, pl, +1)
        print(n, pl, sens[f'n={n}/{pl}/cosmology_g*47.5'], sens[f'n={n}/{pl}/collapse_neutron'])
out['gate_power_sensitivity'] = sens

# ---- BBN and solar system gate values (full one-loop; massless Goldstone gives the leading T^2 term) ----
from scipy.optimize import brentq
def W_full_eq(T):
    f = lambda W: LAM * (W**2 - W0**2) + ns2['thermal_force'](W, T, 'full') / W
    return brentq(f, 0.5 * W0, W0)
W1 = W_full_eq(1.0)
x1 = math.pi**2 / 30 * 10.75 / U0
out['BBN_T1MeV'] = {'1-W/W0': 1 - W1 / W0, 'gate_U': ns2['gate'](W1), 'x=rho/rho_c': x1,
                    'dH/H_scale ~ g x/2': ns2['gate'](W1) * x1 / 2,
                    'dH/H_amp ~ g x^2/8': ns2['gate'](W1) * x1**2 / 8}
# Sun centre: n ~ 150 g/cm^3 / m_u, T ~ 1.36 keV ; delta from matter (linear) and thermal Goldstone
n_sun = 150 / 1.6605e-24 * (1e-13)**3  # fm^-3
dW_matter = ns3['GS'] * n_sun * ns3['HBARC']**3 / (2 * LAM * W0**3)   # n_s ~ n non-relativistic
dW_th = (1.36e-3)**2 / (24 * W0**2)
dd = dW_matter + dW_th
out['solar_system_gate'] = {'Sun_centre_n_fm-3': n_sun, '1-W/W0_matter': dW_matter, '1-W/W0_thermal': dW_th,
                            'gate_U ~ (2 delta)^2': (2 * dd)**2,
                            'exterior_vacuum_gate': 0.0,
                            'exterior': 'W = W0 exact solution, gate = 0 -> exactly GR (Schwarzschild/Kerr, PPN gamma = 1)'}

# ---- direct ODE through the amplitude fold, constant g (radiation, M=1, rho_c = 4/3, K_max = 1) ----
def fold_run(g):
    """Candidate-A minisuperspace form with F -> g F (constant g), radiation, contracting branch psi < 0.
    2H' + 3H^2 + p_m + g(F - chi F' - F'' chi') = 0, H = K sin(psi)/3, chi = K sin(psi);
    psi' = -(3H^2 + p_m + g(F - chi F')) / ((2K/3)[(1-g) cos psi + g])."""
    from scipy.optimize import brentq
    K, rc = 1.0, 4.0 / 3.0
    x0 = 1e-4
    rr = rc * x0
    p0 = brentq(lambda p: (1 - g) * math.sin(p)**2 / 4 + g * (1 - math.cos(p)) / 2 - x0, 1e-9, 1.5)
    def rhs(t, y):
        lna, p = y
        a = math.exp(lna)
        H = K * math.sin(p) / 3
        pm = rr / 3 / a**4
        F = rc * Phi(abs(p))
        Fp = rc * (math.sin(p) - p) / (2 * K)
        chi = K * math.sin(p)
        num = -(3 * H**2 + pm + g * (F - chi * Fp))
        den = (2 * K / 3) * ((1 - g) * math.cos(p) + g)
        return [H, num / den]
    def ev(t, y):
        return (1 - g) * math.cos(y[1]) + g - 1e-6
    ev.terminal = True
    sol = solve_ivp(rhs, [0, 3000], [0.0, -p0], rtol=1e-11, atol=1e-13, max_step=0.05, events=ev)
    lna, q = sol.y
    rho = rr / np.exp(4 * lna)
    H = np.sin(q) / 3
    Hdot = np.array([K / 3 * math.cos(qq) * rhs(0, [l, qq])[1] for l, qq in zip(lna, q)])
    resid = rho / rc - ((1 - g) * np.sin(q)**2 / 4 + g * (1 - np.cos(q)) / 2)
    return {'g': g, 'stopped_at_fold_event': bool(sol.status == 1), 'psi_end': float(q[-1]),
            'cos_psi_fold_predicted': -g / (1 - g), 'cos_psi_end': float(math.cos(q[-1])),
            'H_end/K (nonzero: no bounce)': float(H[-1]),
            'rho_end/rho_c': float(rho[-1] / rc), 'rho_fold_predicted/rho_c': 1 / (4 * (1 - g)),
            '|Hdot|/K^2 at end (event 1e-6 from fold)': float(abs(Hdot[-1])),
            '|Hdot|/K^2 at start': float(abs(Hdot[0])),
            'max_constraint_residual': float(np.max(np.abs(resid)))}


out['amp_fold_ode'] = [fold_run(g) for g in (0.001, 0.01, 0.1, 0.3)]
print(json.dumps(out['amp_fold_ode'], indent=1))
print(json.dumps(out['BBN_T1MeV'], indent=1), json.dumps(out['solar_system_gate'], indent=1))
json.dump(out, open(here + '/c4_checks.json', 'w'), indent=1, default=float)
