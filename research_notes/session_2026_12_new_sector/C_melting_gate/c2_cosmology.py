"""Candidate C, M3: cosmology with the melting gate g = U(W)/U(0), self-consistent W.

Units MeV. Inputs fixed by the action (W0, lambda, g_s, q_phi, M_red). No fitted number.
Thermal W: baseline high-T one-loop V_T = c_T T^2 W^2 - E T W^3 (T3 values), cross-check with the
full one-loop J_B/J_F functions.
Self-consistent system along the gated branch, parametrised by psi in (0, pi]:
  (A) rho_rad(T) + U(W) = rho_c * R(psi, g)           [Friedmann constraint, no dg/dt term: c1]
  (B) lambda (W^2-W0^2) Sigma(psi, g) + 2 c_T T^2 - 3 E T W = 0     [W equation incl. gated force]
  amplitude: R = sin^2(1-g)/4 + g(1-cos)/2,  Sigma = 1 - Phi(psi)
  scale:     R = (1-cos)/(2g),                Sigma = 1 - D(psi)/g^2
A physical contraction needs T to increase monotonically along the branch until psi = pi (bounce).
Writes c2_cosmology.json.
"""
import json
import math
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

W0, LAM, MN, MOM = 859.0, 1.05, 938.918, 782.6
GS, Q = MN / W0, MOM / W0
GN = 6.70883e-45
MPL = (8 * math.pi * GN) ** -0.5
U0 = LAM * W0**4 / 4
RHO_C = U0
cT = (4 * LAM + 3 * Q**2) / 24 + GS**2 / 6
E = Q**3 / (4 * math.pi)
T0 = W0 * math.sqrt(LAM / (2 * cT))
GSTARS = [2 + 7 / 8 * 8 + 7 / 8 * 6 + 4 + 7 / 8 * 8, 47.5, 61.75]
out = {'inputs': {'W0': W0, 'lambda': LAM, 'g_s': GS, 'q_phi': Q, 'U0=rho_c': U0, 'c_T': cT, 'E': E,
                  'T0_spinodal': T0, 'g*': GSTARS}}


def U(W):
    return LAM / 4 * (W**2 - W0**2)**2


def gate(W):
    return U(W) / U0


def Phi(p):
    if p < 2e-2:   # series, avoids cancellation
        return -p**4 / 48 + 11 * p**6 / 1440
    return 0.5 * (1 + math.sin(p)**2 / 2 - math.cos(p) - p * math.sin(p))


def D(p):
    if p < 2e-2:
        return -p**4 / 48 + p**6 / 720 - 3 * p**8 / 80640
    return -(1 - math.cos(p)) / 2 + p * math.sin(p) / 4


# ---------------- 1. W(T) without back-reaction: high-T and full one-loop ----------------
def W_highT(T):
    # minimum of U + cT T^2 W^2 - E T W^3 on the broken branch (largest root of dV/dW / W)
    # lambda(W^2 - W0^2) + 2 cT T^2 - 3 E T W = 0
    a_, b_, c_ = LAM, -3 * E * T, 2 * cT * T**2 - LAM * W0**2
    disc = b_**2 - 4 * a_ * c_
    if disc < 0:
        return 0.0
    r = (-b_ + math.sqrt(disc)) / (2 * a_)
    if r <= 0:
        return 0.0
    # compare with W = 0 (global minimum check)
    V = lambda w: U(w) + cT * T**2 * w**2 - E * T * w**3
    return r if V(r) <= V(0.0) else 0.0


def JB(y):
    f = lambda x: x * x * math.log1p(-math.exp(-math.sqrt(x * x + y))) if x * x + y > 0 else 0.0
    return quad(f, 0, 60, limit=200)[0]


def JF(y):
    f = lambda x: x * x * math.log1p(math.exp(-math.sqrt(x * x + y)))
    return quad(f, 0, 60, limit=200)[0]


def V_full(W, T):
    m2r = max(LAM * (3 * W**2 - W0**2), 0.0)
    m2g = max(LAM * (W**2 - W0**2), 0.0)
    m2v = (Q * W)**2
    m2f = (GS * W)**2
    th = T**4 / (2 * math.pi**2) * (JB(m2r / T**2) + JB(m2g / T**2) + 3 * JB(m2v / T**2) - 8 * JF(m2f / T**2))
    return U(W) + th


def W_full(T):
    Ws = np.linspace(1.0, 1.05 * W0, 400)
    Vs = np.array([V_full(w, T) for w in Ws])
    i = int(np.argmin(Vs))
    if i == 0:
        return 0.0
    lo, hi = Ws[max(i - 1, 0)], Ws[min(i + 1, len(Ws) - 1)]
    for _ in range(40):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if V_full(m1, T) < V_full(m2, T):
            hi = m2
        else:
            lo = m1
    return 0.5 * (lo + hi)


table = []
for T in [1, 50, 100, 150, 200, 250, 290, 309, 362, 400, 500, 600, 700, 800, 850, 900]:
    wh = W_highT(T)
    row = {'T_MeV': T, 'W_highT/W0': wh / W0, 'gate_U_highT': gate(wh),
           'gate_x_highT': 1 - wh**2 / W0**2, 'gate_w_highT': 1 - wh / W0,
           'gate_task_formula_highT': 1 - (1 - wh**2 / W0**2)**2}
    if T >= 50:
        wf = W_full(T)
        row.update({'W_full/W0': wf / W0, 'gate_U_full': gate(wf)})
    table.append(row)
out['W_of_T_no_backreaction'] = table
out['gate_task_formula_direction'] = {'at_W=W0': 1 - (1 - 1)**2, 'at_W=0': 1 - (1 - 0)**2,
                                      'comment': 'the literal formula is 1 in vacuum and 0 when melted: inverted gate'}

# structural identity: with the high-T quartic form (E=0), g(T) = (T/T0)^4, rho_rad = a T^4 -> ratio const
ident = {}
for gs in GSTARS:
    arad = math.pi**2 / 30 * gs
    Teq = (U0 / arad)**0.25
    ident[f'g*={gs:.2f}'] = {'T_eq': Teq, 'rho_rad/(g rho_c) for E=0, any T<T0': arad * T0**4 / U0,
                             'gate_U_highT_at_Teq': gate(W_highT(Teq)),
                             'gate_U_full_at_Teq': gate(W_full(Teq))}
out['ratio_identity'] = ident


# ---------------- thermal force dV_T/dW: two models ----------------
# 'highT2': c_T T^2 W^2 only (no cubic term; over-estimates melting for T < m: most favourable to the gate)
# 'full':   one-loop J_B/J_F derivatives (Boltzmann suppression), tabulated
_ylog = np.linspace(-8, np.log(4e4), 600)
def _dJB(y):
    f = lambda x: x * x / (2 * math.sqrt(x * x + y) * math.expm1(math.sqrt(x * x + y))) if x * x + y > 0 else 0.0
    return quad(f, 1e-12, 80 + math.sqrt(y), limit=200)[0]
def _dJF(y):
    f = lambda x: x * x / (2 * math.sqrt(x * x + y) * (math.exp(min(math.sqrt(x * x + y), 700)) + 1))
    return quad(f, 0, 80 + math.sqrt(y), limit=200)[0]
_tabB = np.array([_dJB(math.exp(v)) for v in _ylog])
_tabF = np.array([_dJF(math.exp(v)) for v in _ylog])
def dJB(y):
    if y <= math.exp(_ylog[0]):
        return math.pi**2 / 12
    if y >= math.exp(_ylog[-1]):
        return 0.0
    return float(np.exp(np.interp(math.log(y), _ylog, np.log(_tabB + 1e-300))))
def dJF(y):
    if y <= math.exp(_ylog[0]):
        return math.pi**2 / 24
    if y >= math.exp(_ylog[-1]):
        return 0.0
    return float(np.exp(np.interp(math.log(y), _ylog, np.log(_tabF + 1e-300))))


def thermal_force(W, T, model):
    if model == 'highT2':
        return 2 * cT * T**2 * W
    y = lambda m2: max(m2, 0.0) / T**2
    m2r, m2g, m2v, m2f = LAM * (3 * W**2 - W0**2), LAM * (W**2 - W0**2), (Q * W)**2, (GS * W)**2
    return T**2 / (2 * math.pi**2) * (dJB(y(m2r)) * 6 * LAM * W + dJB(y(m2g)) * 2 * LAM * W
                                      + 3 * dJB(y(m2v)) * 2 * Q**2 * W + 8 * dJF(y(m2f)) * 2 * GS**2 * W)


# ---------------- 2. self-consistent branch tracing (parametrised by T) ----------------
# For given (T, W): psi from (A); then (B) residual in W only.  High-T thermal force (it over-estimates
# melting relative to the full one-loop result, i.e. it is the case most favourable to the gate).
def psi_of(T, W, arad, placement, sheet):
    """psi from the Friedmann constraint via delta = 1 - cos psi (cancellation-free)."""
    g = gate(W)
    rm = (arad * T**4 + U(W)) / RHO_C
    if placement == 'scale':
        d = 2 * g * rm
    else:
        disc = 1 - 4 * (1 - g) * rm
        if disc < 0:
            return None          # beyond the fold: no real psi
        d = 4 * rm / (1 + math.sqrt(disc)) if sheet == 1 else (1 + math.sqrt(disc)) / (1 - g)
    if d > 2:
        return None
    return 2 * math.asin(math.sqrt(d / 2))


def resB(W, T, arad, placement, sheet, model='full'):
    g = gate(W)
    if g <= 0:
        return None
    p = psi_of(T, W, arad, placement, sheet)
    if p is None:
        return None
    Sig = (1 - Phi(p)) if placement == 'amp' else (1 - D(p) / g**2)
    return LAM * (W**2 - W0**2) * Sig + thermal_force(W, T, model) / W, p, g


def roots_W(T, arad, placement, sheet, model):
    Ws = W0 * (1 - np.logspace(-14, -1e-9, 1500))
    sols, prev = [], None
    for w in Ws:
        r = resB(w, T, arad, placement, sheet, model)
        if r is None:
            prev = None
            continue
        if prev is not None and np.sign(prev[1]) != np.sign(r[0]):
            f = lambda x: resB(x, T, arad, placement, sheet, model)[0] if resB(x, T, arad, placement, sheet, model) else np.nan
            try:
                ws = brentq(f, prev[0], w, xtol=1e-13 * W0)
                rr = resB(ws, T, arad, placement, sheet, model)
                sols.append({'W/W0': ws / W0, 'psi': rr[1], 'g': rr[2]})
            except Exception:
                pass
        prev = (w, r[0])
    return sols


trace = {}
for model, placement in [(m_, p_) for m_ in ('highT2', 'full') for p_ in ('amp', 'scale')]:
    key = model + '/' + placement
    trace[key] = {}
    for gs in GSTARS:
        arad = math.pi**2 / 30 * gs
        path, last = [], None
        Tgrid = np.concatenate([np.linspace(20, 150, 14), np.linspace(152, 1400, 313)])
        for T in Tgrid:
            sols = []
            for sheet in ((1, 2) if placement == 'amp' else (1,)):
                for s_ in roots_W(T, arad, placement, sheet, model):
                    s_['sheet'] = sheet
                    sols.append(s_)
            if not sols:
                break
            if last is None:
                s = min(sols, key=lambda x: x['psi'])
            else:
                s = min(sols, key=lambda x: abs(x['psi'] - last['psi']) + abs(x['W/W0'] - last['W/W0']))
                if abs(s['psi'] - last['psi']) > 0.3:
                    break
            s = dict(s)
            s['T'] = float(T)
            s['rho_m/rho_c'] = (arad * T**4 + U(s['W/W0'] * W0)) / RHO_C
            path.append(s)
            last = s
            if s['psi'] > math.pi - 1e-3:
                break
        end = path[-1] if path else None
        trace[key][f'g*={gs:.2f}'] = {
            'last_T_with_solution_MeV': end['T'] if end else None,
            'psi_at_end': end['psi'] if end else None,
            'g_at_end': end['g'] if end else None,
            'W/W0_at_end': end['W/W0'] if end else None,
            'rho_m/rho_c_at_end': end['rho_m/rho_c'] if end else None,
            'reaches_bounce_psi_pi': bool(end and end['psi'] > math.pi - 1e-3),
            'path_sample': path[::40] + path[-4:],
        }
out['self_consistent_trace'] = trace

# ---------------- 3. analytic bounds ----------------
# scale placement at psi = pi: W eq with E=0: sqrt(g)(1 + 1/g^2) = (T/T0)^2 >= min = 3^{1/4}+3^{-3/4}
gmin = math.sqrt(3)
fmin = gmin**0.5 * (1 + 1 / gmin**2)
out['scale_bounce_condition_E0'] = {
    'W_eq_at_psi_pi': 'sqrt(g)(1 + 1/g^2) = (T/T0)^2 on W<W0',
    'min_lhs': fmin, 'T_needed_over_T0': math.sqrt(fmin),
    'but_g_le_1_on_W<W0_so_lhs_ge': 2.0, 'T_needed_over_T0_with_g_le_1': math.sqrt(2.0),
    'rho_rad_at_that_T_over_rho_c': {f'g*={gs:.2f}': math.pi**2 / 30 * gs * (math.sqrt(2) * T0)**4 / U0 for gs in GSTARS},
    'required_rho_b = rho_c/g with g<=1': '<= rho_c/g ... needs rho_rad + U <= rho_c/g, i.e. g <= rho_c/rho_rad << 1, contradicting g >= ~1',
}
out['amp_theorem'] = ('rho_m along the amplitude-gated curve is <= rho_c max(g, 1/(4(1-g))); with g = U(W)/U0 the '
                      'bounce point psi = pi needs rho_m = g rho_c = U(W), impossible when rho_rad > 0; for g < 1/2 '
                      'the curve folds at cos psi = -g/(1-g) (psi-dot coefficient (2K/3)[(1-g)cos psi + g] = 0) -> '
                      'dH/dt infinite: sudden curvature singularity.')

# ---------------- 4. BBN and today ----------------
for gs, T in [(10.75, 1.0)]:
    g1 = gate(W_highT(T))
    x = math.pi**2 / 30 * gs * T**4 / RHO_C
    out['BBN_T1MeV'] = {'gate_highT_upper_bound': g1, 'x=rho/rho_c': x,
                        'dH/H_scale_placement ~ g x/2': g1 * x / 2,
                        'dH/H_amp_placement ~ g x^2/...': g1 * x**2,
                        'note': 'full one-loop gate at 1 MeV is Boltzmann suppressed (exp(-859)); high-T value is an upper bound'}

json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != 'self_consistent_trace'}, indent=1, default=float)[:6000])
for pl in trace:
    for k, v in trace[pl].items():
        print(pl, k, {kk: vv for kk, vv in v.items() if kk != 'path_sample'})
