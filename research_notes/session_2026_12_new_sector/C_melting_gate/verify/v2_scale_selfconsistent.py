"""Verifier V2 (independent code): P_scale cosmology with self-consistent W, parametrised by the
melt fraction u = 1 - W^2/W0^2 (the builder parametrises by T and scans W).
For each u: solve the W equation for T (root in T), then psi from Friedmann.
Thermal force: (a) high-T with cubic term, (b) full one-loop via Bessel-series J functions
(builder used quadrature tables), finite-difference derivative in W.
Also: P_amp along the same construction, and the n = 1/2 gate cusp (pinning) check.
"""
import json, math
import numpy as np
from scipy.special import kn
from scipy.optimize import brentq

W0, lam = 859.0, 1.05
gs_, q = 938.918 / W0, 782.6 / W0
rc = lam * W0**4 / 4
cT = (4 * lam + 3 * q**2) / 24 + gs_**2 / 6
E = q**3 / (4 * math.pi)
T0 = W0 * math.sqrt(lam / (2 * cT))
K = np.arange(1, 400)


def JB(y):
    if y <= 0:
        return -math.pi**4 / 45 + math.pi**2 * y / 12      # analytic continuation, leading terms
    x = K * math.sqrt(y)
    return -float(np.sum(y * kn(2, x) / K**2))


def JF(y):
    if y <= 0:
        return 7 * math.pi**4 / 360
    x = K * math.sqrt(y)
    return float(np.sum((-1.0)**(K + 1) * y * kn(2, x) / K**2))


def VT_full(W, T):
    ys = [lam * (3 * W * W - W0**2), lam * (W * W - W0**2), (q * W)**2, (gs_ * W)**2]
    return T**4 / (2 * math.pi**2) * (JB(ys[0] / T**2) + JB(ys[1] / T**2) + 3 * JB(ys[2] / T**2)
                                      - 8 * JF(ys[3] / T**2))


def force(W, T, model):
    if model == 'highT':
        return 2 * cT * T**2 * W - 3 * E * T * W**2
    h = 1e-4 * W0
    return (VT_full(W + h, T) - VT_full(W - h, T)) / (2 * h)


def D(p):
    if p < 3e-2:
        return -p**4 / 48 + p**6 / 720
    return -(1 - math.cos(p)) / 2 + p * math.sin(p) / 4


def Phi(p):
    if p < 3e-2:
        return -p**4 / 48 + 11 * p**6 / 1440
    return 0.5 * (1 + math.sin(p)**2 / 2 - math.cos(p) - p * math.sin(p))


def solve_branch(gstar, model, placement):
    ar = math.pi**2 / 30 * gstar
    rows = []
    for u in np.geomspace(1e-9, 0.6, 500):
        W = W0 * math.sqrt(1 - u)
        g = u * u

        def res(T):
            x = (ar * T**4 + rc * g) / rc
            if placement == 'scale':
                d = 2 * g * x
                if d > 2:
                    return np.nan
                p = 2 * math.asin(math.sqrt(d / 2))
                Sig = 1 - D(p) / g**2
            else:
                disc = 1 - 4 * (1 - g) * x
                if disc < 0:
                    return np.nan
                d = 4 * x / (1 + math.sqrt(disc))
                p = 2 * math.asin(math.sqrt(min(d / 2, 1)))
                Sig = 1 - Phi(p)
            return -lam * W0**2 * u * Sig * W + force(W, T, model)
        Ts = np.linspace(5, 1500, 600)
        vals = [res(T) for T in Ts]
        for i in range(len(Ts) - 1):
            a, b = vals[i], vals[i + 1]
            if np.isfinite(a) and np.isfinite(b) and np.sign(a) != np.sign(b):
                T = brentq(res, Ts[i], Ts[i + 1], xtol=1e-9)
                x = (ar * T**4 + rc * g) / rc
                if placement == 'scale':
                    p = 2 * math.asin(math.sqrt(g * x))
                else:
                    disc = 1 - 4 * (1 - g) * x
                    p = 2 * math.asin(math.sqrt(min(2 * x / (1 + math.sqrt(max(disc, 0))), 1)))
                rows.append((u, T, p, x))
    return rows


out = {'T0': T0}
for model in ('highT', 'full'):
    for placement in ('scale', 'amp'):
        for gstar in (25.25, 47.5, 61.75):
            rows = solve_branch(gstar, model, placement)
            key = f'{model}/{placement}/g*={gstar}'
            if not rows:
                out[key] = 'no solution'
                continue
            arr = np.array(rows)
            i = int(arr[:, 2].argmax())
            Tmax_reached = float(arr[:, 1].max())
            out[key] = {'n_solutions': len(rows), 'psi_max': float(arr[i, 2]), 'T_at_psi_max': float(arr[i, 1]),
                        'u_at_psi_max': float(arr[i, 0]), 'g_at_psi_max': float(arr[i, 0]**2),
                        'rho/rho_c_at_psi_max': float(arr[i, 3]),
                        'max_T_on_branch': Tmax_reached,
                        'any_psi_near_pi': bool(arr[:, 2].max() > math.pi - 1e-2),
                        'cs2_min_scale=(cos psi-1)/3': float((math.cos(arr[i, 2]) - 1) / 3)}
            # sample of the high-T end: psi at the largest T in the branch
            j = int(arr[:, 1].argmax())
            out[key].update({'psi_at_max_T': float(arr[j, 2]), 'g_at_max_T': float(arr[j, 0]**2),
                             'rho/rho_c_at_max_T': float(arr[j, 3])})
            print(key, out[key])

# analytic small-psi lock (scale): Sigma ~ 1 + x^2/3 independent of g
out['scale_small_psi_identity'] = 'psi^2 ~ 4 g x, D ~ -psi^4/48 = -g^2 x^2/3 -> Sigma = 1 + x^2/3 (g-independent)'
# n = 1/2 cusp pinning, scale, high-T, g = |u|; GR value s = 2 sqrt(x)
pin = {}
for gstar in (25.25, 47.5, 61.75):
    ar = math.pi**2 / 30 * gstar
    f = lambda T: (2 / 3) * rc * ((ar * T**4) / rc)**2 / W0 - force(W0, T, 'highT')
    Tp = brentq(f, 50, 900)
    pin[f'g*={gstar}'] = {'T_above_which_W_pinned_at_W0_(n=1/2)': Tp}
out['n_half_cusp_pinning_highT'] = pin
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
print(json.dumps(pin, indent=1))
