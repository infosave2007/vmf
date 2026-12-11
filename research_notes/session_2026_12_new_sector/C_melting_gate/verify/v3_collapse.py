"""Verifier V3 (independent code): cold NVG matter in collapse.
Energy density eps(n, W) = U(W) + g_om^2 n^2/(2 q^2 W^2) + eps_kin, with eps_kin from direct
quadrature over momenta (builder used the closed form). W found by minimising the total
'effective potential' V(W) = eps(n,W) - F_gated(chi(n,W), W) along W at fixed chi?  No: the W equation
is dV/dW at fixed chi, so we solve it as a root problem in W, but parametrised by W and solved for n
(builder scanned W at fixed n).
"""
import json, math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

hbarc = 197.3269804
W0, lam, MN, MOM, GOM = 859.0, 1.05, 938.918, 782.6, 10.12
gs_, q = MN / W0, MOM / W0
rc = lam * W0**4 / 4
n0 = 0.16 * hbarc**3


def U(W):
    return lam / 4 * (W * W - W0 * W0)**2


def kin(n, M, gam=2):
    kF = (6 * math.pi**2 * n / gam)**(1 / 3)
    e = gam / (2 * math.pi**2) * quad(lambda k: k * k * math.sqrt(k * k + M * M), 0, kF, epsabs=0, epsrel=1e-12)[0]
    ns = gam / (2 * math.pi**2) * quad(lambda k: k * k * M / math.sqrt(k * k + M * M), 0, kF, epsabs=0, epsrel=1e-12)[0]
    return e, ns


def eps(n, W, gam=2):
    return U(W) + GOM**2 * n * n / (2 * q * q * W * W) + kin(n, gs_ * W, gam)[0]


out = {}
# 1. W(n) without the gated term: direct minimisation of eps over W (bounded), compare
Wn = {}
for nn in (2.5, 10, 50, 100, 200):
    n = nn * n0
    r = minimize_scalar(lambda w: eps(n, w * W0) / rc, bounds=(0.3, 4.0), method='bounded',
                        options={'xatol': 1e-11})
    W = r.x * W0
    Wn[f'{nn}n0'] = {'W/W0': r.x, 'gate_U': (1 - r.x**2)**2, 'eps/rho_c': eps(n, W) / rc,
                     'gate*eps/rho_c': (1 - r.x**2)**2 * eps(n, W) / rc}
out['W_of_n_noBR'] = Wn


def D(p):
    return -p**4 / 48 + p**6 / 720 if p < 3e-2 else -(1 - math.cos(p)) / 2 + p * math.sin(p) / 4


def Phi(p):
    return -p**4 / 48 + 11 * p**6 / 1440 if p < 3e-2 else 0.5 * (1 + math.sin(p)**2 / 2 - math.cos(p) - p * math.sin(p))


def dV_matter(n, W, gam=2):
    return gs_ * kin(n, gs_ * W, gam)[1] - GOM**2 * n * n / (q * q * W**3)


def residual(n, W, placement):
    g = (1 - W * W / W0**2)**2
    x = eps(n, W) / rc
    if placement == 'scale':
        d = 2 * g * x
        if d > 2:
            return np.nan, None
        p = 2 * math.asin(math.sqrt(d / 2))
        Sig = 1 - D(p) / g**2
    else:
        disc = 1 - 4 * (1 - g) * x
        if disc < 0:
            return np.nan, None
        d = 4 * x / (1 + math.sqrt(disc))      # sheet 1 + continuation up to the fold (d <= 2 required)
        if d > 2:
            return np.nan, None
        p = 2 * math.asin(math.sqrt(d / 2))
        Sig = 1 - Phi(p)
    return (lam * W * (W * W - W0**2) * Sig + dV_matter(n, W)) / (lam * W0**3), p


# 2. parametrise by W > W0 (collapse pushes W up), solve for n
for placement in ('amp', 'scale'):
    rows = []
    for w in 1 + np.geomspace(1e-5, 1.0, 300):
        W = w * W0
        ns_ = np.geomspace(1, 4000, 500) * n0
        vals = [residual(n, W, placement)[0] for n in ns_]
        for i in range(len(ns_) - 1):
            a, b = vals[i], vals[i + 1]
            if np.isfinite(a) and np.isfinite(b) and np.sign(a) != np.sign(b):
                n = brentq(lambda z: residual(z, W, placement)[0], ns_[i], ns_[i + 1], xtol=1e-6 * n0)
                rows.append((w, n / n0, residual(n, W, placement)[1], (1 - w * w)**2, eps(n, W) / rc))
    arr = np.array(rows)
    if placement == 'amp':
        k = int(arr[:, 1].argmax())
        out['amp'] = {'n_max_on_branch/n0 (fold)': float(arr[k, 1]), 'psi_there': float(arr[k, 2]),
                      'g_there': float(arr[k, 3]), 'eps/rho_c_there': float(arr[k, 4]), 'W/W0': float(arr[k, 0]),
                      'any_psi_near_pi': bool(arr[:, 2].max() > math.pi - 1e-2)}
    else:
        k = int(arr[:, 2].argmax())
        j = int(arr[:, 1].argmax())
        out['scale'] = {'psi_max': float(arr[k, 2]), 'n_at_psi_max/n0': float(arr[k, 1]),
                        'g_at_psi_max': float(arr[k, 3]), 'eps/rho_c_at_psi_max': float(arr[k, 4]),
                        'cs2_at_psi_max': (math.cos(arr[k, 2]) - 1) / 3,
                        'largest_n/n0_on_branch': float(arr[j, 1]), 'psi_there': float(arr[j, 2]),
                        'g_there': float(arr[j, 3]),
                        'any_psi_near_pi': bool(arr[:, 2].max() > math.pi - 1e-2)}
    print(placement, out[placement])

# 3. matching argument (OS, marginally bound): Schwarzschild T-region forbids dR/dtau = 0 at R < r_s
out['junction'] = ('Surface of a ball in vacuum Schwarzschild (E^2 = 1): (dR/dtau)^2 = r_s/R > 0 for all R; '
                   'inside r_s, r is timelike so R cannot turn around: any interior bounce at R < r_s needs a '
                   'non-vacuum exterior, impossible with gate = 0 (W = W0 exact) outside the matter.')
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
print(json.dumps(out['W_of_n_noBR'], indent=1))
