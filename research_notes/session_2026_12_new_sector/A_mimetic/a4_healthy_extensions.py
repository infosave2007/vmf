"""Candidate A, step 4: can extra operators cure the mimetic gradient instability without a new number?

Unitary gauge phi = t, delta N = 0 (mimetic constraint), N_i = d_i psi, h_ij = a^2 e^{2 zeta} delta_ij, M = 1.
Base: L2 = a^3[-3 zd^2 + B/2 dK^2] - 2 a k^2 zd psi + a k^2 z^2, dK = 3 zd + k^2 psi/a^2, B = F''(K).
Extra quadratic operators (unitary-gauge EFT; covariant versions are built from phi_mu, phi_mu nu, R):
  sigma/2 (D_i K)^2      -> a^3 sigma/2 (k/a)^2 dK^2           (scalar only; covariant: (d_mu box phi)^2 projected)
  mu dK dR3              -> a^3 mu dK dR,   dR = 4 k^2 z / a^2 (scalar only at quadratic order if written as mu (K-Kbar) R3 - total)
  kappa/2 (R3)^2         -> a^3 kappa/2 dR^2                      (scalar only at quadratic order)
  c3 sqrt(h) R3 coefficient change (1+c3) -> also multiplies tensor gradient energy: c_T^2 = 1 + c3.
"""
import json
import sympy as sp

a, k, B, sig, mu, kap, c3 = sp.symbols('a k B sigma mu kappa c3', real=True)
z, zd, ps = sp.symbols('z zd psi', real=True)
dK = 3 * zd + k**2 * ps / a**2
dR = 4 * k**2 * z / a**2
L2 = (a**3 * (-3 * zd**2 + B / 2 * dK**2) - 2 * a * k**2 * zd * ps + (1 + c3) * a * k**2 * z**2
      + a**3 * (sig / 2 * k**2 / a**2 * dK**2 + mu * dK * dR + kap / 2 * dR**2))
psol = sp.solve(sp.diff(L2, ps), ps)[0]
Lr = sp.expand(sp.simplify(L2.subs(ps, psol)))
# general form: a^3 [A zd^2 + 2 C z zd - W z^2]; the z zd cross term integrates by parts into z^2 (time-dependent)
A = sp.simplify(sp.diff(Lr, zd, 2) / 2 / a**3)
C = sp.simplify(sp.diff(Lr, zd, z) / 2 / a**3)
W = sp.simplify(-sp.diff(Lr, z, 2) / 2 / a**3)
res = {'A_kinetic': str(A), 'cross_C': str(C), 'W_gradient_(L=-a^3 W z^2)': str(W)}
# no-mixing case mu=0, c3=0:
A0 = sp.simplify(A.subs({mu: 0, c3: 0}))
W0 = sp.simplify(W.subs({mu: 0, c3: 0}))
res['mu=0: A'] = str(A0)
res['mu=0: W'] = str(sp.expand(W0))
# with our F: B = (2/3)(1 - 1/cos psi) <= 0 on sheet 1 -> A0 at sigma = 0 is > 0; W0 = -k^2/a^2 + 8 kappa(-)...
x = sp.symbols('x', positive=True)
res['comment'] = ('W0 = -(k/a)^2 - 8 kappa (k/a)^4 for sigma-free part: the k^2 term has the wrong sign for every B, sigma; '
                  'only kappa < 0 (k^4) or c3 < -1 flips it. c3 < -1 gives c_T^2 = 1 + c3 < 0 (tensor gradient instability) '
                  'and |c_T - 1| < 1e-15 forbids any O(1) c3. kappa < 0 stabilises k/a > k_* = 1/sqrt(8|kappa|) only.')
# unstable band with kappa = -q/K_max^2 (q an O(1) number that the action does not fix)
q, Km = sp.symbols('q K_m', positive=True)
kstar = sp.sqrt(1 / (8 * q / Km**2))
res['k_star_with_kappa=-q/Kmax^2'] = str(sp.simplify(kstar))
# growth rate in the band at low density: A = 3/(2x) (from a1), omega^2 = -(k^2 - 8 q k^4/K^2)/A; max over k
kk = sp.symbols('kk', positive=True)
om2 = -(kk**2 - 8 * q * kk**4 / Km**2) / (3 / (2 * x))
kmax_rate = sp.solve(sp.diff(om2, kk), kk)
rate2 = sp.simplify(-om2.subs(kk, [r for r in kmax_rate if r != 0][0]))
res['max_growth_rate^2_in_band'] = str(rate2)
# H^2 = rho(1-x)/3 = (4/3)K^2 x (1-x)/3 -> rate/H
H2 = sp.Rational(4, 9) * Km**2 * x * (1 - x)
res['(max_rate/H)^2'] = str(sp.simplify(rate2 / H2))
res['numbers'] = {f'q={qq}': float(sp.sqrt(sp.simplify(rate2 / H2).subs({q: qq, x: 1e-40}))) for qq in [0.125, 1, 8]}
res['verdict'] = ('B (i.e. F) alone cannot help: W = -(k/a)^2 for any B. A k^4 term kappa = -q/K_max^2 stabilises '
                  'k/a > K_max/sqrt(8q) but q is a new number, and the band below grows at rate ~ H sqrt(3/(64 q)). '
                  'c3 (R3 coefficient) would need c3 < -1 => c_T^2 < 0. sigma/mu mixing: see scan below.')
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))

# ---------------- numerical scan: does any (sigma, mu, kappa) make all sub-Hubble modes healthy? ----------------
import numpy as np
Af = sp.lambdify((B, k, a, sig, mu, kap, c3), A, 'numpy')
Wf = sp.lambdify((B, k, a, sig, mu, kap, c3), W, 'numpy')
xs = np.concatenate([np.logspace(-8, -0.31, 60), 1 - np.logspace(-8, -0.31, 60)])   # both sheets
cosv = 1 - 2 * xs
Bv = (2 / 3) * (1 - 1 / cosv)
Kmv = 1.0
kgrid = np.logspace(-4, 3, 300) * Kmv                     # physical k/a in units of K_max
best = None
count_ok = 0
rng = np.random.default_rng(1)
samples = []
for sv in [-1, -0.1, -0.01, 0.0, 0.01, 0.1, 1, 10]:
    for mv in [0, 0.03, 0.1, 0.3, 1, 3]:
        for kv in [-10, -1, -0.1, -0.01, 0, 0.01, 0.1]:
            bad_ghost = 0; bad_grad = 0; tot = 0
            for Bi, xi in zip(Bv, xs):
                Hk = np.sqrt(4 / 9 * xi * (1 - xi)) + 1e-30
                kk = kgrid[kgrid > 3 * Hk]                       # sub-Hubble only
                Avals = Af(Bi, kk, 1.0, sv / Kmv**2, mv / Kmv, kv / Kmv**2, 0.0)
                Wvals = Wf(Bi, kk, 1.0, sv / Kmv**2, mv / Kmv, kv / Kmv**2, 0.0)
                bad_ghost += int(np.sum(Avals <= 0)); bad_grad += int(np.sum((Avals > 0) & (Wvals < 0)))
                tot += len(kk)
            samples.append({'sigma_Kmax2': sv, 'mu_Kmax': mv, 'kappa_Kmax2': kv, 'frac_ghost': bad_ghost / tot,
                            'frac_gradient': bad_grad / tot})
            if bad_ghost == 0 and bad_grad == 0:
                count_ok += 1
res['scan'] = {'n_points': len(samples), 'n_fully_healthy': count_ok,
               'best_5': sorted(samples, key=lambda d: d['frac_ghost'] + d['frac_gradient'])[:5],
               'base_mimetic(0,0,0)': [d for d in samples if d['sigma_Kmax2'] == 0 and d['mu_Kmax'] == 0 and d['kappa_Kmax2'] == 0][0]}
res['comment'] = ('k^2 part of W is -(1+c3) for sigma = 0, so the base theory and any B-only change are unstable; '
                  'sigma (D_i K)^2 together with mu dK dR3 adds +8 mu^2/sigma * y/(B+y) (y = sigma k^2/a^2) and kappa adds k^4. '
                  'Every healthy region needs at least one of sigma, mu, kappa = new dimensionless numbers times powers of K_max.')
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(res['scan'], indent=1))
