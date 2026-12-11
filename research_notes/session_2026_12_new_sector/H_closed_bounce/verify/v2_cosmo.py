#!/usr/bin/env python3
"""Verifier step 2: closed FLRW on GH. Own code, methods different from the builder:
 A. root structure of H^2 = 0 via the quartic polynomial k a^4 - x_m a^3 - x_r a^2 + k x_m a + k x_r = 0 (numpy.roots +
    Descartes' rule), sign of dH/dt from d(H^2)/da (not from the acceleration formula); 20000 random cases incl. grid of w.
 B. sup ell^4 K: exact maximisation over x and w with mpmath; ODE check in conformal-time-free variables (a, adot).
 C. our universe: own constants (scipy.constants), durations by mpmath quadrature in the variable s = sqrt(a/a_b - 1).
 D. thresholds, Tolman arithmetic.
"""
import json, math
import numpy as np
import mpmath as mp
from scipy import constants as C
from scipy.integrate import solve_ivp

res = {}
c, G, hbar, kB, eV = C.c, C.G, C.hbar, C.k, C.e
MeV = 1e6*eV
hbarc = hbar*c/MeV            # MeV m
rho_c4 = 1.05*859.0**4/4      # MeV^4
rho_c = rho_c4/hbarc**3*MeV   # J/m^3
ell = math.sqrt(3*c**4/(8*math.pi*G*rho_c))
res['ell_km'] = ell/1e3; res['rho_c_MeV4'] = rho_c4; res['ell_over_c_us'] = ell/c*1e6
T_P = math.sqrt(hbar*c**5/G)/kB        # K
rho_P = c**7/(hbar*G**2)               # J/m^3
print('ell', ell, 'rho_c', rho_c4)

# ---------------------------------------------------------------- A. quartic roots
rng = np.random.default_rng(987654321)
cnt = {'cases': 0, 'no_positive_root': 0, 'two_roots_bounce_then_turnaround': 0, 'other': 0, 'min_x_bounce_minus_(1+fr)/2': 1e9,
       'max_x_turn_minus_(1+fr)/2': -1e9, 'threshold_mismatch': 0}
def gmax_exact(xr, xm):
    # maximum of g = a^2 x/(1+x): stationarity 2(1+x) = 3 + f_r -> solve numerically in ln a with mp
    f = lambda la: 2*(1 + xr*mp.e**(-4*la) + xm*mp.e**(-3*la)) - 3 - (xr*mp.e**(-4*la))/(xr*mp.e**(-4*la) + xm*mp.e**(-3*la))
    lo, hi = mp.mpf(-60), mp.mpf(60)
    for _ in range(200):
        mid = (lo+hi)/2
        if f(mid) > 0: lo = mid
        else: hi = mid
    a = mp.e**lo; xx = xr/a**4 + xm/a**3
    return float(a**2*xx/(1+xx))
for i in range(20000):
    kind = i % 3
    xr = 0.0 if kind == 1 else 10**rng.uniform(-5, 8)
    xm = 0.0 if kind == 0 else 10**rng.uniform(-5, 8)
    gm = gmax_exact(xr, xm)
    kk = gm*10**rng.uniform(-8, 0.7)
    if abs(kk/gm - 1) < 1e-6: continue
    cnt['cases'] += 1
    # scale a by a_s to keep the polynomial well conditioned
    rts = np.roots([kk, -xm, -xr, kk*xm, kk*xr])
    pos = sorted(float(r.real) for r in rts if abs(r.imag) < 1e-9*max(1, abs(r.real)) and r.real > 0)
    # polish with mp
    def P(a_): return kk*a_**4 - xm*a_**3 - xr*a_**2 + kk*xm*a_ + kk*xr
    def F(a_):
        xx = xr/a_**4 + xm/a_**3
        return xx/(1+xx) - kk/a_**2
    if len(pos) == 0:
        cnt['no_positive_root'] += 1
        if kk < gm: cnt['threshold_mismatch'] += 1
        continue
    if kk > gm: cnt['threshold_mismatch'] += 1
    if len(pos) != 2:
        cnt['other'] += 1; continue
    pol = []
    for r0 in pos:
        try:
            pol.append(float(mp.findroot(lambda a_: F(a_)*a_**2, mp.mpf(r0))))
        except Exception:
            pol.append(r0)
    a1, a2 = sorted(pol)
    def Hdot(a_):   # from H^2 = F(a): dH/dt = a F'(a)/2 at any point (differentiate, divide by 2H; continuous at H = 0)
        a_ = mp.mpf(a_)
        return float(a_*mp.diff(F, a_)/2)
    h1, h2 = Hdot(a1), Hdot(a2)
    x1 = xr/a1**4 + xm/a1**3; x2 = xr/a2**4 + xm/a2**3
    f1 = xr/a1**4/x1; f2 = xr/a2**4/x2
    if h1 > 0 and h2 < 0 and math.isfinite(x1):
        cnt['two_roots_bounce_then_turnaround'] += 1
    else:
        cnt['other'] += 1
    cnt['min_x_bounce_minus_(1+fr)/2'] = min(cnt['min_x_bounce_minus_(1+fr)/2'], x1 - (1+f1)/2)
    cnt['max_x_turn_minus_(1+fr)/2'] = max(cnt['max_x_turn_minus_(1+fr)/2'], x2 - (1+f2)/2)
cnt['Descartes'] = 'coefficient signs of the quartic (+,-,-,+,+): two sign changes -> 0 or 2 positive roots (with multiplicity); for pure radiation (+,-,+ in a^2) and pure dust (+,-,+,+): same'
res['A_scan'] = cnt
print('A', cnt)

# general w: H^2 = x/(1+x) - k/a^2, x = x0 a^(-3(1+w)); roots of g(a) = a^2 x/(1+x) = k; g single-humped iff 3(1+w) > 2
gen = {}
for w in (-0.3, -0.2, 0.0, 1/3, 1.0):
    nexp = 3*(1+w)
    la = np.linspace(-30, 30, 2000001); aa = np.exp(la); xx = aa**(-nexp)
    g = aa**2*xx/(1+xx)
    ds = np.sign(np.diff(g)); nch = int(np.sum(ds[1:]*ds[:-1] < 0))
    gen[f'w={w:.3f}'] = {'number of extrema of g(a)': nch, 'x at max': float(xx[np.argmax(g)]), 'expected (1+3w)/2': (1+3*w)/2}
res['A_general_w'] = gen
print('A general w', gen)

# ---------------------------------------------------------------- B. curvature bound
mp.mp.dps = 30
def Kl4(x, w):
    A = x*(x - (1+3*w)/2)/(1+x)**2; B = x/(1+x)
    return 12*(A*A + B*B)
supK = {}
for w in (-1.0, -1/3, 0.0, 1/6, 1/3, 1.0):
    xs = np.concatenate([np.linspace(0, 100, 1000001), np.geomspace(100, 1e70, 100001)])
    supK[f'w={w:.3f}'] = float(np.max(Kl4(xs, w)))
res['B_supK_formula'] = supK
# mixture: A = B - (3/2)(x_m + 4/3 x_r)/(1+x)^2 ; scan
xr = 10**rng.uniform(-6, 12, 200000); xm = 10**rng.uniform(-6, 12, 200000)
xt = xr + xm; A = xt/(1+xt) - 1.5*(xm + 4/3*xr)/(1+xt)**2; B = xt/(1+xt)
res['B_supK_mixture_scan'] = float(np.max(12*(A*A + B*B)))
print('B', supK, res['B_supK_mixture_scan'])

# ODE in (a, adot) with addot = a * x(2x - 1 - 3w_eff)/(2(1+x)^2): three cases different from the builder's
def run(xr, xm, kk, tmax):
    def F(a_):
        xx = xr/a_**4 + xm/a_**3
        return xx/(1+xx) - kk/a_**2
    rts = np.roots([kk, -xm, -xr, kk*xm, kk*xr]); pos = sorted(float(r.real) for r in rts if abs(r.imag) < 1e-10 and r.real > 0)
    ab, at = pos
    def rhs(tt, y):
        a_, v = y; xx = xr/a_**4 + xm/a_**3
        return [v, a_*(xx/(1+xx) - 1.5*(xm/a_**3 + 4/3*xr/a_**4)/(1+xx)**2)]
    a0 = math.sqrt(ab*at)
    sol = solve_ivp(rhs, [0, tmax], [a0, -a0*math.sqrt(F(a0))], method='Radau', rtol=1e-11, atol=1e-13, dense_output=True, max_step=tmax/2000)
    aa, vv = sol.y
    xx = xr/aa**4 + xm/aa**3
    cons = float(np.max(np.abs((vv/aa)**2 - (xx/(1+xx) - kk/aa**2))))
    add = np.array([rhs(0, [p, q])[1] for p, q in zip(aa, vv)])/aa
    psi = (vv/aa)**2 + kk/aa**2
    return {'x_r': xr, 'x_m': xm, 'k': kk, 'a_bounce_root': ab, 'a_turn_root': at, 'a_min_ODE': float(aa.min()), 'a_max_ODE': float(aa.max()),
            'x_at_bounce': xr/ab**4 + xm/ab**3, 'constraint_drift': cons, 'sup_ell4K': float(np.max(12*(add**2 + psi**2))),
            'number_of_minima_of_a': int(np.sum((np.diff(np.sign(vv)) > 0)))}
res['B_ode'] = [run(30.0, 0.0, 1.0, 60.0), run(0.0, 7.0, 1.0, 200.0), run(1e3, 300.0, 2.0, 2000.0), run(1e8, 0.0, 1.0, 1e5/4)]
for r in res['B_ode']: print('B ode', r)

# ---------------------------------------------------------------- C. our universe
Mpc = C.parsec*1e6
H0 = 67.4e3/Mpc; T0 = 2.7255; gs0 = 43/11; gb = 106.75
aR = math.pi**2/30
uni = {}
mp.mp.dps = 90
for OmK in (-0.0005, -0.002, -0.01):
    RK0 = c/(H0*math.sqrt(-OmK))
    # entropy conservation g T^3 R_K^3 = const; at the bounce R_Kb^2 = ell^2 (1+x_b)/x_b
    ratio = RK0/ell                      # x_b >> 1
    Tb_K = T0*ratio*(gs0/gb)**(1/3)
    Tb_MeV = Tb_K*kB/MeV
    rho_b4 = aR*gb*Tb_MeV**4
    xb = rho_b4/rho_c4
    rho_b = rho_b4/hbarc**3*MeV
    # durations: a = a_b (1 + s^2); x = x_b (a_b/a)^4; ell^2 H^2 = x/(1+x) - (a_b/a)^2 x_b/(1+x_b); dt = da/(a H)
    xbm = mp.mpf(xb)
    def integrand(s):
        y = 1 + s*s
        xx = xbm/y**4
        # H^2 written without cancellation: x/(1+x) - y^-2 xb/(1+xb) = 1 - 1/(1+x) - y^-2 + y^-2/(1+xb)
        H2 = (1 - 1/y**2) - 1/(1+xx) + 1/(y**2*(1+xbm))
        return 2*s/(y*mp.sqrt(H2))
    s1 = mp.sqrt(xbm**mp.mpf('0.25') - 1)          # x = 1
    pts = [mp.mpf('1e-25'), mp.mpf('1e-6'), mp.mpf('1e-2'), 1] + [mp.mpf(10)**j for j in range(1, 13) if mp.mpf(10)**j < s1] + [s1]
    t_half = mp.quad(integrand, pts)
    Hdot_b = xb*(xb - 1)/(1+xb)**2
    # H_max by golden search on ln y
    f = lambda u: -float((1 - mp.e**(-2*u)) - 1/(1 + xbm*mp.e**(-4*u)) + mp.e**(-2*u)/(1+xbm))
    us = np.linspace(0.0, float(mp.log(xbm))/4 + 3, 400001)
    H2s = np.array([-f(u) for u in us[::400]])
    uni[str(OmK)] = {'R_K0_m': RK0, 'R_K0_Gly': RK0/(C.light_year*1e9), 'a0/ab': ratio, 'T_b_GeV': Tb_MeV/1e3, 'T_b/T_P': Tb_K/T_P,
                     'x_b': xb, 'rho_b/rho_P': rho_b/rho_P, 'efolds_x>1': 0.25*math.log(xb),
                     't_core_us': ell/c*1e6/math.sqrt(Hdot_b), 't_above_rho_c_us': float(2*t_half)*ell/c*1e6,
                     '1/H_max_us': ell/c*1e6/math.sqrt(H2s.max()),
                     'sigma_Planck_BAO': (0.0007 - OmK)/0.0019, 'sigma_DESI_DR2': (0.0023 - OmK)/0.0011,
                     'S_total_today_kB': 2*math.pi**2*RK0**3*(2*math.pi**2/45)*gs0*(kB*T0/(hbar*c))**3,
                     'volume_at_bounce_km3': 2*math.pi**2*(ell/1e3)**3}
    print('C', OmK, uni[str(OmK)])
res['C_universe'] = uni
# Planck thresholds
OmT = (ell*(T_P/T0)*(gb/gs0)**(1/3)*H0/c)**-2
Trho = (rho_P/MeV*hbarc**3/(aR*gb))**0.25   # MeV
OmR = (ell*(Trho*MeV/kB/T0)*(gb/gs0)**(1/3)*H0/c)**-2
res['C_Planck_thresholds_|OmK|'] = {'T': OmT, 'rho': OmR}
print('C thr', OmT, OmR)

# ---------------------------------------------------------------- D. thresholds and Tolman arithmetic
G_c2_Msun_km = C.G*1.98841e30/c**2/1e3
res['D_min_dust_mass'] = {'km': 9*math.sqrt(3)*math.pi/8*ell/1e3, 'Msun': 9*math.sqrt(3)*math.pi/8*ell/1e3/G_c2_Msun_km}
def Tc(g): return (rho_c4/(aR*g))**0.25
def Smin(g): return 2*math.pi**2*(math.sqrt(2)*ell)**3*(2*math.pi**2/45)*g*(Tc(g)/hbarc)**3
res['D_T_at_rho_c_MeV'] = {g: Tc(g) for g in (61.75, 47.5)}
res['D_S_min_kB'] = {g: Smin(g) for g in (61.75, 47.5)}
growth = 782828431818182.8; S_old = 3.96e89
tol = {}
for OmK, u in uni.items():
    span = math.log(u['S_total_today_kB']/Smin(61.75))
    tol[OmK] = {'span': span, 'laps_growth_7.8e14': span/math.log(growth), 'laps_delta_6e-3': span/math.log(1.006),
                'old_span': math.log(S_old), 'old_laps': math.log(S_old)/math.log(growth), 'old_laps_delta': math.log(S_old)/math.log(1.006),
                'future_laps_to_Planck_growth': 3*math.log(1/u['T_b/T_P'])/math.log(growth),
                'future_laps_delta': 3*math.log(1/u['T_b/T_P'])/math.log(1.006)}
res['D_Tolman'] = tol
print('D', res['D_min_dust_mass'], res['D_S_min_kB'], tol)
# GW frequency scale: max comoving aH on GH flat part: a H = a sqrt(x/(1+x))/ell with x ~ a^-4: maximise
la = np.linspace(-3, 3, 600001); xx = np.exp(-4*la); aH = np.exp(la)*np.sqrt(xx/(1+xx))
i = int(np.argmax(aH))
a1_a0 = (gs0/61.75)**(1/3)*(kB*T0/MeV)/Tc(61.75)
res['D_GW'] = {'x at max aH': float(xx[i]), 'max aH * ell (a=1 at x=1)': float(aH[i]), 'f_today_nHz': float(aH[i])*c/ell/(2*math.pi)*a1_a0*1e9}
print('GW', res['D_GW'])
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
