"""Verifier V1 (independent code): scales, rho_m(H) curves of both placements, amp fold via an
(ln a, H) integration with H as the dynamical variable (not psi), time-dependent gate along W(T).

Method differs from the builder: the gated sector is treated as a fluid with
rho_f(chi) = chi f'(chi) - f(chi), chi = 3H (sign irrelevant, f even in chi on the branch used),
Friedmann 3H^2 = rho_m + rho_f, and H-dot from differentiating the constraint:
  Hdot = drho_m/dt / (6H - d rho_f/dH),   drho_f/dH = 3 chi f''(chi) * 3 ... (done numerically).
Units M^2 = 1, K_max = 1, rho_c = 4/3.
"""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

out = {}
# ---------- scales ----------
hbarc = 197.3269804
W0, lam = 859.0, 1.05
rc_MeV4 = lam * W0**4 / 4
G, c = 6.674e-8, 2.998e10
MeV_g = 1.78266192e-27
rc_gcm3 = rc_MeV4 / (hbarc * 1e-13)**3 * MeV_g
ell = math.sqrt(3 * c**2 / (8 * math.pi * G * rc_gcm3 * c**2)) * c / 1e5 if False else \
    math.sqrt(3 / (8 * math.pi * G * rc_gcm3)) * c / 1e5
Kmax = 1.5 / ell
out['scales'] = {'rho_c_MeV4': rc_MeV4, 'rho_c_g_cm3': rc_gcm3, 'ell_km': ell, 'K_max_per_km': Kmax}
rho4 = rc_gcm3 / 4
Msun = 1.989e33
out['M_min_fold_inside_horizon_Msun'] = math.sqrt(3 * c**6 / (32 * math.pi * G**3 * rho4)) / Msun
# Kretschmann of vacuum at r = ell in units K_max^4
for M in (2.5, 10, 100):
    rs = 2 * G * M * Msun / c**2 / 1e5
    out[f'Kretsch_vac_r=ell_{M}Msun_over_Kmax4'] = 12 * rs**2 / ell**6 / Kmax**4


# ---------- the CM function, written from s (not psi) ----------
def f_CM(s):   # Phi(s), real branch |s|<=1
    return 0.5 * (1 + s * s / 2 - math.sqrt(1 - s * s) - s * math.asin(s))


rc = 4.0 / 3.0


def rho_f(H, g, placement):
    """chi f' - f with chi = 3H, numerically differentiated (independent of builder algebra)."""
    chi = 3 * H
    if placement == 'amp':
        f = lambda x: g * rc * f_CM(x)
    else:
        f = lambda x: (rc / g) * f_CM(math.sqrt(g) * x)
    dCM = lambda x: 0.5 * (x - math.asin(x))          # Phi'(s), derived by hand
    if placement == 'amp':
        fp = g * rc * dCM(chi)
    else:
        fp = (rc / math.sqrt(g)) * dCM(math.sqrt(g) * chi)
    return chi * fp - f(chi)


def rho_m_of_H(H, g, placement):
    return 3 * H**2 - rho_f(H, g, placement)


# curve maxima on sheet 1 (s <= 1): amp
curves = {}
for g in (1e-4, 1e-2, 0.1, 0.3):
    Hs = np.linspace(1e-4, 1 / 3 - 1e-9, 4000)        # s = 3H/K <= 1
    rm = np.array([rho_m_of_H(h, g, 'amp') for h in Hs]) / rc
    curves[f'amp_g={g}'] = {'rho_m/rho_c at s=1 (psi=pi/2)': float(rm[-1]),
                            'monotone_on_sheet1': bool(np.all(np.diff(rm) > 0)),
                            'predicted_fold_1/(4(1-g))': 1 / (4 * (1 - g))}
    # sheet 2 continuation analytically in psi (check of builder closed form)
    psis = np.linspace(math.pi / 2, math.pi, 20001)
    r2 = (1 - g) * np.sin(psis)**2 / 4 + g * (1 - np.cos(psis)) / 2
    curves[f'amp_g={g}']['sheet2_max'] = float(r2.max())
    curves[f'amp_g={g}']['psi_at_max'] = float(psis[r2.argmax()])
    curves[f'amp_g={g}']['acos(-g/(1-g))'] = math.acos(-g / (1 - g))
    curves[f'amp_g={g}']['rho_at_psi_pi'] = float(r2[-1])
for g in (1e-3, 0.1, 1.0):
    Hmax = math.sqrt(rc / g / 12) * 0.999   # s_eff<=1 on sheet 1
    Hs = np.linspace(1e-4, Hmax, 50)
    rm = np.array([rho_m_of_H(h, g, 'scale') for h in Hs])
    # check H^2 = rho (1 - g rho/rho_c)/3
    resid = np.max(np.abs(3 * Hs**2 - rm * (1 - g * rm / rc)) / (3 * Hs**2))
    curves[f'scale_g={g}'] = {'max_rel_resid_LQC_law': float(resid)}
out['curves'] = curves


# ---------- direct integration in (ln a, H) through the amp fold, constant g, radiation ----------
def run_amp(g, x0=1e-4):
    rr0 = rc * x0

    def H_from(rm):          # contracting: H<0; solve 3H^2 - rho_f = rm on sheet 1
        return -brentq(lambda h: rho_m_of_H(h, g, 'amp') - rm, 1e-12, 1 / 3)

    def rhs(t, y):
        lna, H = y
        rm = rr0 * math.exp(-4 * lna)
        drm = -4 * H * rm
        e = 1e-7 * abs(H)
        hp = min(abs(H) + e, 1 / 3); hm = abs(H) - e
        dfdH = (rho_f(hp, g, 'amp') - rho_f(hm, g, 'amp')) / (hp - hm) * np.sign(H)
        return [H, drm / (6 * H - dfdH)]

    def stop(t, y):
        return abs(y[1]) - (1 / 3 - 1e-7)          # reached s = 1 (end of sheet 1)
    stop.terminal = True
    y0 = [0.0, H_from(rr0)]
    sol = solve_ivp(rhs, [0, 1e4], y0, rtol=1e-10, atol=1e-13, events=stop, max_step=0.5)
    lna, H = sol.y
    rm = rr0 * np.exp(-4 * lna)
    Hd = np.array([rhs(0, [a_, h_])[1] for a_, h_ in zip(lna, H)])
    return {'g': g, 'rho_m/rho_c_end_sheet1': float(rm[-1] / rc), 'H_end': float(H[-1]),
            '|Hdot|_start': float(abs(Hd[0])), '|Hdot|_end': float(abs(Hd[-1])),
            'note': 'sheet 1 ends at s=1 with finite Hdot; sheet 2 (psi>pi/2) continues until the fold'}


out['amp_sheet1_run'] = [run_amp(g) for g in (1e-3, 0.1)]


# sheet 2 and fold: use psi but with rho as clock (dpsi/drho = 1/(drho/dpsi)) to show Hdot ~ 1/sqrt(rho_f - rho)
def fold_scaling(g):
    pf = math.acos(-g / (1 - g))
    rhof = (1 - g) * math.sin(pf)**2 / 4 + g * (1 - math.cos(pf)) / 2
    res = []
    for d in (1e-2, 1e-4, 1e-6, 1e-8):
        # psi slightly below fold with rho = rhof(1-d)
        p = brentq(lambda q: (1 - g) * math.sin(q)**2 / 4 + g * (1 - math.cos(q)) / 2 - rhof * (1 - d), 1e-3, pf)
        drdp = math.sin(p) * ((1 - g) * math.cos(p) + g) / 2
        H = math.sin(p) / 3
        Hdot = (math.cos(p) / 3) * (-4 * H * rhof * (1 - d)) / drdp      # rho_m in rho_c units; K=1
        res.append({'1-rho/rho_fold': d, '|Hdot|': abs(Hdot), '|Hdot|*sqrt(d)': abs(Hdot) * math.sqrt(d)})
    return {'g': g, 'rho_fold/rho_c': rhof, 'scaling': res}


out['amp_fold_scaling'] = [fold_scaling(g) for g in (1e-4, 1e-2, 0.1)]

# ---------- amp: rho_rad/(g rho_c) identity; time-dependent g along W(T) (high-T, E included) ----------
cT = (4 * lam + 3 * (782.6 / W0)**2) / 24 + (938.918 / W0)**2 / 6
E = (782.6 / W0)**3 / (4 * math.pi)
T0 = W0 * math.sqrt(lam / (2 * cT))
out['T0'] = T0


def W_hT(T):
    # largest root of lam(W^2-W0^2) + 2cT T^2 - 3E T W = 0
    a, b, cc = lam, -3 * E * T, 2 * cT * T**2 - lam * W0**2
    d = b * b - 4 * a * cc
    return (-b + math.sqrt(d)) / (2 * a) if d >= 0 else 0.0


amp_t = {}
for gs in (25.25, 47.5, 61.75):
    ar = math.pi**2 / 30 * gs
    # find T where rho_m = rho_c * rho_fold(g(T)), with rho_m = a T^4 + U(W)
    def h(T):
        W = W_hT(T)
        g = (1 - W**2 / W0**2)**2
        rm = (ar * T**4 + lam / 4 * (W**2 - W0**2)**2) / rc_MeV4
        return rm - 1 / (4 * (1 - g))
    Tf = brentq(h, 100, 600)
    W = W_hT(Tf)
    g = (1 - W**2 / W0**2)**2
    amp_t[f'g*={gs}'] = {'T_fold_noBR_MeV': Tf, 'g_at_fold': g,
                         'bounce_needs_rho_rad<=0: rho_rad/(g rho_c) at T_fold': ar * Tf**4 / (g * rc_MeV4),
                         'rho_rad(T0)/rho_c': ar * T0**4 / rc_MeV4}
out['amp_fold_along_W(T)_no_backreaction'] = amp_t

# ---------- scale, no back-reaction: where would the bounce occur? (strengthening check) ----------
sc = {}
for gs in (25.25, 47.5, 61.75):
    ar = math.pi**2 / 30 * gs
    def h(T):
        W = W_hT(T)
        g = (1 - W**2 / W0**2)**2
        rm = (ar * T**4 + lam / 4 * (W**2 - W0**2)**2) / rc_MeV4
        return g * rm - 1.0            # psi = pi  <=> g rho_m = rho_c
    Ts = np.linspace(150, 1100, 2000)
    v = [h(T) for T in Ts]
    k = next((i for i in range(len(v) - 1) if v[i] < 0 <= v[i + 1]), None)
    if k is None:
        sc[f'g*={gs}'] = 'no crossing'
        continue
    Tb = brentq(h, Ts[k], Ts[k + 1])
    W = W_hT(Tb)
    g = (1 - W**2 / W0**2)**2
    sc[f'g*={gs}'] = {'T_bounce_noBR': Tb, 'g': g, 'rho_b/rho_c': 1 / g, 'W/W0': W / W0}
out['scale_bounce_if_W_had_no_backreaction'] = sc

json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
