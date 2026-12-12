#!/usr/bin/env python3
"""Independent check of the repulsive-Yukawa scattering numbers (claims 2.1, 2.2).

Method differs from the repo (which integrates u'' with DOP853 and reads the phase at x=22):
  A) variable-phase (Calogero) equation for delta_l(x), any l, LSODA;
  B) zero-energy scattering length from the Riccati form a'(x) = beta e^{-x}/x * (x - a)^2 (l=0, k->0);
  C) analytic first + second Born for the scattering length: a = beta/m * (1 - beta/2 + ...), beta = 2 mu alpha / m.
Units: x = m_med * r, q = k/m_med, beta = 2 mu alpha/m_med.
"""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import spherical_jn, spherical_yn

HBARC_CM = 1.973269804e-14  # GeV cm
C_KMS = 299792.458

def phase_shift(l, beta, q, xmax=40.0):
    # Calogero: delta' = -(U/q) [cos(delta) jhat_l(qx) - sin(delta) nhat_l(qx)]^2, U = beta e^{-x}/x, jhat = qx j_l, nhat = qx y_l
    def rhs(x, d):
        z = q * x
        jh = z * spherical_jn(l, z); nh = z * spherical_yn(l, z)
        return [-(beta * math.exp(-x) / x) / q * (math.cos(d[0]) * jh - math.sin(d[0]) * nh) ** 2]
    x0 = 1e-8 if l == 0 else max(1e-8, 0.05 * l / q)   # below this j_l^2 is negligible and y_l overflows
    if x0 >= xmax:
        return 0.0
    s = solve_ivp(rhs, (x0, xmax), [0.0], method="LSODA", rtol=1e-11, atol=1e-16)
    return float(s.y[0, -1])

def scattering_length_zero_energy(beta, xmax=45.0):
    # a(x): accumulated scattering length of the potential cut at x (units of 1/m_med)
    s = solve_ivp(lambda x, a: [beta * math.exp(-x) / x * (x - a[0]) ** 2], (1e-10, xmax), [0.0], method="LSODA", rtol=1e-12, atol=1e-18)
    return float(s.y[0, -1])

def sigma_total_cm2(beta, q, m_med_gev, lmax=0):
    tot = 0.0; per = []
    for l in range(lmax + 1):
        d = phase_shift(l, beta, q)
        per.append(d)
        tot += (2 * l + 1) * math.sin(d) ** 2
    return 4 * math.pi * tot / q**2 / m_med_gev**2 * HBARC_CM**2, per

out = {}
# --- chi-nucleon, W0-coupled (Paper 17): mu = m_chi m_N/(m_chi+m_N), m_W0 = 0.859 GeV, v = 220 km/s
m_chi, m_N, mW = 0.9385, 0.93892, 0.859
mu = m_chi * m_N / (m_chi + m_N)
v = 220.0 / C_KMS
rows = []
for g in (4.899857647908164, 8.0, 10.0, 13.0):
    alpha = 1.2 * g * g / (4 * math.pi)
    beta, q = 2 * mu * alpha / mW, mu * v / mW
    sig, per = sigma_total_cm2(beta, q, mW, lmax=1)
    a0 = scattering_length_zero_energy(beta)
    sig_a = 4 * math.pi * a0**2 / mW**2 * HBARC_CM**2
    born = 16 * math.pi * alpha**2 * mu**2 / mW**4 / (1 + (2 * q) ** 2) * HBARC_CM**2
    n_rock = sig * 3.8e5 / 1.67377e-24
    rows.append(dict(g_NW=g, alpha_eff=alpha, beta=beta, q=q, sigma_var_phase_cm2=sig, sigma_4pi_a2_cm2=sig_a, sigma_born_cm2=born,
                     delta0=per[0], delta1=per[1], N_rock=n_rock, a_fm=a0 / mW * 0.1973269804))
    print("g=%.3f alpha=%.4f beta=%.3f  sigma(var.phase)=%.4e  4pi a^2=%.4e  Born=%.4e  p-wave/s-wave=%.1e  N_rock=%.0f  a=%.3f fm" % (
        g, alpha, beta, sig, sig_a, born, 3 * math.sin(per[1])**2 / math.sin(per[0])**2, n_rock, rows[-1]["a_fm"]))
out["chi_nucleon_W0"] = rows
# --- Born control alpha = 1e-3
alpha = 1e-3; beta, q = 2 * mu * alpha / mW, mu * v / mW
sig, _ = sigma_total_cm2(beta, q, mW, lmax=0)
born = 16 * math.pi * alpha**2 * mu**2 / mW**4 / (1 + (2 * q) ** 2) * HBARC_CM**2
a0 = scattering_length_zero_energy(beta)
print("Born control alpha=1e-3: exact=%.6e born=%.6e rel diff=%.6f%%;  beta=%.6e (second Born predicts sigma ratio 1-beta => %.6f%%); a/a_Born-1=%.6e vs -beta/2=%.6e" % (
    sig, born, 100 * (born - sig) / born, beta, 100 * beta, a0 / beta - 1, -beta / 2))
out["born_control"] = dict(alpha=alpha, sigma_exact_cm2=sig, sigma_born_cm2=born, rel_diff=(born - sig) / born, beta=beta,
                           a_over_aBorn_minus_1=a0 / beta - 1, second_born_prediction=-beta / 2)
# smaller alpha: the difference must scale linearly with alpha if it is physics (2nd Born), not numerical noise
for al in (1e-4, 1e-5):
    b = 2 * mu * al / mW
    a0 = scattering_length_zero_energy(b)
    print("  alpha=%.0e: sigma_exact/sigma_Born - 1 = %.4e ; -beta = %.4e" % (al, (a0 / b) ** 2 - 1, -b))
    out["born_control_alpha_%g" % al] = dict(ratio_minus_1=(a0 / b) ** 2 - 1, minus_beta=-b)

# --- chi-chi self scattering through W_D at G_D = 3000 GeV^-2: how many partial waves matter at Bullet velocity?
rows = []
for m_mev in (1.0, 10.0, 100.0, 150.0, 200.0, 300.0, 350.0, 450.0):
    m = m_mev / 1000.0
    gD2 = 3000.0 * m * m; alphaD = gD2 / (4 * math.pi)
    mu2 = 0.5 * m_chi
    for vk in (30.0, 4000.0):
        q = mu2 * vk / C_KMS / m; beta = 2 * mu2 * alphaD / m
        lmax = 0 if q < 0.02 else int(min(60, 6 + 3 * q * 12))
        ds = [phase_shift(l, beta, q) for l in range(lmax + 1)]
        s_l0 = 4 * math.pi * math.sin(ds[0]) ** 2 / q**2
        s_tot = 4 * math.pi * sum((2 * l + 1) * math.sin(d) ** 2 for l, d in enumerate(ds)) / q**2
        # transfer cross-section for distinguishable particles: sigma_T = 4pi/k^2 sum (l+1) sin^2(d_{l+1}-d_l)
        s_T = 4 * math.pi * sum((l + 1) * math.sin(ds[l + 1] - ds[l]) ** 2 for l in range(len(ds) - 1)) / q**2 if lmax > 0 else s_l0
        conv = HBARC_CM**2 / m**2 / (m_chi * 1.78266192e-24)
        rows.append(dict(m_WD_MeV=m_mev, g_D=math.sqrt(gD2), alpha_D=alphaD, v_kms=vk, q=q, beta=beta, lmax=lmax,
                         sigma_l0_over_m=s_l0 * conv, sigma_tot_over_m=s_tot * conv, sigma_T_over_m=s_T * conv))
        print("m_WD=%5.0f MeV g_D=%6.2f alpha_D=%7.3f v=%4.0f q=%.4f beta=%.2f lmax=%d  sigma/m [cm2/g]: l=0 only %.3e | all l total %.3e | transfer %.3e" % (
            m_mev, math.sqrt(gD2), alphaD, vk, q, beta, lmax, s_l0 * conv, s_tot * conv, s_T * conv))
out["chi_chi_WD_GD3000"] = rows
json.dump(out, open("my_yukawa_scattering_results.json", "w"), indent=1)
