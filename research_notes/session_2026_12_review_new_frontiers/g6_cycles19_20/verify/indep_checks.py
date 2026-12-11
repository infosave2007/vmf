#!/usr/bin/env python3
"""Independent re-computation (no imports from verification/) for g6 F93,F97-F106."""
import math
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from scipy.optimize import minimize_scalar, brentq

print("=== F106 Slater Coulomb exchange ===")
e2 = 1.439964  # MeV fm
r0_n = (3.0 / (4.0 * math.pi * 0.16)) ** (1 / 3)
pref = 0.75 * (9.0 / (4.0 * math.pi ** 2)) ** (1 / 3)
for r0 in (r0_n, 1.16, 1.2, 1.225):
    print(f"  r0={r0:.4f} fm c_ex={pref*e2/r0:.4f} MeV")
cex = pref * e2 / r0_n


def ex(Z, A):
    return cex * Z ** (4 / 3) / A ** (1 / 3)  # binding gain


# Q_alpha = B(d)+B(alpha)-B(p); exchange part, without alpha's own term and with it
for Z, A in ((118, 294), (116, 290), (112, 286), (120, 299)):
    dq = ex(Z - 2, A - 4) - ex(Z, A)
    dq_a = dq + ex(2, 4)
    print(f"  dQ_ex({A},{Z}) = {dq:+.4f} MeV (with alpha term {dq_a:+.4f})")
print("  ~constant shift dQ ~ -(4/3)c Z^{1/3}*2/A^{1/3}+... -> pure bias removal")

print("=== F100 kinematics ===")
c = 299792.458
for name, A in (("Si28", 27.977), ("Ar40", 39.962), ("Xe131", 130.905)):
    mT = A * 0.931494
    mchi = 0.9385
    mu = mchi * mT / (mchi + mT)
    for v in (544 + 232, 776.0):
        er = 2 * mu ** 2 * (v / c) ** 2 / mT * 1e6
        print(f"  {name} v={v:.0f} E_Rmax={er:.4f} keV")

print("=== F101 Sidak look-elsewhere ===")
pg = norm.sf(5.0)
for N in (1, 100, 1000, 10000):
    pl = 1 - (1 - pg) ** (1 / N)
    print(f"  N={N} p_glob={pg:.3e} p_loc={pl:.3e} Z_loc={norm.isf(pl):.4f}")

print("=== F104 dark photon g-2 (Pospelov 2009) ===")
alpha = 1 / 137.036
mmu = 105.6584


def damu(mA, eps):
    f = lambda z: 2 * mmu ** 2 * z * (1 - z) ** 2 / (mmu ** 2 * (1 - z) ** 2 + mA ** 2 * z)
    return alpha * eps ** 2 / (2 * math.pi) * quad(f, 0, 1)[0]


for mA in (150., 350.):
    for eps in (1e-8, 1e-4):
        print(f"  mA={mA} eps={eps:g} da_mu={damu(mA, eps):.3e}")
print(f"  q2min = 4 m_chi^2 = {4*0.9385**2:.4f} GeV^2 ; kinematic max (mB-mK)^2 = {(5.27934-0.493677)**2:.3f}")

print("=== F105 Kerr-Hayward horizon threshold ===")
G = 6.67430e-11; cl = 299792458.0; Msun = 1.98847e30
hbarc = 197.3269804  # MeV fm
W0, lam = 859.0, 1.05
rho_c = lam / 4 * W0 ** 4  # MeV^4
rho_SI = rho_c / hbarc ** 3 * 1e45 * 1.602176634e-13 / cl ** 2  # MeV/fm^3 -> kg/m^3
ell = math.sqrt(3 * cl ** 2 / (8 * math.pi * G * rho_SI))
MkmSun = G * Msun / cl ** 2 / 1e3
print(f"  rho_c={rho_c:.4e} MeV^4 ell={ell/1e3:.4f} km  M_sun={MkmSun:.4f} km")


def dmin(M, a):
    lt = ell / 1e3 / (M * MkmSun)
    q = 2 * lt ** 2
    D = lambda r: r * r - 2 * r ** 3 / (r ** 3 + q) * r + a * a
    res = minimize_scalar(D, bounds=(0.05, 2.5), method="bounded", options={"xatol": 1e-12})
    return res.fun


# non-rotating M_crit
Mc = brentq(lambda M: dmin(M, 0.0), 0.5, 5.0)
print(f"  M_crit(a=0) = {Mc:.4f} Msun")
for a in (0.69, 0.8, 0.82, 0.85, 0.88, 0.92):
    print(f"  M=4.8 a={a}: Delta_min={dmin(4.8, a):+.4f}")
a_thr = brentq(lambda a: dmin(4.8, a), 0.5, 0.99)
print(f"  a_threshold(4.8 Msun) = {a_thr:.4f}")
for M in (3.0, 6.0, 10.0, 20.0):
    try:
        print(f"  M={M} a_thr={brentq(lambda a: dmin(M, a), 0.01, 0.9999):.4f}")
    except ValueError:
        print(f"  M={M} no threshold <1")
# Starobinsky low-frequency factor
fs = lambda l, s: (math.factorial(l - s) * math.factorial(l + s) / (math.factorial(2 * l) * np.prod(range(1, 2 * l + 2, 2)))) ** 2
print(f"  Starobinsky ratio s=2/s=0 (l=2) = {fs(2,2)/fs(2,0):.2f}")
pt = lambda x: 1.38 * x ** 12 * math.exp(-3.4 * (1 - x))
print(f"  PT envelope a=0.88:{pt(0.88):.4f} 0.95:{pt(0.95):.4f} 0.99:{pt(0.99):.4f}")
for z in (0.045, 0.198):
    print(f"  Z={z} -> R_max={1/math.sqrt(1+z):.4f}")

print("=== F99 independent 1D dielectric haloscope (Millar et al 2017) ===")
f0 = 12.8153e9
lam0 = cl / f0
epsd = 24.0 * (1 - 1j * 1e-5)
nd = np.sqrt(epsd)
dd = lam0 / (2 * np.sqrt(24.0))


def boost(f, gaps):
    """Mirror at z=0, regions: gap,disk,...,gap,disk, then vacuum. E = A e^{ikn(z-zl)}+B e^{-ikn(z-zl)} - E0/eps."""
    k = 2 * np.pi * f / cl
    regs = []
    for g in gaps:
        regs.append((1.0 + 0j, g)); regs.append((epsd, dd))
    regs.append((1.0 + 0j, None))
    M = len(regs)
    nunk = 2 * M
    Amat = np.zeros((nunk, nunk), complex); b = np.zeros(nunk, complex)
    row = 0
    # mirror: A0+B0 - 1/eps0 = 0
    Amat[row, 0] = 1; Amat[row, 1] = 1; b[row] = 1 / regs[0][0]; row += 1
    for j in range(M - 1):
        epsj, dj = regs[j]; nj = np.sqrt(epsj); ph = np.exp(1j * k * nj * dj)
        epsk = regs[j + 1][0]; nk = np.sqrt(epsk)
        # E continuity: A_j ph + B_j/ph - 1/eps_j = A_k + B_k - 1/eps_k
        Amat[row, 2 * j] = ph; Amat[row, 2 * j + 1] = 1 / ph
        Amat[row, 2 * (j + 1)] = -1; Amat[row, 2 * (j + 1) + 1] = -1
        b[row] = 1 / epsj - 1 / epsk; row += 1
        # H continuity: n_j(A ph - B/ph) = n_k(A_k - B_k)
        Amat[row, 2 * j] = nj * ph; Amat[row, 2 * j + 1] = -nj / ph
        Amat[row, 2 * (j + 1)] = -nk; Amat[row, 2 * (j + 1) + 1] = nk; row += 1
    # no incoming wave in last region
    Amat[row, 2 * (M - 1) + 1] = 1; b[row] = 0
    sol = np.linalg.solve(Amat, b)
    return abs(sol[2 * (M - 1)]) ** 2


print(f"  control mirror only (no disks) via 1 empty gap: {boost(f0, []):.4f}")
for N in (1, 5, 10, 20, 40, 80):
    g = np.full(N, lam0 / 2)
    fs_ = np.linspace(f0 - 25e6, f0 + 25e6, 21)
    vals = [boost(x, g) for x in fs_]
    print(f"  N={N} uniform lambda/2 gaps: beta2(f0)={boost(f0,g):.1f} mean50MHz={np.mean(vals):.1f} min={np.min(vals):.1f} 4N^2={4*N*N}")
g20 = np.full(20, lam0 / 2)
ff = np.linspace(f0 - 400e6, f0 + 400e6, 801)
bb = np.array([boost(x, g20) for x in ff])
half = ff[bb > bb.max() / 2]
print(f"  N=20 peak={bb.max():.1f} FWHM={(half.max()-half.min())/1e6:.0f} MHz")
for sh in (0.05e-3, 0.1e-3, 0.2e-3):
    vals = [boost(x, g20 + sh) for x in np.linspace(f0 - 25e6, f0 + 25e6, 21)]
    print(f"  coherent gap shift {sh*1e6:.0f} um: mean50={np.mean(vals):.1f}")
rng = np.random.default_rng(1)
for sig in (25e-6, 100e-6):
    ms = []
    for _ in range(40):
        gp = g20 + rng.normal(0, sig, 20)
        ms.append(np.mean([boost(x, gp) for x in np.linspace(f0 - 25e6, f0 + 25e6, 11)]))
    print(f"  random jitter {sig*1e6:.0f} um: mean retention {np.mean(ms)/np.mean([boost(x,g20) for x in np.linspace(f0-25e6,f0+25e6,11)]):.3f}")

print("=== F99 power and radiometer ===")
hbar_evs = 6.582119569e-16
eV4_to_Wm2 = 1.602176634e-19 * (1 / hbar_evs) / (hbarc * 1e-15 * 1e6 / 1e6 * 1e0) ** 0  # placeholder
hbarc_evm = 1.973269804e-7
eV4_to_Wm2 = 1.602176634e-19 / hbar_evs / hbarc_evm ** 2
Tesla = 195.35  # eV^2 (Heaviside-Lorentz)
rho = 0.3e9 * (1.973269804e-5) ** 3  # eV^4
ma = 2 * math.pi * 6.582119569e-16 * f0  # eV
fa = 5.691e-6 * 1e12 / (ma * 1e6)  # GeV: m_a[ueV]*f_a[GeV]=5.691e12 -> f_a=5.691e12/m_a[ueV]
fa = 5.691e12 / (ma * 1e6)
for Cag, rr, lbl in ((1.0, 1.0, "C=1,rho0.3"), (0.75, 1.0, "DFSZ C=0.75 rho0.3"), (0.75, 1.5, "DFSZ rho0.45")):
    g = alpha / (2 * math.pi * fa * 1e9) * Cag  # eV^-1
    P = g ** 2 * (10 * Tesla) ** 2 * rho * rr / ma ** 2 * eV4_to_Wm2
    print(f"  m_a={ma*1e6:.2f} ueV f_a={fa:.3e} GeV {lbl}: P0/A(beta2=1,10T)={P:.3e} W/m^2")
kB = 1.380649e-23
h = 6.62607015e-34
T_sq = h * f0 / kB / 10 ** 0.45
print(f"  T_SQL=hf/k={h*f0/kB:.3f} K; with 4.5 dB squeezing T_eff={T_sq:.3f} K")
P = 1.72e-27 * 1567
dnu = f0 / 1e6
t = (5 * kB * T_sq / P) ** 2 * dnu  # SNR=5? (Dicke) -- checks reader's form
print(f"  P(beta2=1567)={P:.3e} W ; dnu_a={dnu:.0f} Hz ; t_step(SNR5, Teff sq)={t:.3e} s ; 26 steps={26*t/86400:.1f} d")
for T in (h * f0 / kB,):
    t2 = (5 * kB * T / P) ** 2 * dnu
    print(f"  without squeezing t_step={t2:.3e} s, 26 steps={26*t2/86400:.1f} d")
# SPD: photon rate
eta = 0.7
rs = eta * P / (h * f0)
for rdc in (1e-4, 1e-2, 1.0, 100.0):
    # 5 sigma Poisson-ish: S*t / sqrt(B t) = 5 -> t = 25 B/S^2 (B dominated) or 25/S (signal dominated)
    t = 25 * (rs + rdc) / rs ** 2
    print(f"  SPD Rdc={rdc:g} Hz: signal rate={rs:.3e}/s t_step(5sig)={t:.1f} s 26 steps={26*t/86400:.4f} d")
