"""Independent re-derivation of key numbers in Frontiers 47/48/55/58/59/60.
Does NOT import any author module. Constants typed in from standard values.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import lambertw

G = 6.67430e-11; c = 2.99792458e8; hbar = 1.054571817e-34; Msun = 1.98847e30
MsunKM = G * Msun / c**2 / 1e3          # 1.4766 km
ell = 2.2017                             # km (given in BRIEF)
lP = math.sqrt(hbar * G / c**3); tP = lP / c; mP = math.sqrt(hbar * c / G)
yr = 3.15576e7

print("=== F48: global polymer drift and Cassini ===")
M1 = MsunKM
db = (ell / (2 * M1)) ** (1 / 3)
eps = math.sqrt(1 + db**2) - 1
db_max = math.sqrt((1 + 2.3e-5) ** 2 - 1)
l_max = 2 * M1 * db_max**3
print(f"delta_b(1Msun)={db:.4f} eps={eps:.4f} ratio_to_Cassini={eps/2.3e-5:.3e}")
print(f"delta_b,max={db_max:.3e}  l_poly,max={l_max*1e6:.3f} mm")
AU = 1.496e8
print(f"extra force eps*c^2/(2r) vs GM/r^2 at 1 AU: {eps*AU/(2*M1):.2e}")

print("\n=== F55: tunneling, today mass, frequency ===")
tU = 13.8e9 * yr
M_today = mP * math.sqrt(tU / (0.05 * tP))
rH = 2 * G * M_today / c**2
print(f"M_today={M_today:.3e} kg r_H={rH*1e3:.3f} mm f=c/(2 r_H)={c/(2*rH)/1e9:.1f} GHz")
tau10 = (10 * Msun / mP) ** 2 * tP / yr
print(f"tau_HR(10Msun)={tau10:.3e} yr")
M1GHz = c**3 / (4 * G * 1e9)  # c/(4GM/c^2)=1 GHz
print(f"M(1GHz)={M1GHz:.3e} kg, tau_BRV={0.05*(M1GHz/mP)**2*tP/yr:.3e} yr, /t_U={0.05*(M1GHz/mP)**2*tP/tU:.3e}")
# echoes
MeV = 1.602176634e-13
lQCD = hbar * c / (1400 * MeV)
for Ms in (62, 10, 2.7):
    Mm = Ms * MsunKM * 1e3
    tM = Mm / c
    for nm, d in (("lP", lP), ("lQCD", lQCD)):
        eps_ = d**2 / (16 * Mm**2)
        # r*(r) = r + 2M ln(r/2M -1); cavity from r0=2M(1+eps) to 3M
        dr = (3 * Mm + 2 * Mm * math.log(0.5)) - (2 * Mm * (1 + eps_) + 2 * Mm * math.log(eps_))
        print(f"  M={Ms} {nm}: dt_echo=2dr*/c={2*dr/c*1e3:.1f} ms  (8M ln(4M/d) est {8*tM*math.log(4*Mm/d)*1e3:.1f} ms)")

print("\n=== F59: airbag/Hayward inner horizon at a=0 ===")
Kth = 0.05 * 48 / ell**4


def S_gate(M, r, frac=0.05, p=4):
    Kt = frac * 48 / ell**4
    x = (48 * M * M / r**6) / Kt
    lx = p * math.log10(x)
    if lx > 300:
        return 1.0
    if lx < -300:
        return 0.0
    xp = 10 ** lx
    return xp / (1 + xp)


def f_air(M, r, frac=0.05, p=4):
    m = M * r**3 / (r**3 + 2 * M * ell**2 * S_gate(M, r, frac, p))
    return 1 - 2 * m / r


for Ms in (10, 62, 4.3e6, 6.5e9):
    M = Ms * MsunKM
    rs = np.geomspace(0.2 * ell, 0.95 * 2 * M, 4000)
    fv = np.array([f_air(M, r) for r in rs])
    roots = [brentq(lambda r: f_air(M, r), rs[i], rs[i + 1]) for i in range(len(rs) - 1) if fv[i] * fv[i + 1] < 0]
    out = []
    for r0 in roots:
        h = 1e-6 * r0
        kap = abs((f_air(M, r0 + h) - f_air(M, r0 - h)) / (2 * h)) / 2
        out.append((r0, kap * M, 1 / (kap * M)))
    lo_author = 0.3 * (2 * M * ell**2) ** (1 / 3)
    print(f"  M={Ms:.3g} Msun: inner roots (km, kappa_- M, tau/M) = {[(round(a,4), f'{b:.3g}', f'{c_:.3g}') for a,b,c_ in out]}; author scan start={lo_author:.3f} km -> missed={lo_author>min(roots) if roots else None}")

print("\n=== F59: K_max/K_dS for static gated metric ===")


def kretsch(M, r, frac, p, hayward_only=False):
    def f(rr):
        if hayward_only:
            return 1 - 2 * M * rr**2 / (rr**3 + 2 * M * ell**2)
        return f_air(M, rr, frac, p)
    h = 1e-4 * r
    f0, fp, fm = f(r), f(r + h), f(r - h)
    d1 = (fp - fm) / (2 * h); d2 = (fp - 2 * f0 + fm) / h**2
    return d2**2 + (2 * d1 / r) ** 2 + (2 * (1 - f0) / r**2) ** 2


KdS = 24 / ell**4
for Ms in (10, 62, 1000):
    M = Ms * MsunKM
    rs = np.geomspace(0.14, 4 * M, 20000)
    res = {"Hayward": max(kretsch(M, r, 0, 0, True) for r in rs) / KdS}
    for frac, p in ((0.05, 4), (0.05, 8), (0.2, 4), (0.01, 4), (0.05, 2)):
        res[f"frac{frac},p{p}"] = max(kretsch(M, r, frac, p) for r in rs) / KdS
    print(f"  M={Ms}: " + ", ".join(f"{k}={v:.3f}" for k, v in res.items()))

print("\n=== F59: Regge-Wheeler l=2 scattering (own solver) + echo first-pulse ===")


def r_of_rstar(rs):
    # r* = r + 2 ln(r/2 - 1), M=1
    return 2 * (1 + lambertw(np.exp(rs / 2 - 1)).real)


def rw(om, smin=-80.0, smax=600.0):
    def rhs(s, y):
        r = r_of_rstar(s)
        V = (1 - 2 / r) * (6 / r**2 - 6 / r**3)
        return [y[2], y[3], -(om * om - V) * y[0], -(om * om - V) * y[1]]
    ph = -om * smin
    y0 = [math.cos(ph), math.sin(ph), om * math.sin(ph), -om * math.cos(ph)]
    sol = solve_ivp(rhs, (smin, smax), y0, method="DOP853", rtol=1e-10, atol=1e-12, max_step=0.5)
    psi = sol.y[0, -1] + 1j * sol.y[1, -1]; dpsi = sol.y[2, -1] + 1j * sol.y[3, -1]
    # include leading 1/r correction: use local k = sqrt(om^2 - V)
    r = r_of_rstar(smax); V = (1 - 2 / r) * (6 / r**2 - 6 / r**3); k = math.sqrt(om * om - V)
    Ain = 0.5 * (psi + 1j / k * dpsi) * np.exp(1j * k * smax)
    Aout = 0.5 * (psi - 1j / k * dpsi) * np.exp(-1j * k * smax)
    return 1 / Ain, Aout / Ain


omR, omI = 0.37367, 0.08896
T, R = rw(omR)
print(f"  |T(omR)|^2={abs(T)**2:.4f} |R|^2={abs(R)**2:.4f}")
print(f"  R_wall code exp(-4 omM)={math.exp(-4*omR):.4f}; Boltzmann exp(-omega/(2T_H)) = exp(-4 pi omM)={math.exp(-4*math.pi*omR):.5f}; ratio={math.exp(-4*omR)/math.exp(-4*math.pi*omR):.1f}")
# spinning remnant a=0.67 (GW150914): omega~0.5326/M, m=2
a = 0.67; rp = 1 + math.sqrt(1 - a * a); rm = 1 - math.sqrt(1 - a * a)
OmH = a / (2 * rp); TH = (rp - rm) / (4 * math.pi * (rp**2 + a * a))
omK = 0.5326
print(f"  Kerr a=0.67: omega_tilde={omK-2*OmH:.4f}, T_H={TH:.4f}, R_Boltz=exp(-omt/(2TH))={math.exp(-(omK-2*OmH)/(2*TH)):.3f}")

# echo pipeline (same transfer-function model as author, own code)
om_grid = np.linspace(0.03, 1.2, 140)
TT = []; RR = []
for o in om_grid:
    t_, r_ = rw(float(o)); TT.append(t_); RR.append(r_)
TT = np.array(TT); RR = np.array(RR)
Nt, dt = 8192, 0.5
tg = np.arange(Nt) * dt
om = 2 * math.pi * np.fft.rfftfreq(Nt, d=dt)
band = (om >= om_grid[0]) & (om <= om_grid[-1])
Tf = np.where(band, np.interp(om, om_grid, TT.real) + 1j * np.interp(om, om_grid, TT.imag), 0)
Rf = np.where(band, np.interp(om, om_grid, RR.real) + 1j * np.interp(om, om_grid, RR.imag), 0)
H0 = (1 / (omI - 1j * (om - omR))) * np.exp(-1j * om * 20.0); H0[0] = 0
h0 = np.fft.irfft(H0, n=Nt)
A0 = np.max(np.abs(h0[(tg > 18) & (tg < 80)]))
Mm = 62 * MsunKM * 1e3
for nm, d in (("QCD", lQCD), ("Planck", lP)):
    eps_ = d**2 / (16 * Mm**2)
    L = (3 + 2 * math.log(0.5)) - (2 * (1 + eps_) + 2 * math.log(eps_))
    for lab, Rw in (("0.5", 0.5 * np.ones_like(om)), ("exp(-4w)", np.exp(-4 * om)), ("exp(-4 pi w)", np.exp(-4 * math.pi * om))):
        ph = np.exp(-2j * om * L)
        K = Tf * Rw * ph / (1 - Rf * Rw * ph)
        h1 = np.fft.irfft(H0 * K, n=Nt)
        w = (tg > 20 + 2 * L - 60) & (tg < 20 + 2 * L + 60)
        A1 = np.max(np.abs(h1[w]))
        print(f"  {nm} L/M={L:.1f}  Rwall={lab:12s} A1/A0={A1/A0:.4f}  ETx200={200*A1/A0:.2f}  O5x25={25*A1/A0:.3f}")

print("\n=== F58: annihilation vs unitarity, ADM ===")
GD = 3000.0; mW = 0.35; mchi = 0.94
alpha = GD * mW**2 / (4 * math.pi)
sv_pert = math.pi * alpha**2 / mchi**2
GeV2_to_cm3s = 0.3894e-27 * c * 100
for v in (0.3, 0.5):
    sv_u = 4 * math.pi / (mchi**2 * v)   # sigma_ann <= pi/k^2, k = mu v_rel, mu=m/2
    print(f"  alpha_D={alpha:.2f} sv_pert={sv_pert:.0f} GeV^-2 ({sv_pert*GeV2_to_cm3s:.2e} cm^3/s); unitarity(v_rel={v})={sv_u:.1f} GeV^-2 -> overshoot x{sv_pert/sv_u:.0f}; Omega_sym/Omega_DM ~ 3e-26/sv_u = {3e-26/(sv_u*GeV2_to_cm3s):.1e}")
Oc, Ob = 0.1200, 0.02237
print(f"  ADM: (mchi/mp)/(Oc/Ob) = {(mchi/0.93827)/(Oc/Ob):.4f}; needed eta ratio = {(Oc/Ob)/(mchi/0.93827):.3f}")
# s-wave scattering length, strong repulsive Yukawa: a ~ [ln(2 alpha mu/mW) + 2 gamma_E]/mW
mu = mchi / 2
for lab, a_ in (("ln only", math.log(2 * alpha * mu / mW) / mW), ("ln+2gammaE", (math.log(2 * alpha * mu / mW) + 2 * 0.5772) / mW)):
    sig = 4 * math.pi * a_**2 * 0.3894e-27
    print(f"  s-wave hard-core est ({lab}): a={a_:.1f}/GeV sigma/m={sig/(mchi*1.783e-24):.2f} cm^2/g; k a at 4000 km/s={mu*4000/3e5*a_:.3f}")

print("\n=== F60: CIB line-of-sight, transients ===")
Mpc = 3.0857e24; H0 = 67.7e5 / Mpc; Om = 0.31
rho_dm = 0.26 * 3 * H0**2 / (8 * math.pi * 6.674e-8)  # g/cm^3
Mg = 2.77e26  # g
E = Mg * (c * 100) ** 2
fpk = 365e9
ndot = rho_dm / (Mg * tU)
print(f"  E={E:.3e} erg, ndot={ndot*Mpc**3*yr:.3e} Mpc^-3 yr^-1")
z = np.linspace(0, 5, 5001)
Hz = H0 * np.sqrt(Om * (1 + z) ** 3 + 1 - Om)
x = 353e9 * (1 + z) / fpk
spec = 4 / fpk * x**2 * np.exp(-2 * x)
I = np.trapz((c * 100) / (4 * math.pi) * ndot * E * spec / ((1 + z) * Hz), z) / 1e-17
print(f"  I_353(f=1,eta=1)={I:.3e} MJy/sr -> f_PBH<= {0.13/I:.2e} (eta=1), {0.13/(0.1*I):.2e} (eta=0.1)")
V = 4 / 3 * math.pi * 4000**3
nd = ndot * Mpc**3 * yr
for name, fsky, yrs, finst in (("Planck", 1.0, 1, 1.5e-6), ("SPT-3G", 0.036, 1, 4.6e-5), ("CMB-S4", 0.5, 5, 5e-4)):
    print(f"  {name}: f_PBH(author f_sky)={3/(nd*V*fsky*yrs):.2e}; with instantaneous coverage {finst:.1e}: {3/(nd*V*finst*yrs):.2e} (factor {fsky/finst:.1e})")
