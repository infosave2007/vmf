#!/usr/bin/env python3
"""Independent adversarial checks for group g1 (F46,49,51,52,53,54,56,57).
Does NOT call any author physics function; only hard-codes numbers read from the
committed JSONs / parameter dumps so the physics can be recomputed from scratch."""
import math
import numpy as np

HBARC = 197.3269804
rng = np.random.default_rng(1)
print("=" * 70)

# ---------------- F46: soft-clipper family THD -----------------------------
def thd(f, A, N=1 << 14, cyc=64):
    t = np.arange(N) / N
    y = f(A * np.sin(2 * np.pi * cyc * t))
    Y = np.abs(np.fft.rfft(y))
    fund = Y[cyc]
    harm = np.sqrt(sum(Y[k * cyc] ** 2 for k in range(2, N // (2 * cyc))))
    return 100 * harm / fund

print("F46 THD(%) at A=0.35 for x/(1+|x|^n)^(1/n), and tanh:")
for n in (1, 2, 3, 4, 6):
    print(f"  n={n}: {thd(lambda x: x / (1 + np.abs(x) ** n) ** (1 / n), 0.35):.4f}")
print(f"  tanh: {thd(np.tanh, 0.35):.4f}")
# same-peak-gain comparison: H3 vs tanh at equal 'onset' -> tanh is analytic (x^3 term)
print("  -> leading nonlinearity: n=1: x|x| (even-order-like |x| term), n=3: x|x|^3, tanh: x^3/3")

# ---------------- F49: kinetic S, nonrel. Fock estimates -------------------
n0 = 0.16
kF = (1.5 * math.pi ** 2 * n0) ** (1 / 3) * HBARC
Mst = 0.62 * 939.0
EF = math.hypot(kF, Mst)
S_kin = kF ** 2 / (6 * EF)
print("=" * 70)
print(f"F49 kF={kF:.1f} MeV, M*={Mst:.0f}, S_kin = kF^2/(6E_F*) = {S_kin:.2f} MeV (reader 18.05)")

gs, ms, gw, mw = 9.663486695025624, 500.0, 12.207573350244255, 782.6  # Bridge8 p60


def yukawa_exchange_per_A(g, m, kf, nu, n, sign):
    """Nonrelativistic Fock energy/A for V(q)=sign*g^2/(q^2+m^2), spin-isospin indep.
    E_x/A = -(1/nu)(1/2) n <V(|k-k'|)>_{FS x FS}; sign=-1 attractive (sigma), +1 (omega)."""
    N = 400000
    def sph(N):
        v = rng.normal(size=(N, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
        return v * (rng.random(N) ** (1 / 3))[:, None] * kf
    q2 = np.sum((sph(N) - sph(N)) ** 2, axis=1)
    avgV = sign * g * g * np.mean(1.0 / (q2 + m * m))  # MeV^-2
    return -(1.0 / nu) * 0.5 * (n * HBARC ** -3 * 1.0) * avgV * 1.0  # n in MeV^3


n_nat = n0 * HBARC ** 3
kF_s = kF
kF_p = (3 * math.pi ** 2 * n0) ** (1 / 3) * HBARC
for name, g, m, s in (("sigma", gs, ms, -1), ("omega", gw, mw, +1)):
    def ex(kf, nu):
        N = 400000
        v1 = rng.normal(size=(N, 3)); v1 /= np.linalg.norm(v1, axis=1)[:, None]
        v1 *= (rng.random(N) ** (1 / 3))[:, None] * kf
        v2 = rng.normal(size=(N, 3)); v2 /= np.linalg.norm(v2, axis=1)[:, None]
        v2 *= (rng.random(N) ** (1 / 3))[:, None] * kf
        q2 = np.sum((v1 - v2) ** 2, axis=1)
        avgV = s * g * g * np.mean(1.0 / (q2 + m * m))
        return -(1.0 / nu) * 0.5 * n_nat * avgV
    eS, eP = ex(kF_s, 4), ex(kF_p, 2)
    contact = -s * g * g / (m * m) * n_nat / 8
    print(f"  {name}: nonrel Fock E/A(SNM)={eS:+.1f} MeV (contact limit {contact:+.1f}); "
          f"J contrib = E_PNM-E_SNM = {eP - eS:+.1f} MeV")
print("  -> author's relativistic channel values: sigma J +30.40, omega J -17.07;"
      " reader's SNM E/A shifts +41.7/-26.2 => same order; saturation shifted by O(+15) MeV")

# ---------------- F51: interpolation of the f_DM bound ---------------------
print("=" * 70)
f5, f7, L5, L7 = 5.0, 7.0, 569.7, 870.8
lin = f5 + (f7 - f5) * (720 - L5) / (L7 - L5)
log = f5 + (f7 - f5) * (math.log(720) - math.log(L5)) / (math.log(L7) - math.log(L5))
print(f"F51 f_DM(Lambda=720): linear {lin:.3f}%  log-interp {log:.3f}%  (node spacing 2%)")

# ---------------- F52: dark-photon decay length at 350 MeV -----------------
print("=" * 70)
alpha = 1 / 137.036
m = 350.0
def gll(ml):
    r = (ml / m) ** 2
    return alpha * m / 3 * (1 + 2 * r) * math.sqrt(max(1 - 4 * r, 0))
mpi = 139.57
beta = math.sqrt(1 - 4 * mpi ** 2 / m ** 2)
Rpipi = 0.25 * beta ** 3 * 2.5  # |F_pi(s=0.12 GeV^2)|^2 ~ 2.5
G1 = gll(0.511) + gll(105.66) + gll(0.511) * Rpipi  # per eps^2
for eps in (1e-9, 8e-9):
    ct = HBARC * 1e-18 / (G1 * eps ** 2)  # km (fm->km 1e-18)
    print(f"F52 eps={eps:g}: rest-frame c*tau = {ct:.2f} km  (author 116 / 1.81 km incl. boost)")

# ---------------- F53: f_peak arithmetic ----------------------------------
print("=" * 70)
R_noD, dR = 12.7287, 0.494
for R in (R_noD, R_noD - dR):
    print(f"F53 R1.6={R:.3f} f270 = {8.813 - 0.493 * R:.4f} kHz, x(2.74/2.7)^0.65 = "
          f"{(8.813 - 0.493 * R) * (2.74 / 2.7) ** 0.65:.4f}")
print(f"  df = 0.493*{dR}*(2.74/2.7)^0.65 = {0.493 * dR * (2.74 / 2.7) ** 0.65 * 1e3:.1f} Hz")

# ---------------- F54: chain rule 'theorem' (symbolic) --------------------
import sympy as sp
x, a, n0s = sp.symbols("x a n0", positive=True)
Jf = sp.Function("J")
# channel J_i(n) with coupling g^2 -> g^2 exp(-2a(x-1)), x=n/n0
Jdd = Jf(x) * sp.exp(-2 * a * (x - 1))
L_dd = sp.simplify(3 * sp.diff(Jdd, x).subs(x, 1))
L_c = 3 * sp.diff(Jf(x), x).subs(x, 1)
print("=" * 70)
print("F54 L_DD - L_const =", sp.simplify(L_dd - L_c), " (i.e. -6 a J_i(n0): chain rule)")
print("  Empirical: Ksym ~ -100+-100 MeV; author Ksym(L=48)=+107.7, zero-IV=+145.1, const RHF=+218.5")

# ---------------- F56: implied mean fields from hyperon calibration --------
print("=" * 70)
xL, xS, xX = 0.6104390800277152, 0.44760744511719286, 0.3052195400138576
gsig = 58.0 / (xL - xS)          # U_L - U_S = -(xL-xS) g sigma0 = -58
gom = 1.5 * (xL * gsig - 28.0)   # U_L = -xL g s0 + (2/3) g w0 = -28
print(f"F56 implied g_s*sigma0={gsig:.1f} MeV -> M*/M={(939 - gsig) / 939:.3f};"
      f" g_w*omega0={gom:.1f} MeV")
EFs = math.hypot(kF, 939 - gsig)
print(f"  check mu_N - M = E_F* + g_w w0 - M = {EFs + gom - 939:.1f} MeV (saturation ~ -16)")
print(f"  x_Xi/x_Lambda = {xX / xL:.4f} (=1/2 since U_Xi=U_L/2 and x_wXi = x_wL/2 in SU(6))")
print(f"  SU(6) phi: g_phiL/g_wN = {-math.sqrt(2) / 3:.4f}, g_phiXi/g_wN = {-2 * math.sqrt(2) / 3:.4f}")

# ---------------- F57: Urca rate-coefficient dimensions --------------------
print("=" * 70)
GF = 1.1663787e-11; c2 = 0.97373 ** 2; gA = 1.2754
pref = 17 / (240 * math.pi) * GF ** 2 * c2 * (1 + 3 * gA ** 2)
# dimension count: [G_F^2]=MeV^-4, [M*^2 mu_e]=MeV^3 -> need T^4 for MeV^3
print("F57 lambda_dU = pref*M*^2*mu_e*T^n must be MeV^3 => n = 4; author uses T**2 (line ~203)")
Mst3, mue, B = 0.55 * 939, 150.0, 5.0e-4  # 3 n0, rough
for T in (1.0, 10.0):
    lam4 = pref * Mst3 ** 2 * mue * T ** 4
    lam2 = pref * Mst3 ** 2 * mue * T ** 2
    print(f"  T={T:4.1f} MeV: gamma_dU(T^4) = {lam4 * B / 6.582e-22:.3e} s^-1,"
          f" author-style T^2 = {lam2 * B / 6.582e-22:.3e} s^-1")
print("  author JSON gamma at 3n0,T=10 (N+Delta, dUrca 99.7%): 4.97e3 s^-1;"
      " Alford-Harris 2018 quote (in code comment): ~1e6 s^-1")
lam_comment = pref * 880 ** 2 * 120
print(f"  author's comment 'at T=0.08617 MeV ... = 1.2e-15 MeV^3': T^0 -> {lam_comment:.2e},"
      f" T^2 -> {lam_comment * 0.08617 ** 2:.2e}, T^4 -> {lam_comment * 0.08617 ** 4:.2e}")
