#!/usr/bin/env python3
"""Independent checks for group g7 (Frontiers 107-117). Imports scratch copies in ./run."""
import importlib.util, math, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, brentq

RUN = Path(__file__).resolve().parent / "run"
sys.path.insert(0, "/home/user/vmf/verification")


def load(name):
    p = next(RUN.glob(f"nvg_frontier{name}_*audit.py"))
    spec = importlib.util.spec_from_file_location(f"f{name}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

print("=== F107: one-parameter calibration ===")
f107 = load("107")
import nvg_frontier5_hades_spectral_dileptons as f5
p5, _ = f5.load_b5_winner_params()
W0 = float(p5["W0"]); g = float(p5["g_omega"]) / 2.2; ms = 486.0
def mean_phi(c):
    vals = []
    for rs in [11.5, 19.6, 27.0, 39.0, 62.4]:
        T, nb = f107._bes_thermodynamics(rs)
        e2 = c * W0**4 * nb**0.72 * (150 / T)**2
        d = min(4 * g * g / (15 * ms * ms * T * T) * e2, 0.08)
        vals.append(d)
    return np.mean(vals)
for c in (1e-5, 3.2e-5, 1e-4):
    print(f"c_flu={c:.1e}: <d rho00(phi)>={mean_phi(c):.4f}; K* = 0.07 x that = {0.07*mean_phi(c):.5f}")
c_best = brentq(lambda c: 1/3 + mean_phi(c) - 0.3512, 1e-7, 1e-3)
print(f"c_flu that reproduces STAR 0.3512 exactly: {c_best:.3e} (script uses 3.20e-5)")
# per-energy
for rs in [7.7, 11.5, 19.6, 27.0, 39.0, 62.4, 200.0]:
    T, nb = f107._bes_thermodynamics(rs)
    e2 = 3.2e-5 * W0**4 * nb**0.72 * (150 / T)**2
    d = min(4 * g * g / (15 * ms * ms * T * T) * e2, 0.08)
    print(f"  sqrt(s)={rs}: rho00(phi)={1/3+d:.4f}")

print("\n=== F109: NVG-derived thawing theta (F19 ODE) on DESI DR2 13x13 ===")
f109 = load("109")
d = np.load(f109.DATA_BUNDLE_PATH)
z, v, q, cov = d["desi_z"], d["desi_val"], d["desi_qty"].astype(str), d["desi_cov"]
ic = np.linalg.inv(cov)
def chi2(om, hrd, w0, wa, h=0.68):
    p = f109._desi_predictions(z, q, om, hrd, w0, wa, om_r=4.15e-5 / h / h)
    r = p - v
    return float(r @ ic @ r)
for lab, w0, wa in (("LCDM", -1.0, 0.0), ("F19 thawing-theta ODE (NVG-derived)", -0.8938182, -0.1461455),
                    ("F19 'cuscuton' (CPL fitted to BAO+CMB in F19)", -0.747415, -0.915113)):
    res = minimize(lambda x: chi2(x[0], x[1], w0, wa), x0=[0.30, 100.0], bounds=[(0.15, 0.5), (85, 120)], method="L-BFGS-B")
    print(f"  {lab}: chi2={res.fun:.3f}, Om={res.x[0]:.4f}, h*rd={res.x[1]:.3f}")
# Free CPL with wider bounds (author bound w0<=-0.3 is hit)
res = minimize(lambda x: chi2(x[0], x[1], x[2], x[3]), x0=[0.305, 100.0, -0.75, -0.9],
               bounds=[(0.15, 0.5), (85, 120), (-1.5, 0.5), (-4.0, 2.0)], method="L-BFGS-B")
print(f"  free CPL wider bounds: chi2={res.fun:.3f}, x={np.round(res.x,3)}")

print("\n=== F112: spin degeneracy of NVG HFQPO shift ===")
f112 = load("112")
M = 5.4; ell = f112.ELL_NVG_KM / (f112.G_M_SUN_KM * M)
nvg = f112._find_isco_and_32qpo(M, 0.70, ell)
kerr = f112._find_isco_and_32qpo(M, 0.70, 0.0)
print(f"  GRO J1655-40 M=5.4 a=0.70: Kerr nu_U={kerr['nu_upper_32_Hz']:.2f} Hz, NVG nu_U={nvg['nu_upper_32_Hz']:.2f} Hz")
a_eq = brentq(lambda a: f112._find_isco_and_32qpo(M, a, 0.0)["nu_upper_32_Hz"] - nvg["nu_upper_32_Hz"], 0.70, 0.80, xtol=1e-5)
print(f"  Kerr spin mimicking NVG shift: a={a_eq:.4f} (da={a_eq-0.70:+.4f})")
M_eq = M * kerr["nu_upper_32_Hz"] / nvg["nu_upper_32_Hz"]
print(f"  or Kerr a=0.70 with mass M={M_eq:.3f} Msun (dM={M_eq-M:+.3f})")
try:
    a450 = brentq(lambda a: f112._find_isco_and_32qpo(M, a, 0.0)["nu_upper_32_Hz"] - 450.0, 0.70, 0.998, xtol=1e-5)
    print(f"  Kerr spin needed for observed 450 Hz upper HFQPO at M=5.4: a={a450:.4f}")
except Exception as e:
    print("  450 Hz not reachable:", e)
# horizon check for GRS 1915+105 (a=0.98, M=12.4)
M = 12.4; a = 0.98; l = f112.ELL_NVG_KM / (f112.G_M_SUN_KM * M)
rr = np.linspace(0.3, 3.0, 20000)
mr = rr**3 / (rr**3 + 2 * l * l)
delta = rr**2 - 2 * mr * rr + a * a
print(f"  GRS1915 ell/M={l:.4f}: min Delta(r)={delta.min():.4e} (horizon exists iff <=0)")

print("\n=== F113: KSVZ g_ae with correct log argument ===")
al = 1 / 137.036; me = 0.00051099895; fa = 1.07e11
c_script = 3 * al * al / (4 * math.pi**2) * 1.92 * math.log(fa)
c_std = 3 * al * al / (4 * math.pi**2) * 1.92 * math.log(1.0 / me)
print(f"  C_ae script={c_script:.3e} -> g_ae={c_script*me/fa:.3e}; standard (E/N=0, log(GeV/m_e))={c_std:.3e} -> g_ae={c_std*me/fa:.3e}")

print("\n=== F117: raw kinetic-decoupling T without hand floor ===")
M_PL = 1.22089e19
for mw in (350.0, 150.0):
    mwg = mw * 1e-3; gd = mwg * math.sqrt(3000.0); ad = gd * gd / (4 * math.pi)
    num = 1.66 * math.sqrt(10.75) / M_PL * 0.9385 * mwg**4
    den = 16 * math.pi * al * ad * 1e-16
    tkd = (num / den) ** 0.25 * 1e3
    print(f"  m_WD={mw}: raw T_kd={tkd:.1f} MeV, floor min(m/3,200)={min(mw/3,200):.1f} MeV -> reported {max(tkd,min(mw/3,200)):.1f}")
    T = max(tkd, mw / 3)
    # Bringmann-Hofmann 2007 free-streaming / acoustic cutoff masses (m_chi=0.9385 GeV)
    m_ao = 3.4e-6 * (T / 10.0) ** -3
    m_fs = 2.9e-6 * ((1 + math.log(10.75**0.25 * T / 50.0) / 19.1) / ((0.9385 / 100) ** 0.5 * (T / 10.0) ** 0.5)) ** 3
    print(f"    literature-style M_ao={m_ao:.2e} Msun, M_fs={m_fs:.2e} Msun (script M_half reports ~0.41 / 5.19 Msun)")

print("\n=== F111: superposition-preparation time vs DP rate (1 um diamond) ===")
hbar = 1.054571817e-34
m = 4 / 3 * math.pi * (1e-6) ** 3 * 3515
for f_trap in (1e5, 1e3):
    xz = math.sqrt(hbar / (2 * m * 2 * math.pi * f_trap))
    v = hbar / (2 * m * xz)
    print(f"  trap {f_trap:.0e} Hz: x_zpf={xz:.2e} m, free-expansion to 1 um takes {1e-6/v:.1f} s; free-fall drop in that time {0.5*9.81*(1e-6/v)**2:.1f} m")
