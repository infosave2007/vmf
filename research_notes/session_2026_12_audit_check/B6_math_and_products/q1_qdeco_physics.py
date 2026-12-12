#!/usr/bin/env python3
"""B6 6.6: independent check of the qdeco-bench decoherence formulas.
Usage: python -B q1_qdeco_physics.py <path-to-src-dir> <label>
The package is imported from a COPY (scratch dir); nothing is written into the package."""
import json, math, sys, warnings
from pathlib import Path
import numpy as np
from scipy.integrate import quad, dblquad
from scipy.special import zeta
src, label = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)
import qdeco_bench
from qdeco_bench import decoherence as D
HB, C, KB, G, MU0, AMU = 1.054571817e-34, 299792458.0, 1.380649e-23, 6.67430e-11, 4e-7 * math.pi, 1.66053906660e-27
MN = 1.67262192369e-27
out = {"label": label, "package_version": getattr(qdeco_bench, "__version__", "?")}

# ---------- 1. Diosi-Penrose: Delta E = G [W(0) - W(d)],  W(d) = int rho2 * phi1 -----------------------
def W_num(m, R, d):
    rho = m / (4 / 3 * math.pi * R**3)
    def phi(s):  # -potential/G of sphere 1
        return m * (3 * R * R - s * s) / (2 * R**3) if s < R else m / s
    def area(s):  # area of sphere |r|=s inside sphere 2 centred at distance d
        if d == 0: return 4 * math.pi * s * s if s <= R else 0.0
        c = (s * s + d * d - R * R) / (2 * s * d)
        c = max(-1.0, min(1.0, c))
        return 2 * math.pi * s * s * (1 - c)
    lo, hi = max(0.0, d - R), d + R
    pts = [p for p in (R, abs(R - d)) if lo < p < hi]
    val, _ = quad(lambda s: rho * phi(s) * area(s), lo, hi, points=pts or None, epsrel=1e-11, limit=400)
    return val
rows = []
m, R = 3.0e-15, 1.0e-6
for u in (1e-3, 0.1, 0.5, 1.0, 1.9, 2.0, 2.5, 10.0, 1e3):
    num = G * (W_num(m, R, 0.0) - W_num(m, R, u * R))
    pkg = D.diosi_penrose_self_energy_j(m, R, u * R)
    rows.append({"u": u, "pkg_J": pkg, "own_J": num, "rel_diff": pkg / num - 1})
out["DP"] = {"rows": rows, "max_abs_rel_diff": max(abs(r["rel_diff"]) for r in rows),
             "limit_u_to_inf_over_(6/5 G m^2/R)": D.diosi_penrose_self_energy_j(m, R, 1e9 * R) / (1.2 * G * m * m / R)}

# ---------- 2. CSL geometry factor: own real-space quadrature with ball distance pdf -------------------
def F_own(R, d, rc):
    a2 = 1 / (4 * rc * rc)
    def pdf(s):
        t = s / R
        return 3 * t * t * (1 - 0.75 * t + t**3 / 16) / R
    def K(s):
        x = 2 * s * d * a2
        if x < 1e-6:
            ang = math.exp(-(s * s + d * d) * a2) * (1 + x * x / 6)
        else:
            ang = (math.exp(-((s - d) ** 2) * a2) - math.exp(-((s + d) ** 2) * a2)) / (2 * x)
        return math.exp(-s * s * a2) - ang
    brk = sorted({p for p in (5 * rc, 12 * rc, d - 12 * rc, d - 5 * rc, d, d + 5 * rc, d + 12 * rc) if 0 < p < 2 * R})
    knots = [0.0] + brk + [2 * R]
    return sum(quad(lambda s: pdf(s) * K(s), lo, hi, epsrel=1e-11, epsabs=0, limit=400)[0] for lo, hi in zip(knots, knots[1:]))
rc = 1e-7
rows = []
with warnings.catch_warnings(record=True) as wlist:
    warnings.simplefilter("always")
    for alpha in (1e-2, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0):
        for beta in (1e-2, 0.3, 1.0, 3.0, 10.0, 100.0, 1000.0):
            R_, d_ = alpha * rc, beta * rc
            m_ = MN  # N = 1 -> rate/lambda = F
            try:
                pkg = D.csl_rate_hz(m_, R_, d_, lam_s=1.0, r_c=rc)
            except Exception as exc:
                pkg = float("nan")
            own = F_own(R_, d_, rc)
            rows.append({"R/rc": alpha, "dx/rc": beta, "F_pkg": pkg, "F_own": own, "rel_diff": (pkg / own - 1) if own > 0 else None})
    out["CSL_n_integration_warnings"] = len(wlist)
    out["CSL_warning_examples"] = sorted({str(w.message)[:90] for w in wlist})[:3]
bad = [r for r in rows if r["rel_diff"] is None or not math.isfinite(r["rel_diff"]) or abs(r["rel_diff"]) > 1e-3]
out["CSL"] = {"n_grid": len(rows), "max_abs_rel_diff": max(abs(r["rel_diff"]) for r in rows if r["rel_diff"] is not None and math.isfinite(r["rel_diff"])),
              "n_points_rel_diff_gt_1e-3": len(bad), "worst": sorted(bad, key=lambda r: -abs(r["rel_diff"] or 9e9))[:8]}
# Monte-Carlo cross-check of my own F at one point (R = 3 rc, dx = 2 rc)
rng = np.random.default_rng(1)
def ball(n, R):
    v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
    return v * (R * rng.random(n) ** (1 / 3))[:, None]
n = 2_000_000; R_, d_ = 3 * rc, 2 * rc
s = ball(n, R_) - ball(n, R_)
f = np.exp(-np.sum(s * s, axis=1) / (4 * rc * rc)) - np.exp(-np.sum((s + np.array([d_, 0, 0])) ** 2, axis=1) / (4 * rc * rc))
out["CSL_monte_carlo"] = {"R/rc": 3, "dx/rc": 2, "F_MC": float(f.mean()), "MC_stderr": float(f.std() / math.sqrt(n)), "F_own": F_own(R_, d_, rc),
                          "F_pkg": D.csl_rate_hz(MN, R_, d_, lam_s=1.0, r_c=rc)}
out["CSL_limits"] = {
    "point(R=1e-3rc,dx=rc)": [D.csl_rate_hz(MN, 1e-3 * rc, rc, 1.0, rc), 1 - math.exp(-0.25)],
    "big(R=30rc,dx=300rc)_vs_6sqrt(pi)(rc/R)^3": [D.csl_rate_hz(MN, 30 * rc, 300 * rc, 1.0, rc), 6 * math.sqrt(math.pi) / 30**3],
    "small_dx(R=5rc,dx=1e-5rc)_vs_f(R/rc)*dx^2/4rc^2": [D.csl_rate_hz(MN, 5 * rc, 1e-5 * rc, 1.0, rc),
        (1e-5) ** 2 / 4 * (6 / 5**4) * (1 - 2 / 25 + (1 + 2 / 25) * math.exp(-25))],
}

# ---------- 3. gas -------------------------------------------------------------------------------------
def gas_own(p_mbar, T, R, dx, amu=4.0):
    mg = amu * AMU; n = p_mbar * 100 / (KB * T); a = R + 1.5e-10
    lam = (8 / (3 * HB**2)) * n * math.sqrt(2 * math.pi * mg) * (KB * T) ** 1.5 * a * a  # Schlosshauer / Hornberger-Sipe
    gtot = n * math.sqrt(8 * KB * T / (math.pi * mg)) * math.pi * a * a                    # kinetic hit rate n*vbar/4 * 4 pi a^2
    return lam * dx * dx, gtot
lam_dx2, gtot = gas_own(1e-10, 4.0, 2e-7, 1e-13)
out["gas"] = {"small_dx_pkg/own": D.gas_decoherence_rate_hz(1e-10, 4.0, 2e-7, 1e-13) / lam_dx2,
              "saturation_pkg/own": D.gas_decoherence_rate_hz(1e-10, 4.0, 2e-7, 1e-6) / gtot,
              "thermal_wavelength_He_4K_m": math.sqrt(2 * math.pi) * HB / math.sqrt(4 * AMU * KB * 4.0),
              "note": "saturation uses geometric pi a^2; quantum total cross-section for dx >> a is 2 pi a^2 (factor 2 not included)"}

# ---------- 4. blackbody: coefficients from first principles (numerical Planck integrals) --------------
def bb_own(T, R, eps_re, eps_im):
    x = KB * T / (HB * C)
    P2 = ((eps_re - 1) / (eps_re + 2)) ** 2
    Im = 3 * eps_im / ((eps_re + 2) ** 2 + eps_im**2)
    I8 = quad(lambda t: t**8 / math.expm1(t), 0, 80)[0]   # = 8! zeta(9)
    I5 = quad(lambda t: t**5 / math.expm1(t), 0, 80)[0]   # = 5! zeta(6)
    # scattering: Lambda = (c/3) * int dk n(k) k^2 * int dOmega (1-cos) dsigma/dOmega,  dsigma/dOmega = k^4 R^6 P2 (1+cos^2)/2
    ang = 2 * math.pi * quad(lambda c_: (1 - c_) * (1 + c_ * c_) / 2, -1, 1)[0]
    lam_sc = (C / 3) * ang * R**6 * P2 * x**9 * I8 / math.pi**2
    # emission/absorption: Lambda = int dk c sigma_abs n(k) k^2/6, sigma_abs = 4 pi k R^3 Im
    lam_em = C * 4 * math.pi * R**3 * Im * x**6 * I5 / (6 * math.pi**2)
    return lam_sc, lam_em
res = D.blackbody_decoherence_rate_hz(4.0, 100.0, 2e-7, 1e-7, eps_re=2.1, eps_im=1e-3)
sc_own, ab_own = bb_own(4.0, 2e-7, 2.1, 1e-3); _, em_own = bb_own(100.0, 2e-7, 2.1, 1e-3)
bb = {"pkg_tuple": list(res), "own_scatter": sc_own * 1e-14, "own_emit_Tint": em_own * 1e-14, "own_absorb_Tenv": ab_own * 1e-14,
      "scatter_pkg/own": res[0] / (sc_own * 1e-14)}
bb["emit(+absorb)_pkg/own"] = (res[1] / ((em_own + ab_own) * 1e-14)) if len(res) == 2 else (res[1] / (em_own * 1e-14))
if len(res) == 3: bb["absorb_pkg/own"] = res[2] / (ab_own * 1e-14)
bb["hbar_c/kT_4K_mm"] = HB * C / (KB * 4) * 1e3; bb["hbar_c/kT_300K_um"] = HB * C / (KB * 300) * 1e6
out["blackbody"] = bb

# ---------- 5. optical recoil ---------------------------------------------------------------------------
k = 2 * math.pi / 1064e-9; R = 5e-8; eps = 2.1
sig = (8 * math.pi / 3) * k**4 * R**6 * ((eps - 1) / (eps + 2)) ** 2
own = 1e9 * sig / (HB * k * C) * (1 - math.exp(-0.5 * (k * 1e-9) ** 2))
# exact small-dx coefficient for dipole pattern (beam z, polarisation x): Gamma = R_sc * c_or * (k dx)^2
def coef(axis):
    f = lambda ct, ph: (lambda st: (1 - (st * math.cos(ph)) ** 2) * {"x": (st * math.cos(ph)) ** 2, "y": (st * math.sin(ph)) ** 2, "z": (1 - ct) ** 2}[axis])(math.sqrt(1 - ct * ct))
    num = dblquad(lambda ph, ct: f(ct, ph), -1, 1, 0, 2 * math.pi)[0]
    den = dblquad(lambda ph, ct: 1 - (1 - ct * ct) * math.cos(ph) ** 2, -1, 1, 0, 2 * math.pi)[0]
    return 0.5 * num / den
out["optical"] = {"pkg/own_rayleigh_small_sphere": D.optical_tweezer_recoil_hz(1e9, R, 1e-9, eps_re=eps) / own,
                  "kR_for_R=200nm": k * 2e-7,
                  "exact_small_dx_coefficient": {"dx_parallel_polarisation": coef("x"), "dx_perp_both": coef("y"), "dx_parallel_beam": coef("z"), "package_uses": 0.5}}

# ---------- 6. magnetic Johnson gradient noise: own Biot-Savart integration ------------------------------
# one-sided S = (mu0/4pi)^2 * 4 kB T sigma * int d^3r' sum_j |d_i K_zj|^2 ; in-plane integral done numerically in polar coords
def grad_geom(component, d, t):
    def inner(z):
        def f(rho):
            R2 = rho * rho + z * z
            if component == "dBz/dx":   # phi-averaged: 2pi/R^6 - 6pi rho^2/R^8 + 9pi rho^4/R^10
                return rho * (2 * math.pi / R2**3 - 6 * math.pi * rho**2 / R2**4 + 9 * math.pi * rho**4 / R2**5)
            if component == "dBz/dz":   # 9 z^2 rho^2 / R^10 * 2pi
                return rho * 2 * math.pi * 9 * z * z * rho * rho / R2**5
        return quad(f, 0, np.inf, epsrel=1e-10)[0]
    return quad(inner, d, d + t if math.isfinite(t) else np.inf, epsrel=1e-10)[0]
sigma, T, d = 6.0e7, 4.0, 5.0e-3
mag = {}
for tw in (math.inf, 1e-3):
    g_x = grad_geom("dBz/dx", d, tw); g_z = grad_geom("dBz/dz", d, tw)
    S1_x = (MU0 / (4 * math.pi)) ** 2 * 4 * KB * T * sigma * g_x
    S1_z = (MU0 / (4 * math.pi)) ** 2 * 4 * KB * T * sigma * g_z
    geom = 1 / d**3 - (0 if not math.isfinite(tw) else 1 / (d + tw) ** 3)
    mag[f"t_wall={tw}"] = {"own_one_sided_S_dBz/dx": S1_x, "analytic_mu0^2 sigma kT geom/(32pi)": MU0**2 * sigma * KB * T * geom / (32 * math.pi),
                           "own_one_sided_S_dBz/dz": S1_z, "analytic_mu0^2 sigma kT geom/(16pi)": MU0**2 * sigma * KB * T * geom / (16 * math.pi)}
    # package rate for a weakly diamagnetic sphere, unshielded
    chi, Rs, B, dx = -2.1e-5, 1e-6, 1e-4, 1e-6
    vol = 4 / 3 * math.pi * Rs**3
    try:
        pkg = D.magnetic_johnson_noise_hz(sigma, T, d, Rs, B, chi, dx, t_wall_m=(None if not math.isfinite(tw) else tw), shield_attenuation=1.0)
    except TypeError:
        pkg = D.magnetic_johnson_noise_hz(sigma, T, d, Rs, B, chi, dx, shielded_by_sc=False, wall_thickness_m=tw)
    mu = abs(chi / (1 + chi / 3)) * vol * B / MU0
    own_x = (mu * dx / HB) ** 2 * S1_x / 4; own_z = (mu * dx / HB) ** 2 * S1_z / 4
    mag[f"t_wall={tw}"].update({"pkg_rate_Hz": pkg, "own_rate_dx_parallel_wall_Hz": own_x, "own_rate_dx_normal_to_wall_Hz": own_z,
                                "pkg/own_parallel": pkg / own_x, "pkg/own_normal": pkg / own_z})
# Meissner sphere chi = -1: moment with / without demagnetisation
try:
    pkgM = D.magnetic_johnson_noise_hz(sigma, T, d, 1e-6, 1e-4, -1.0, 1e-6, t_wall_m=None, shield_attenuation=1.0)
    pkgW = D.magnetic_johnson_noise_hz(sigma, T, d, 1e-6, 1e-4, -1e-6, 1e-6, t_wall_m=None, shield_attenuation=1.0)
except TypeError:
    pkgM = D.magnetic_johnson_noise_hz(sigma, T, d, 1e-6, 1e-4, -1.0, 1e-6)
    pkgW = D.magnetic_johnson_noise_hz(sigma, T, d, 1e-6, 1e-4, -1e-6, 1e-6)
mag["meissner_chi=-1: rate/(rate at chi=-1e-6 scaled by chi^2)"] = pkgM / (pkgW * 1e12)
mag["expected_with_demagnetisation_(3/2)^2"] = 2.25
out["magnetic"] = mag

# ---------- 7. seismic ----------------------------------------------------------------------------------
m_, w_, Sx, dx = 1e-17, 2 * math.pi * 1e5, 1e-36, 1e-7
out["seismic"] = {"pkg/own_(m w^2 dx/hbar)^2 Sx/4": D.seismic_trap_decoherence_hz(m_, w_, Sx, dx) / ((m_ * w_**2 * dx / HB) ** 2 * Sx / 4)}
# white-noise convention by simulation: phase = int omega dt, one-sided PSD S -> coherence exp(-S t/4)
rng = np.random.default_rng(3); dt, nst, ntr, S1 = 1e-3, 2000, 20000, 2.0
w = rng.normal(0, math.sqrt(S1 / (2 * dt)), size=(ntr, nst))  # two-sided S/2 -> variance per sample S/(2 dt)
coh = abs(np.exp(1j * w.sum(axis=1) * dt).mean())
out["seismic"]["simulated_coherence_at_t=2"] = float(coh); out["seismic"]["exp(-S t/4)"] = math.exp(-S1 * 2.0 / 4)

# ---------- 8. presets -----------------------------------------------------------------------------------
out["presets"] = [{k: v for k, v in D.evaluate_platform_budget(p).items() if k in ("name", "Gamma_DP_Hz", "Gamma_CSL_GRW_Hz", "Gamma_env_total_Hz", "dominant_bottleneck_channel", "SNR_DP", "channels_5source")} for p in D.DEFAULT_OPTOMECHANICAL_PLATFORMS]
out["hardware"] = D.evaluate_hardware_t2_floors()
Path(__file__).with_name(f"q1_qdeco_physics_{label}.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
show = {k: out[k] for k in out if k not in ("presets", "hardware")}
show["DP"] = {k: v for k, v in out["DP"].items() if k != "rows"}
print(json.dumps(show, indent=2, default=str))
