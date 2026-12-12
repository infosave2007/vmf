#!/usr/bin/env python3
"""Check 4.1 / 4.5: Polder permeability at the tangential-slab FMR, absorption depth,
self-consistent emission of an axion-driven slab, and the LLG trace identity.
Own independent computation; material numbers are copied from the repo scripts
(f69: mu0Ms, dH, rho; f71/f75: eps_r, tan_delta, f_theta, d = 1.5 mm)."""
import json, math, cmath
import numpy as np

C = 2.99792458e8
MU0 = 4e-7 * math.pi
GAMMA = 1.76085963023e11          # rad/s/T, as in f69/f71
F = 12.8153e9                     # Hz, as in f75
W = 2 * math.pi * F
K0 = W / C                        # 1/m
B0 = W / GAMMA                    # T (sphere field)
D_SLAB = 1.5e-3

MATS = {  # name: (mu0Ms [T], dH [Oe], eps_r, tan_d, rho [Ohm m])
    "Poly_YIG": (0.245, 20.0, 15.0, 2e-4, 1e10),
    "LiZn_NiZn": (0.450, 40.0, 13.0, 3e-4, 1e6),
}

def kittel_tang(b0, ms):
    return 0.5 * (-ms + math.sqrt(ms * ms + 4 * b0 * b0))

def polder(bint, ms, dH_T, w=W):
    """Intrinsic Polder mu, kappa (e^{+jwt}); internal static field bint [T] along z.
    Gilbert alpha = gamma*dH/(2w) (the paper's convention, Paper26 l.139)."""
    alpha = GAMMA * dH_T / (2 * w)
    w0 = GAMMA * bint + 1j * alpha * w
    wm = GAMMA * ms
    mu = 1 + w0 * wm / (w0 * w0 - w * w)
    kap = w * wm / (w0 * w0 - w * w)
    return mu, kap, alpha

out = {"inputs": {"f_Hz": F, "B0_T": B0, "lambda0_mm": C / F * 1e3, "d_slab_mm": 1.5}, "materials": {}}

for name, (ms, dH, eps, tand, rho) in MATS.items():
    dH_T = dH * 1e-4
    bext = kittel_tang(B0, ms)          # tangential slab: internal static field = external
    mu, kap, alpha = polder(bext, ms, dH_T)
    mu_eff = (mu * mu - kap * kap) / mu  # Voigt geometry: k perp bias, RF h perp bias (extraordinary wave)
    epsc = eps * (1 - 1j * tand)
    n = cmath.sqrt(epsc * mu_eff)
    if n.imag > 0:
        n = -n
    k = K0 * n
    delta_field_mm = 1e3 / (K0 * abs(n.imag))          # 1/e of field amplitude
    att_dB_slab = 20 * math.log10(math.e) * D_SLAB * K0 * abs(n.imag)
    # ordinary wave (RF h parallel to bias): mu = 1
    n_ord = cmath.sqrt(epsc)
    delta_ord_m = 1.0 / (K0 * abs(n_ord.imag))
    # eddy-current skin depth with mu_r = 1 (the quantity f69 / Paper25 quote)
    delta_eddy_m = math.sqrt(2 * rho / (W * MU0))
    # paper's on-resonance external chi''_yy
    hx, hy = bext + ms, bext
    chi_yy_paper = 2 * ms / dH_T * hx / (hx + hy)

    # --- self-consistent emission of a uniformly axion-driven slab (1D, both faces radiate into vacuum)
    # h_y'' = -k0^2 eps (mu_eff h_y + S),  S = (mu_eff-1) a_y - j kappa/mu a_x ; outgoing waves outside.
    def T_over_a(d, ay=1.0, ax=0.0, wloc=W):
        mu_, kap_, _ = polder(bext, ms, dH_T, wloc)
        mue = (mu_ * mu_ - kap_ * kap_) / mu_
        nn = cmath.sqrt(epsc * mue)
        if nn.imag > 0:
            nn = -nn
        kk = wloc / C * nn
        Z = cmath.sqrt(mue / epsc)
        if (Z * nn / mue * epsc).real < 0:
            Z = -Z
        S = (mue - 1) * ay - 1j * kap_ / mu_ * ax
        t = cmath.tan(kk * d / 2)
        return -1j * Z * t * (S / mue) / (1 + 1j * Z * t)

    def ratio_to_critical(d):
        # radiated (two faces, rms) = 2 Z0 |T|^2 ; critical-coupling maximum = P0/4,
        # P0 = w mu0 chi''_yy d a^2  (unloaded absorption per area, drive along y)
        T = T_over_a(d)
        chi = abs((mu_eff - 1).imag)
        return 2 * abs(T) ** 2 / (0.25 * K0 * d * chi)

    scan = {}
    for d_mm in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0):
        scan[str(d_mm)] = {"T_over_a_abs": abs(T_over_a(d_mm * 1e-3)), "P_rad_over_critical_max": ratio_to_critical(d_mm * 1e-3)}
    beta_thin = abs(mu_eff.imag) * K0 * D_SLAB / 2
    # loaded linewidth of the emitted power vs frequency for the 1.5 mm slab
    fgrid = np.linspace(F - 6e9, F + 9e9, 15001)
    p = np.array([abs(T_over_a(D_SLAB, wloc=2 * math.pi * f)) ** 2 for f in fgrid])
    ipk = int(np.argmax(p)); half = p[ipk] / 2
    above = np.where(p >= half)[0]
    out["materials"][name] = {
        "B_ext_tangential_T": bext,
        "gilbert_alpha": alpha,
        "mu": [mu.real, mu.imag], "kappa": [kap.real, kap.imag],
        "mu_eff_Voigt": [mu_eff.real, mu_eff.imag],
        "paper_chi_yy_peak": chi_yy_paper,
        "n_extraordinary": [n.real, n.imag],
        "delta_FMR_field_mm": delta_field_mm,
        "delta_FMR_power_mm": delta_field_mm / 2,
        "attenuation_dB_per_1p5mm_slab": att_dB_slab,
        "wavelength_in_medium_FMR_mm": 2 * math.pi / abs(k.real) * 1e3,
        "delta_ordinary_wave_mu1_m": delta_ord_m,
        "delta_eddy_mu1_m_as_in_f69": delta_eddy_m,
        "thin_film_radiative_loading_beta_at_1p5mm": beta_thin,
        "critical_thickness_mm_beta_eq_1": 2 / (abs(mu_eff.imag) * K0) * 1e3,
        "emission_scan_vs_thickness_mm": scan,
        "slab_1p5mm_emission_peak_GHz": float(fgrid[ipk] / 1e9),
        "slab_1p5mm_emission_FWHM_GHz": float((fgrid[above[-1]] - fgrid[above[0]]) / 1e9),
        "intrinsic_FMR_FWHM_GHz": GAMMA * dH_T / (2 * math.pi) / 1e9,
    }

# --- 4.5 trace identity: linearised LLG solved as a matrix problem for arbitrary (Nx,Ny,Nz)
def chi_ext(b_ext, ms, dH_T, nx, ny, nz, w):
    """External susceptibility m = chi a (a = applied RF field in units of M) for a small ellipsoid.
    LLG: dM/dt = -gamma M x B_eff + (alpha/Ms) M x dM/dt, linearised about M || z."""
    alpha = GAMMA * dH_T / (2 * w)
    hx = b_ext + (nx - nz) * ms
    hy = b_ext + (ny - nz) * ms
    # j w m_x = -(gamma hy + j alpha w) m_y + gamma ms a_y ; j w m_y = (gamma hx + j alpha w) m_x - gamma ms a_x
    A = np.array([[1j * w, GAMMA * hy + 1j * alpha * w], [-(GAMMA * hx + 1j * alpha * w), 1j * w]])
    Bm = np.array([[0, GAMMA * ms], [-GAMMA * ms, 0]])
    return np.linalg.solve(A, Bm), hx, hy, alpha

trace = {}
rng = np.random.default_rng(7)
geoms = {"sphere": (1/3, 1/3, 1/3), "tangential_slab": (1, 0, 0), "normal_slab": (0, 0, 1)}
for i in range(4):
    v = rng.random(3); v /= v.sum(); geoms[f"random_ellipsoid_{i}"] = tuple(float(x) for x in v)
for name, (ms, dH, *_r) in MATS.items():
    dH_T = dH * 1e-4
    for g, (nx, ny, nz) in geoms.items():
        # solve Kittel for b_ext
        dx, dy = (nx - nz) * ms, (ny - nz) * ms
        s, p_ = dx + dy, dx * dy - B0 * B0
        bext = 0.5 * (-s + math.sqrt(s * s - 4 * p_))
        chi, hx, hy, alpha = chi_ext(bext, ms, dH_T, nx, ny, nz, W)
        sxx, syy = -chi[0, 0].imag, -chi[1, 1].imag
        target = 2 * ms / dH_T
        pred_corr = (alpha * B0) ** 2 / ((hx + hy) ** 2 + (alpha * B0) ** 2)
        trace[f"{name}/{g}"] = {
            "N": [nx, ny, nz], "B_ext_T": bext,
            "chi_xx_imag": sxx, "chi_yy_imag": syy,
            "sum": sxx + syy, "2mu0Ms_over_dH": target,
            "rel_dev_sum": (sxx + syy) / target - 1,
            "analytic_rel_dev_alpha2": pred_corr,
            "w_y": syy / (sxx + syy), "w_y_paper_formula": hx / (hx + hy),
            "gain_vs_sphere_pct": (syy / (sxx + syy) / 0.5 - 1) * 100,
        }
out["trace_identity_matrix_LLG"] = trace

json.dump(out, open("c41_polder_fmr.json", "w"), indent=1)
for name in MATS:
    m = out["materials"][name]
    print(name, "mu_eff", m["mu_eff_Voigt"], "delta_mm", m["delta_FMR_field_mm"], "dB", m["attenuation_dB_per_1p5mm_slab"],
          "eddy_m", m["delta_eddy_mu1_m_as_in_f69"], "ord_m", m["delta_ordinary_wave_mu1_m"])
    print("  chi_yy paper", m["paper_chi_yy_peak"], "beta", m["thin_film_radiative_loading_beta_at_1p5mm"], "d_crit_mm", m["critical_thickness_mm_beta_eq_1"])
    for d, r in m["emission_scan_vs_thickness_mm"].items():
        print("   d=", d, r)
    print("  peak GHz", m["slab_1p5mm_emission_peak_GHz"], "FWHM GHz", m["slab_1p5mm_emission_FWHM_GHz"], "intrinsic", m["intrinsic_FMR_FWHM_GHz"], "lam_med_mm", m["wavelength_in_medium_FMR_mm"])
for k, v in trace.items():
    print(k, "sum", round(v["sum"], 6), "target", v["2mu0Ms_over_dH"], "rel", f'{v["rel_dev_sum"]:.3e}', "pred", f'{v["analytic_rel_dev_alpha2"]:.3e}', "w_y", round(v["w_y"], 4), round(v["w_y_paper_formula"], 4))
