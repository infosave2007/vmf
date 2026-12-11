#!/usr/bin/env python3
"""Adversarial verifier for T5_fixes. Own code; repository scripts are used ONLY as sources of
author inputs (EOS state for F57) where noted. Results -> verify_results.json next to this file."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import constants as sc
from scipy.integrate import solve_ivp
from scipy.special import lambertw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
VER = ROOT / "verification"
BEFORE = HERE.parent / "before"
OUT: dict = {}


def jl(p):
    return json.loads(Path(p).read_text())


def rel(a, b):
    return abs(a / b - 1.0)


# ---------------------------------------------------------------- F128 / F132
def f128():
    res = {}
    # (1) antenna-pattern averages for a 90-degree interferometer by Monte Carlo
    rng = np.random.default_rng(7)
    n = 2_000_000
    cth = rng.uniform(-1, 1, n); ph = rng.uniform(0, 2 * np.pi, n); psi = rng.uniform(0, 2 * np.pi, n)
    a = 0.5 * (1 + cth**2) * np.cos(2 * ph); b = cth * np.sin(2 * ph)
    Fp = a * np.cos(2 * psi) - b * np.sin(2 * psi); Fx = a * np.sin(2 * psi) + b * np.cos(2 * psi)
    res["mc_Fp2"] = float(np.mean(Fp**2)); res["mc_Fx2"] = float(np.mean(Fx**2)); res["mc_FpFx"] = float(np.mean(Fp * Fx))
    # (2) numeric flux identity with a synthetic waveform, G=c=1: dE/dA = (1/16pi) int (hp'^2+hx'^2) dt
    #     and SNR^2 (sky avg) vs K * int dE/df/(f^2 S) df with candidate K = 2/(5 pi^2 D^2)
    N, dt = 2**18, 1e-4
    t = np.arange(N) * dt
    hp = np.exp(-((t - 5) / 0.05) ** 2) * np.cos(2 * np.pi * 300 * t)
    hx = np.exp(-((t - 5) / 0.03) ** 2) * np.sin(2 * np.pi * 410 * t)
    dEdA_time = (np.sum(np.gradient(hp, dt) ** 2 + np.gradient(hx, dt) ** 2) * dt) / (16 * np.pi)
    f = np.fft.rfftfreq(N, dt); Hp = np.fft.rfft(hp) * dt; Hx = np.fft.rfft(hx) * dt
    df = f[1] - f[0]
    dEdAdf = (np.pi / 2) * f**2 * (np.abs(Hp) ** 2 + np.abs(Hx) ** 2)
    res["flux_identity_ratio"] = float(np.sum(dEdAdf) * df / dEdA_time)
    D = 1.0
    S = 1.0 + (f / 500.0) ** 2  # arbitrary PSD
    S[0] = np.inf
    dEdf = 4 * np.pi * D**2 * dEdAdf  # isotropic-equivalent
    snr2_avg = 4 * np.sum((res["mc_Fp2"] * np.abs(Hp) ** 2 + res["mc_Fx2"] * np.abs(Hx) ** 2) / S) * df
    I = np.sum(dEdf[1:] / (f[1:] ** 2 * S[1:])) * df
    res["K_numeric_over_2_over_5pi2"] = float((snr2_avg / I) / (2 / (5 * np.pi**2 * D**2)))
    res["K_numeric_over_old_4_over_5pi"] = float((snr2_avg / I) / (4 / (5 * np.pi * D**2)))

    # (3) recompute repo SNRs with own quadrature (Simpson on a 4x finer grid), author's spectrum/ASD retyped
    G, C, MSUN, MPC = sc.G, sc.c, 1.98847e30, 3.085677581491367e22

    def asd(fr, det):
        if det == "aLIGO_O4":
            return 4.5e-24 * np.sqrt((28 / fr) ** 7 + (180 / fr) ** 1.4 + 0.65 + (fr / 290) ** 2)
        if det == "LIGO_Asharp_O5":
            return 2.0e-24 * np.sqrt((22 / fr) ** 7 + (170 / fr) ** 1.4 + 0.55 + (fr / 320) ** 2)
        return 3.5e-25 * np.sqrt((8 / fr) ** 8 + (70 / fr) ** 1.8 + 0.50 + (fr / 850) ** 1.8)

    def spec(fr, m, R, dfe):
        env = np.exp(-0.5 * ((fr - 2400 * 4.8 / m) / (1100 * 4.8 / m)) ** 2)
        g = max(22.0, dfe * (1 - R) / (math.pi * math.sqrt(R)))
        comb = sum(1 / (1 + ((fr - k * dfe) / g) ** 2) for k in range(1, 5))
        raw = env * comb
        from scipy.integrate import simpson
        return 0.004 * R**2 * m * MSUN * C**2 * raw / simpson(raw, x=fr)

    from scipy.integrate import simpson
    fr = np.linspace(20, 5000, 4 * 9960 + 1)

    def snr(m, R, dfe, det, Dmpc):
        Kp = 2 * G / (5 * math.pi**2 * C**3 * (Dmpc * MPC) ** 2)
        return math.sqrt(Kp * simpson(spec(fr, m, R, dfe) / (fr**2 * asd(fr, det) ** 2), x=fr))

    dfe = jl(VER / "nvg_frontier122_math_inverse_spectral_echo_reconstruction_audit_results.json")["forward_benchmark"]["Delta_f_true_Hz"]
    new = jl(VER / "nvg_frontier128_gw_echo_matched_filter_ligo_et_and_2026_2035_passport_audit_results.json")
    old = jl(BEFORE / "nvg_frontier128_gw_echo_matched_filter_ligo_et_and_2026_2035_passport_audit_results.json")
    rows = []
    for rn, ro in zip(new["detector_matched_filter"], old["detector_matched_filter"]):
        det = rn["detector"]
        mine = snr(4.8, 0.5, dfe, det, 40.0)
        mine25 = snr(4.8, 0.25, dfe, det, 40.0)
        rows.append({"det": det, "repo": rn["NVG_4p8Msun_R0p50_SNR_40Mpc"], "mine": mine,
                     "rel": rel(rn["NVG_4p8Msun_R0p50_SNR_40Mpc"], mine), "rel_R025": rel(rn["NVG_4p8Msun_R0p25_SNR_40Mpc"], mine25),
                     "new_over_old": rn["NVG_4p8Msun_R0p50_SNR_40Mpc"] / ro["NVG_4p8Msun_R0p50_SNR_40Mpc"],
                     "horizon_repo": rn["NVG_4p8Msun_R0p50_horizon_SNR8_Mpc"], "horizon_mine": 40 * mine / 8})
    res["rows"] = rows
    res["inv_sqrt_2pi"] = 1 / math.sqrt(2 * math.pi)
    mc = new["colored_noise_monte_carlo_ET_40Mpc"]
    res["mc_z_minus_template_norm"] = mc["z_injected_echo_signal"] - mc["optimal_template_norm"]
    res["mc_z_null"] = mc["z_null_pure_noise"]
    res["G2_gate_value"] = new["gates"]

    n132 = jl(VER / "nvg_frontier132_real_gwtc_full_catalog_horizonless_echo_census_audit_results.json")
    o132 = jl(BEFORE / "nvg_frontier132_real_gwtc_full_catalog_horizonless_echo_census_audit_results.json")
    r132 = []
    for en, eo in zip(n132["low_mass_and_mass_gap_events"], o132["low_mass_and_mass_gap_events"]):
        if en["ET_D_echo_SNR_at_event_DL"] <= 0:
            continue
        mine = snr(en["M_final_Msun"], 0.5, 1966.705 * 4.8 / en["M_final_Msun"], "ET", en["D_L_Mpc"])
        r132.append({"name": en["name"], "repo": en["ET_D_echo_SNR_at_event_DL"], "mine": mine, "rel": rel(en["ET_D_echo_SNR_at_event_DL"], mine),
                     "new_over_old": en["ET_D_echo_SNR_at_event_DL"] / eo["ET_D_echo_SNR_at_event_DL"],
                     "horizon_repo": en["ET_D_echo_horizon_SNR8_Mpc"], "old_horizon": eo["ET_D_echo_horizon_SNR8_Mpc"]})
    res["F132"] = r132
    return res


# ---------------------------------------------------------------- F62 / F66
KEV = sc.e * 1e3
ME_KEV = sc.m_e * sc.c**2 / KEV
CSYN = 2 * sc.physical_constants["Thomson cross section"][0] * sc.c / sc.mu_0 * KEV / (sc.m_e * sc.c**2)


def bh_dhe3(T):  # Bosch-Hale 1992 D-3He, cm^3/s -> m^3/s (coefficients typed from the paper table)
    BG, mrc2 = 68.7508, 1124572.0
    C1, C2, C3, C4, C5 = 5.51036e-10, 6.41918e-3, -2.02896e-3, -1.91080e-5, 1.35776e-4
    th = T / (1 - T * (C2 + T * C4) / (1 + T * (C3 + T * C5)))
    xi = (BG**2 / (4 * th)) ** (1 / 3)
    return C1 * th * math.sqrt(xi / (mrc2 * T**3)) * math.exp(-3 * xi) * 1e-6


def bh_dt(T):
    BG, mrc2 = 34.3827, 1124656.0
    C = (1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3, 1.35000e-2, -1.06750e-4, 1.36600e-5)
    th = T / (1 - T * (C[1] + T * (C[3] + T * C[5])) / (1 + T * (C[2] + T * (C[4] + T * C[6]))))
    xi = (BG**2 / (4 * th)) ** (1 / 3)
    return C[0] * th * math.sqrt(xi / (mrc2 * T**3)) * math.exp(-3 * xi) * 1e-6


def pb11(T, putv):  # author's S-factor model (input), own Maxwellian quadrature (fine trapezoid)
    E = np.geomspace(5.0, 2500.0, 160)  # keep the author's node set: this is part of the author's input model
    dE = np.gradient(E)
    s = 0.37 if putv else 0.26
    S = s * 1.95e5 * (1 + 2e-4 * E) + 1.8e5 * (5.2**2 / ((E - 148) ** 2 + 5.2**2)) + s * 2.15e5 * (220**2 / ((E - 580) ** 2 + 220**2))
    sig = S * 1e-28 / E * np.exp(-np.sqrt(22589.0 / E))
    mu = 11 / 12 * 1.6726219e-27
    return math.sqrt(8 / (math.pi * mu)) / (T * KEV) ** 1.5 * float(np.sum(dE * KEV * E * KEV * sig * np.exp(-E / T)))


def plasma(fuel, Ti, r, B=10.0, pol=False, aval=False, coeff=None):
    ne = 2e20; Te = r * Ti; t = Te / ME_KEV
    if fuel == "DHe3":
        sv = bh_dhe3(Ti) * (1.5 if pol else 1.0); n1 = n2 = ne / 3; zeff = 5 / 3; E = 18.35
    elif fuel == "DT":
        sv = bh_dt(Ti); n1 = n2 = ne / 2; zeff = 1.0; E = 17.59
    else:
        sv = pb11(Ti, aval) * (1.2 if aval else 1.0); n1 = ne / 1.75; n2 = 0.15 * n1; zeff = (n1 + 25 * n2) / ne; E = 8.68
    Pf = n1 * n2 * sv * E * sc.e * 1e6
    Pb = 5.344e-37 * ne**2 * math.sqrt(Te) * (zeff * (1 + 0.7936 * t + 1.874 * t * t) + 2.54 * t + 0.56 * t * t)
    Ps = 0.03 * (CSYN if coeff is None else coeff) * B**2 * ne * Te * (1 + 2.5 * t)
    return Pf, Pb, Ps


def f62_66():
    res = {"C_syn_first_principles": CSYN, "C_syn_NRL_converted": 6.21e-28 * 1e8 * 1e3 * 1e-6 * 1e6, "ME_KEV": ME_KEV}
    n62 = jl(VER / "nvg_frontier62_aneutronic_pB11_and_spin_polarized_DHe3_fusion_audit_results.json")["fuel_benchmarks"]
    Ts = np.linspace(15, 350, 68)
    out = {}
    for name, fuel, r, pol, aval in (("DHe3_spinpol_TeTi1p0", "DHe3", 1.0, True, False), ("DHe3_unpol_TeTi1p0", "DHe3", 1.0, False, False),
                                     ("pB11_Putvinski_TeTi0p35", "pB11", 0.35, False, True), ("DT_baseline_TeTi1p0", "DT", 1.0, False, False)):
        for coeff, tag in ((6.21e-17, "repo_coeff"), (None, "first_principles_coeff")):
            Q = [(Pf / (Pb + Ps), T, Pf / Pb, Ps) for T in Ts for (Pf, Pb, Ps) in [plasma(fuel, float(T), r, pol=pol, aval=aval, coeff=coeff)]]
            qbest = max(Q, key=lambda x: x[0]); qbrem = max(Q, key=lambda x: x[2])
            out[f"{name}/{tag}"] = {"max_Q_rad_syn": qbest[0], "T_at_max": qbest[1], "Q_rad_syn_at_brem_opt": qbrem[0], "brem_opt_T": qbrem[1],
                                    "P_syn_at_brem_opt": qbrem[3] / 1e6,
                                    "repo_max": n62[name]["max_Q_rad_plus_syn_over_scan"], "repo_at_opt": n62[name]["peak_Q_rad_plus_syn"],
                                    "repo_Psyn": n62[name]["P_syn_at_opt_MW_m3"], "repo_T_max": n62[name]["opt_Ti_keV_rad_plus_syn"]}
    res["F62"] = out
    # phi at which DHe3 spin-pol at 105 keV reaches Q=1
    Pf, Pb, Ps = plasma("DHe3", 105.0, 1.0, pol=True, coeff=6.21e-17)
    res["phi_for_Q1_105keV"] = 0.03 * (Pf - Pb) / Ps
    # F66 baseline
    Pf, Pb, Ps = plasma("DHe3", 75.0, 0.85, B=12.0, pol=True, coeff=6.21e-17)
    rf = (Pb + Ps) / Pf
    n66 = jl(VER / "nvg_frontier66_practical_spin_polarized_DHe3_reactor_audit_results.json")
    pc = n66["part_c_dec_and_compact_reactors"]
    res["F66"] = {"rad_frac_mine": rf, "rad_frac_repo": pc["baseline_75keV_12T_rad_frac_of_Pfus"], "Qmax_mine": 1 / (rf - (1 - 0.032)),
                  "Qmax_repo": pc["Q_plasma_max_power_balance"], "status": n66["status"],
                  "rad_frac_old_coeff": (Pb + Ps * 1e-5) / Pf, "Pf": Pf / 1e6, "Pb": Pb / 1e6, "Ps": Ps / 1e6}
    return res


# ---------------------------------------------------------------- F59
def f59():
    res = {}

    def r_of_rs(rs):  # M = 1: r* = r + 2 ln(r/2 - 1) -> r = 2 [1 + W(exp(r*/2 - 1))]
        return 2.0 * (1.0 + float(np.real(lambertw(math.exp(rs / 2.0 - 1.0))))) if rs < 1400 else rs  # large r* fallback

    def V(rs):
        r = r_of_rs(rs)
        return (1 - 2 / r) * (6 / r**2 - 6 / r**3)  # Regge-Wheeler l=2, s=2

    def scatter(om, rmin=-60.0, rmax=400.0):
        def rhs(x, y):
            k2 = om * om - V(x)
            return [y[2], y[3], -k2 * y[0], -k2 * y[1]]
        y0 = [math.cos(-om * rmin), math.sin(-om * rmin), om * math.sin(-om * rmin), -om * math.cos(-om * rmin)]
        s = solve_ivp(rhs, (rmin, rmax), y0, method="LSODA", rtol=1e-10, atol=1e-12, max_step=0.5)
        psi = s.y[0, -1] + 1j * s.y[1, -1]; dpsi = s.y[2, -1] + 1j * s.y[3, -1]
        Ain = 0.5 * (psi + 1j / om * dpsi) * np.exp(1j * om * rmax)
        Aout = 0.5 * (psi - 1j / om * dpsi) * np.exp(-1j * om * rmax)
        return 1 / Ain, Aout / Ain

    om_grid = np.linspace(0.05, 0.90, 171)
    TR = [scatter(float(o)) for o in om_grid]
    T = np.array([x[0] for x in TR]); R = np.array([x[1] for x in TR])
    res["max_unitarity_err"] = float(np.max(np.abs(np.abs(T) ** 2 + np.abs(R) ** 2 - 1)))
    res["absT_at_QNM"] = float(abs(np.interp(0.37367, om_grid, T.real) + 1j * np.interp(0.37367, om_grid, T.imag)))
    n59 = jl(VER / "nvg_frontier59_kerr_airbag_cauchy_stability_and_rw_echo_waveforms_audit_results.json")
    sc59 = {s["scenario"]: s for s in n59["part_c_regge_wheeler_echo_waveforms"]["echo_scenarios"]}
    old59 = {s["scenario"]: s for s in jl(BEFORE / "nvg_frontier59_kerr_airbag_cauchy_stability_and_rw_echo_waveforms_audit_results.json")["part_c_regge_wheeler_echo_waveforms"]["echo_scenarios"]}
    # echo synthesis with the author's model structure (source Lorentzian at the QNM, K = T Rw e^{-2iwL}/(1 - R Rw e^{-2iwL}))
    Nt, dtm = 4096, 0.5
    tg = np.arange(Nt) * dtm
    w = 2 * np.pi * np.fft.rfftfreq(Nt, d=dtm)
    H0 = np.exp(-1j * w * 20.0) / (0.08896 - 1j * (w - 0.37367)); H0[0] = 0
    A0 = np.max(np.abs(np.fft.irfft(H0, n=Nt)[(tg >= 18) & (tg <= 80)]))
    band = (w >= 0.05) & (w <= 0.90)
    Tf = np.where(band, np.interp(w, om_grid, T.real) + 1j * np.interp(w, om_grid, T.imag), 0)
    Rf = np.where(band, np.interp(w, om_grid, R.real) + 1j * np.interp(w, om_grid, R.imag), 0)

    def a1(L, Rw):
        ph = np.exp(-2j * w * L)
        h = np.fft.irfft(H0 * Tf * Rw * ph / (1 - Rf * Rw * ph), n=Nt)
        m = (tg >= 20 + 2 * L - 60) & (tg <= 20 + 2 * L + 60)
        return float(np.max(np.abs(h[m])) / A0)

    L = sc59["QCD_cavity_Boltzmann"]["L_cav_over_M"]
    res["R_wall_QNM_mine"] = math.exp(-0.37367 / (2 * (1 / (8 * math.pi))))  # exp(-omega/(2 T_H)), T_H = 1/(8 pi M)
    res["R_wall_QNM_repo"] = sc59["QCD_cavity_Boltzmann"]["R_wall_at_QNM"]
    res["A1_const0p5_mine"] = a1(L, 0.5); res["A1_const0p5_repo"] = sc59["QCD_cavity_Rwall_0p5"]["first_echo_A1_over_A0"]
    res["A1_boltz_new_mine"] = a1(L, np.exp(-4 * np.pi * w)); res["A1_boltz_new_repo"] = sc59["QCD_cavity_Boltzmann"]["first_echo_A1_over_A0"]
    res["A1_boltz_old_formula_mine"] = a1(L, np.exp(-4 * w)); res["A1_boltz_old_repo_before"] = old59["QCD_cavity_Boltzmann"]["first_echo_A1_over_A0"]
    # sensitivity: band lower edge (author choice 0.05) -- Boltzmann weighting favours low omega
    res["ET_SNR_new_mine"] = 200 * res["A1_boltz_new_mine"]
    res["status"] = n59["status"]; res["gates"] = n59["gates"]
    return res


# ---------------------------------------------------------------- F57
def f57():
    res = {}
    nm = "nvg_frontier57_delta_bulk_viscosity_and_ns_cooling_curves_audit_results.json"
    a = jl(VER / nm)["part_a_hot_bns_bulk_viscosity"]["curves"]; b = jl(BEFORE / nm)["part_a_hot_bns_bulk_viscosity"]["curves"]
    dev = 0.0; n = 0
    for key in a:
        for ra, rb in zip(a[key], b[key]):
            pred = rb["ratio_dUrca_to_tot"] * rb["T_MeV"] ** 2 + (1 - rb["ratio_dUrca_to_tot"])
            dev = max(dev, rel(ra["gamma_s_inv"] / rb["gamma_s_inv"], pred)); n += 1
            # also check the new dUrca fraction is consistent: r_new = r T^2 / (r T^2 + 1 - r)
            rn = rb["ratio_dUrca_to_tot"] * rb["T_MeV"] ** 2 / pred
            dev = max(dev, abs(ra["ratio_dUrca_to_tot"] - rn))
    res["max_dev_ratio_test"] = dev; res["rows"] = n
    # independent absolute rate at 3 n0, 10 MeV (no Delta), using the author's EOS state as input only
    sys.path.insert(0, str(VER))
    import nvg_frontier57_delta_bulk_viscosity_and_ns_cooling_curves_audit as m  # EOS input only
    import nvg_frontier41_bridge8soft_heldout_and_vector_weakening_j0614_audit as f41
    from scipy.optimize import brentq
    p = f41._calibrate_jl_model(31.5, 48.0)
    nb, T = 0.48, 10.0
    g = m._solve_hot_hadronic_state(p, nb, T, 0.10, include_delta=False)["sol_vec"]
    f = lambda y: m._solve_hot_hadronic_state(p, nb, T, y, include_delta=False, guess=g)["mu_dis"]
    yeq = brentq(f, 0.02, 0.30, xtol=1e-7)
    st = m._solve_hot_hadronic_state(p, nb, T, yeq, include_delta=False, guess=g)
    kp = (3 * math.pi**2 * st["np_mev3"]) ** (1 / 3); kn = (3 * math.pi**2 * st["nn_mev3"]) ** (1 / 3); ke = st["mu_e_lep"]
    GF, cC, gA = 1.1663787e-5 * 1e-6, 0.97373, 1.2754
    lam = 17 / (240 * math.pi) * GF**2 * cC**2 * (1 + 3 * gA**2) * st["MN_eff"] ** 2 * st["mu_e_lep"] * T**4  # MeV^3
    dp = kn - kp - ke
    fdu = 1.0 if dp <= 0 else 1 / (1 + math.exp(min(dp / max(math.pi * T, 0.5), 100)))
    row = next(r for r in a["Nucleon_Only"] if abs(r["n_over_n0"] - 3) < 0.01 and r["T_MeV"] == 10.0)
    gam = lam * fdu * abs(row["B_MeV_inv2"]) / (sc.physical_constants["reduced Planck constant in eV s"][0] * 1e-6)
    res.update({"Y_eq": yeq, "MN_eff": st["MN_eff"], "mu_e": st["mu_e_lep"], "f_du": fdu, "gamma_dU_mine": gam,
                "gamma_repo": row["gamma_s_inv"], "repo_dUrca_frac": row["ratio_dUrca_to_tot"],
                "rel_vs_repo_dU_part": rel(row["gamma_s_inv"] * row["ratio_dUrca_to_tot"], gam)})
    s = jl(VER / nm)["part_a_hot_bns_bulk_viscosity"]["summary_by_density"]
    res["summary"] = s
    res["status"] = jl(VER / nm)["status"]
    return res


# ---------------------------------------------------------------- F60
def f60():
    nm = "nvg_frontier60_submm_whitehole_365ghz_and_wd_discovery_roadmap_audit_results.json"
    a = jl(VER / nm)["part_a_submm_whiteholes_365ghz"]; b = jl(BEFORE / nm)["part_a_submm_whiteholes_365ghz"]
    sky_sr = 4 * math.pi
    arcmin = math.pi / (180 * 60)
    gauss = math.pi / (4 * math.log(2))  # Gaussian beam solid angle = gauss * FWHM^2
    om = {"Planck_HFI_353GHz": 8 * gauss * (4.94 * arcmin) ** 2,
          "SPT_3G_220GHz_equiv": 1.9 * (math.pi / 180) ** 2,
          "CMB_S4_350GHz": 20.0 * (math.pi / 180) ** 2,
          "ALMA_Band7_345GHz": gauss * (1.13 * (sc.c / 345e9) / 12.0) ** 2}
    yrs = {"Planck_HFI_353GHz": 1, "SPT_3G_220GHz_equiv": 1, "CMB_S4_350GHz": 5, "ALMA_Band7_345GHz": 1}
    ndot = a["local_rate_at_fPBH1_Mpc3_yr"]
    rows = []
    for ra, rb in zip(a["transient_surveys_at_eta0p1"], b["transient_surveys_at_eta0p1"]):
        s = ra["survey"]; finst = om[s] / sky_sr
        V = 4 / 3 * math.pi * ra["d_eff_cosmological_Mpc"] ** 3
        fp = min(1.0, 3 / (ndot * V * finst * yrs[s]))
        rows.append({"survey": s, "f_inst_mine": finst, "f_inst_repo": ra["f_inst_instantaneous_coverage"], "fPBH_mine": fp,
                     "fPBH_repo": ra["f_PBH_max_transient_95CL"], "rel": rel(ra["f_PBH_max_transient_95CL"], fp),
                     "old_repo": rb["f_PBH_max_transient_95CL"], "weakening": ra["f_PBH_max_transient_95CL"] / rb["f_PBH_max_transient_95CL"],
                     "fsky_over_finst": ra["f_sky"] / finst, "d_eff_same": ra["d_eff_cosmological_Mpc"] == rb["d_eff_cosmological_Mpc"]})
    return {"rows": rows}


if __name__ == "__main__":
    OUT["F128_F132"] = f128()
    OUT["F62_F66"] = f62_66()
    OUT["F59"] = f59()
    OUT["F60"] = f60()
    OUT["F57"] = f57()
    (HERE / "verify_results.json").write_text(json.dumps(OUT, indent=1, default=float))
    print(json.dumps(OUT, indent=1, default=float))
