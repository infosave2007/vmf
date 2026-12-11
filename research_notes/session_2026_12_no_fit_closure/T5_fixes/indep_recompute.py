#!/usr/bin/env python3
"""T5 independent recomputation of the five corrected quantities.

Does NOT import the repository frontier scripts. Reads the repository result JSONs (after the fix)
and the pre-fix copies in T5_fixes/before/ only to compare numbers. Model inputs that the author
chose (echo energy, ASD shapes, phi_syn, survey sensitivities, cavity lengths) are re-typed here
from the scripts' documented formulas, because T5 checks the fixes, not the author's inputs.

Usage: python3 indep_recompute.py  -> writes indep_results.json next to this file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import lambertw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VER = ROOT / "verification"
BEFORE = HERE / "before"

F = {
    "F57": "nvg_frontier57_delta_bulk_viscosity_and_ns_cooling_curves_audit_results.json",
    "F59": "nvg_frontier59_kerr_airbag_cauchy_stability_and_rw_echo_waveforms_audit_results.json",
    "F60": "nvg_frontier60_submm_whitehole_365ghz_and_wd_discovery_roadmap_audit_results.json",
    "F62": "nvg_frontier62_aneutronic_pB11_and_spin_polarized_DHe3_fusion_audit_results.json",
    "F66": "nvg_frontier66_practical_spin_polarized_DHe3_reactor_audit_results.json",
    "F128": "nvg_frontier128_gw_echo_matched_filter_ligo_et_and_2026_2035_passport_audit_results.json",
    "F132": "nvg_frontier132_real_gwtc_full_catalog_horizonless_echo_census_audit_results.json",
}


def load(key: str, before: bool = False) -> dict:
    base = BEFORE if before else VER
    return json.loads((base / F[key]).read_text(encoding="utf-8"))


def rel(a: float, b: float) -> float:
    return abs(a / b - 1.0)


# --------------------------------------------------------------------------------------------
# F128 / F132: Flanagan-Hughes isotropic SNR
# --------------------------------------------------------------------------------------------
G = 6.67430e-11
C = 2.99792458e8
MSUN = 1.98847e30
MPC = 3.085677581491367e22


def fh_prefactor(d_mpc: float) -> float:
    # dE/(dA df) = (pi c^3 / 2G) f^2 (|h+|^2 + |hx|^2) (one-sided, f > 0)
    # rho^2 = 4 int (F+^2 |h+|^2 + Fx^2 |hx|^2) / S_n df, <F+^2> = <Fx^2> = 1/5
    #       = (4/5) int (|h+|^2 + |hx|^2) / S_n df = (4/5) (2G / (pi c^3)) int dE/dA df / (f^2 S_n) df
    # with dE/dA = dE/df / (4 pi D^2): rho^2 = (8G / (5 pi c^3)) / (4 pi D^2) int ... = 2G / (5 pi^2 c^3 D^2) int ...
    return (8.0 * G / (5.0 * math.pi * C**3)) / (4.0 * math.pi * (d_mpc * MPC) ** 2)


def asd(f: np.ndarray, det: str) -> np.ndarray:
    pars = {
        "aLIGO_O4": (4.5e-24, 28.0, 7.0, 180.0, 1.4, 0.65, 290.0, 2.0),
        "LIGO_Asharp_O5": (2.0e-24, 22.0, 7.0, 170.0, 1.4, 0.55, 320.0, 2.0),
        "Einstein_Telescope_ETD": (3.5e-25, 8.0, 8.0, 70.0, 1.8, 0.50, 850.0, 1.8),
    }[det]
    s0, fa, pa, fb, pb, c0, fc, pc = pars
    return s0 * np.sqrt((fa / f) ** pa + (fb / f) ** pb + c0 + (f / fc) ** pc)


def echo_dedf(f: np.ndarray, m: float, refl: float, dfc: float) -> np.ndarray:
    fc = 2400.0 * 4.8 / m
    bw = 1100.0 * 4.8 / m
    env = np.exp(-0.5 * ((f - fc) / bw) ** 2)
    gam = max(22.0, dfc * (1.0 - refl) / (math.pi * math.sqrt(max(refl, 1e-4))))
    comb = sum(1.0 / (1.0 + ((f - n * dfc) / gam) ** 2) for n in range(1, 5))
    raw = env * comb
    # own quadrature (composite Simpson on the same uniform grid)
    from scipy.integrate import simpson
    norm = simpson(raw, x=f)
    return 0.004 * refl**2 * m * MSUN * C**2 * raw / norm


def snr(f, dedf, det, d_mpc):
    from scipy.integrate import simpson
    return math.sqrt(fh_prefactor(d_mpc) * simpson(dedf / (f**2 * asd(f, det) ** 2), x=f))


def check_f128_f132() -> dict:
    out: dict = {}
    new, old = load("F128"), load("F128", before=True)
    dfc = float(new["echo_comb_Delta_f_Hz"])
    f = np.linspace(20.0, 5000.0, 19921)  # own grid, 0.25 Hz
    dE = echo_dedf(f, 4.8, 0.50, dfc)
    rows = []
    ok = True
    om = {r["detector"]: r for r in old["detector_matched_filter"]}
    for r in new["detector_matched_filter"]:
        det = r["detector"]
        s_ind = snr(f, dE, det, 40.0)
        s_new = r["NVG_4p8Msun_R0p50_SNR_40Mpc"]
        s_old = om[det]["NVG_4p8Msun_R0p50_SNR_40Mpc"]
        ratio = s_new / s_old
        row = {
            "detector": det,
            "SNR_40Mpc_before": s_old,
            "SNR_40Mpc_after_repo": s_new,
            "SNR_40Mpc_indep": s_ind,
            "rel_diff_repo_vs_indep": rel(s_new, s_ind),
            "ratio_after_over_before": ratio,
            "horizon_SNR8_Mpc_before": om[det]["NVG_4p8Msun_R0p50_horizon_SNR8_Mpc"],
            "horizon_SNR8_Mpc_after": r["NVG_4p8Msun_R0p50_horizon_SNR8_Mpc"],
            "horizon_SNR8_Mpc_indep": 40.0 * s_ind / 8.0,
        }
        row["pass"] = bool(row["rel_diff_repo_vs_indep"] < 1e-3 and abs(ratio * math.sqrt(2 * math.pi) - 1.0) < 1e-6)
        ok &= row["pass"]
        rows.append(row)
    out["F128"] = {
        "prefactor_ratio_old_over_new": (4.0 / (5.0 * math.pi)) / (2.0 / (5.0 * math.pi**2)),
        "expected_2pi": 2.0 * math.pi,
        "rows": rows,
        "MC_before": old["colored_noise_monte_carlo_ET_40Mpc"],
        "MC_after": new["colored_noise_monte_carlo_ET_40Mpc"],
        "gates_after": new["gates"],
        "pass": ok,
    }

    new, old = load("F132"), load("F132", before=True)
    om2 = {r["name"]: r for r in old["low_mass_and_mass_gap_events"]}
    rows = []
    ok = True
    for r in new["low_mass_and_mass_gap_events"]:
        if r["ET_D_echo_SNR_at_event_DL"] <= 0.0:
            continue
        m, d = r["M_final_Msun"], r["D_L_Mpc"]
        dE = echo_dedf(f, m, 0.50, 1966.705 * 4.80 / m)
        s_ind = snr(f, dE, "Einstein_Telescope_ETD", d)
        s_new = r["ET_D_echo_SNR_at_event_DL"]
        s_old = om2[r["name"]]["ET_D_echo_SNR_at_event_DL"]
        row = {
            "event": r["name"],
            "M_f_Msun": m,
            "D_L_Mpc": d,
            "ET_SNR_before": s_old,
            "ET_SNR_after_repo": s_new,
            "ET_SNR_indep": s_ind,
            "horizon_before_Mpc": om2[r["name"]]["ET_D_echo_horizon_SNR8_Mpc"],
            "horizon_after_Mpc": r["ET_D_echo_horizon_SNR8_Mpc"],
            "rel_diff_repo_vs_indep": rel(s_new, s_ind),
            "ratio_after_over_before": s_new / s_old,
        }
        row["pass"] = bool(row["rel_diff_repo_vs_indep"] < 1e-3 and abs(row["ratio_after_over_before"] * math.sqrt(2 * math.pi) - 1) < 1e-6)
        ok &= row["pass"]
        rows.append(row)
    out["F132"] = {"rows": rows, "gates_after": new["gates"], "pass": ok}
    return out


# --------------------------------------------------------------------------------------------
# F62 / F66: synchrotron coefficient and power balance
# --------------------------------------------------------------------------------------------
SIGMA_T = 6.6524587321e-29
MU0 = 1.25663706212e-6
KEV = 1.602176634e-16
MEC2_J = 8.1871057769e-14
MEC2_KEV = 510.99895


def sync_coeff_first_principles() -> float:
    # P per electron = 2 sigma_T c U_B <v_perp^2 / c^2>, U_B = B^2 / (2 mu0), <v_perp^2> = 2 kT / m
    return 2.0 * SIGMA_T * C * (1.0 / (2.0 * MU0)) * (2.0 * KEV / MEC2_J)


def sync_coeff_from_nrl_cgs() -> float:
    # NRL: 6.21e-28 W cm^3 / (G^2 eV) -> * (1e4 G/T)^2 * 1e3 (eV per keV) * 1e-6 (n: cm^-3 -> m^-3) * 1e6 (W/cm^3 -> W/m^3)
    return 6.21e-28 * 1e8 * 1e3 * 1e-6 * 1e6


def bh_sigmav(T: float, fuel: str) -> float:
    if fuel == "DT":
        bg, mrc2 = 34.3827, 1124656.0
        c1, c2, c3, c4, c5, c6, c7 = 1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3, 1.35000e-2, -1.06750e-4, 1.36600e-5
    else:
        bg, mrc2 = 68.7508, 1124572.0
        c1, c2, c3, c4, c5, c6, c7 = 5.51036e-10, 6.41918e-3, -2.02896e-3, -1.91080e-5, 1.35776e-4, 0.0, 0.0
    theta = T / (1.0 - T * (c2 + T * (c4 + T * c6)) / (1.0 + T * (c3 + T * (c5 + T * c7))))
    xi = (bg**2 / (4.0 * theta)) ** (1.0 / 3.0)
    return c1 * theta * math.sqrt(xi / (mrc2 * T**3)) * math.exp(-3.0 * xi) * 1e-6


def dhe3_balance(Ti: float, te_ti: float, B: float, pol: bool, coeff: float, ne: float = 2e20) -> dict:
    Te = te_ti * Ti
    n1 = n2 = ne / 3.0
    sv = bh_sigmav(Ti, "DHe3") * (1.5 if pol else 1.0)
    pf = n1 * n2 * sv * 18.35 * 1e3 * KEV
    t = Te / MEC2_KEV
    zeff = (n1 + 4 * n2) / ne
    pb = 5.344e-37 * ne**2 * math.sqrt(Te) * (zeff * (1 + 0.7936 * t + 1.874 * t * t) + 2.54 * t + 0.56 * t * t)
    ps = 0.03 * coeff * B**2 * ne * Te * (1 + 2.5 * t)
    return {"P_fus": pf / 1e6, "P_brem": pb / 1e6, "P_syn": ps / 1e6, "Q_rad_plus_syn": pf / (pb + ps)}


def check_f62_f66() -> dict:
    c_fp = sync_coeff_first_principles()
    c_nrl = sync_coeff_from_nrl_cgs()
    new62, old62 = load("F62"), load("F62", before=True)
    b = dhe3_balance(105.0, 1.0, 10.0, True, 6.21e-17)
    scan = [(T, dhe3_balance(T, 1.0, 10.0, True, 6.21e-17)["Q_rad_plus_syn"]) for T in np.linspace(15.0, 350.0, 68)]
    Tbest, Qbest = max(scan, key=lambda x: x[1])
    rp = new62["fuel_benchmarks"]["DHe3_spinpol_TeTi1p0"]
    f62 = {
        "coeff_first_principles_W_m3_T2_keV": c_fp,
        "coeff_from_NRL_cgs": c_nrl,
        "coeff_used_before": 6.21e-22,
        "coeff_used_after": 6.21e-17,
        "DHe3_spinpol_105keV": {
            "P_syn_before": old62["fuel_benchmarks"]["DHe3_spinpol_TeTi1p0"].get("P_syn_at_opt_MW_m3", None),
            "P_syn_after_repo": rp["P_syn_at_opt_MW_m3"],
            "P_syn_indep": b["P_syn"],
            "Q_rad_plus_syn_before": old62["fuel_benchmarks"]["DHe3_spinpol_TeTi1p0"]["peak_Q_rad_plus_syn"],
            "Q_rad_plus_syn_after_repo": rp["peak_Q_rad_plus_syn"],
            "Q_rad_plus_syn_indep": b["Q_rad_plus_syn"],
        },
        "DHe3_spinpol_scan_max": {
            "repo": rp["max_Q_rad_plus_syn_over_scan"],
            "repo_T_keV": rp["opt_Ti_keV_rad_plus_syn"],
            "indep": Qbest,
            "indep_T_keV": Tbest,
        },
        "phi_needed_for_Q1_at_105keV": None,
        "gates_after": new62["gates"],
        "status_after": new62["status"],
    }
    # phi that would give Q = 1 at 105 keV (diagnostic, not a gate)
    ps_unit = b["P_syn"] / 0.03
    f62["phi_needed_for_Q1_at_105keV"] = (b["P_fus"] - b["P_brem"]) / ps_unit
    f62["pass"] = bool(
        rel(c_fp, 6.21e-17) < 2e-3
        and rel(c_nrl, 6.21e-17) < 1e-9
        and rel(rp["P_syn_at_opt_MW_m3"], b["P_syn"]) < 1e-3
        and rel(rp["peak_Q_rad_plus_syn"], b["Q_rad_plus_syn"]) < 1e-3
        and rel(rp["max_Q_rad_plus_syn_over_scan"], Qbest) < 1e-3
        and abs(rp["opt_Ti_keV_rad_plus_syn"] - Tbest) < 1e-9
    )

    new66, old66 = load("F66"), load("F66", before=True)
    b66 = dhe3_balance(75.0, 0.85, 12.0, True, 6.21e-17)
    rf = (b66["P_brem"] + b66["P_syn"]) / b66["P_fus"]
    b66_old = dhe3_balance(75.0, 0.85, 12.0, True, 6.21e-22)
    rf_old = (b66_old["P_brem"] + b66_old["P_syn"]) / b66_old["P_fus"]
    pc = new66["part_c_dec_and_compact_reactors"]
    f_n = 0.032
    f66 = {
        "rad_frac_before_indep_with_buggy_coeff": rf_old,
        "rad_frac_after_repo": pc["baseline_75keV_12T_rad_frac_of_Pfus"],
        "rad_frac_indep": rf,
        "Q_plasma_max_power_balance_repo": pc["Q_plasma_max_power_balance"],
        "Q_plasma_max_power_balance_indep": 1.0 / (rf - (1.0 - f_n)),
        "Q_plasma_min_Qeng5_before": old66["part_c_dec_and_compact_reactors"]["Q_plasma_min_for_Qeng5_DHe3_DEC"],
        "Q_plasma_min_Qeng5_after": pc["Q_plasma_min_for_Qeng5_DHe3_DEC"],
        "gates_after": new66["gates"],
        "status_after": new66["status"],
    }
    f66["pass"] = bool(
        rel(f66["rad_frac_after_repo"], rf) < 1e-3
        and rel(f66["Q_plasma_max_power_balance_repo"], f66["Q_plasma_max_power_balance_indep"]) < 1e-3
    )
    return {"F62": f62, "F66": f66}


# --------------------------------------------------------------------------------------------
# F59: own Regge-Wheeler solver + own echo synthesis with exp(-4 pi omega M)
# --------------------------------------------------------------------------------------------
def r_of_rstar(rs: float) -> float:
    # r* = r + 2 ln(r/2 - 1)  (M = 1)  ->  r = 2 (1 + W(exp(r*/2 - 1)))
    x = rs / 2.0 - 1.0
    if x > 600:
        # asymptotic: r ~ r* - 2 ln(r/2 - 1); iterate
        r = rs
        for _ in range(50):
            r = rs - 2.0 * math.log(r / 2.0 - 1.0)
        return r
    return 2.0 * (1.0 + float(np.real(lambertw(math.exp(x)))))


def rw_scatter(om: float, rs_min: float = -80.0, rs_max: float = 900.0) -> tuple[complex, complex]:
    def V(rs: float) -> float:
        r = r_of_rstar(rs)
        f = 1.0 - 2.0 / r
        return f * (6.0 / r**2 - 6.0 / r**3)

    def rhs(rs, y):
        psi = y[0] + 1j * y[1]
        dpsi = y[2] + 1j * y[3]
        d2 = (V(rs) - om * om) * psi
        return [dpsi.real, dpsi.imag, d2.real, d2.imag]

    psi0 = np.exp(-1j * om * rs_min)
    dpsi0 = -1j * om * psi0
    sol = solve_ivp(rhs, (rs_min, rs_max), [psi0.real, psi0.imag, dpsi0.real, dpsi0.imag],
                    method="DOP853", rtol=1e-10, atol=1e-12)
    y = sol.y[:, -1]
    psi = y[0] + 1j * y[1]
    dpsi = y[2] + 1j * y[3]
    # first-order 1/r tail correction is ignored; rs_max = 900 makes it < 1e-3 at om >= 0.05
    a_in = 0.5 * (psi + 1j * dpsi / om) * np.exp(1j * om * rs_max)
    a_out = 0.5 * (psi - 1j * dpsi / om) * np.exp(-1j * om * rs_max)
    return 1.0 / a_in, a_out / a_in


def check_f59() -> dict:
    new, old = load("F59"), load("F59", before=True)
    pc = new["part_c_regge_wheeler_echo_waveforms"]
    om_R, om_I = 0.37367, 0.08896
    R_qnm = math.exp(-4.0 * math.pi * om_R)
    N, dt = 4096, 0.5
    t = np.arange(N) * dt
    om = 2.0 * math.pi * np.fft.rfftfreq(N, d=dt)
    H0 = (1.0 / (om_I - 1j * (om - om_R))) * np.exp(-1j * om * 20.0)
    H0[0] = 0.0
    h0 = np.fft.irfft(H0, n=N)
    A0 = float(np.max(np.abs(h0[(t >= 18.0) & (t <= 80.0)])))
    band = (om >= 0.05) & (om <= 0.90)
    Tf = np.zeros_like(om, dtype=complex)
    Rf = np.zeros_like(om, dtype=complex)
    unit = 0.0
    for i in np.where(band)[0]:
        T_c, R_c = rw_scatter(float(om[i]))
        Tf[i], Rf[i] = T_c, R_c
        unit = max(unit, abs(abs(T_c) ** 2 + abs(R_c) ** 2 - 1.0))
    T_q, _ = rw_scatter(om_R)
    res = {"R_wall_at_QNM_indep": R_qnm, "abs_T_at_QNM_indep": abs(T_q), "own_RW_unitarity_err": unit, "scenarios": []}
    ok = abs(R_qnm - [s for s in pc["echo_scenarios"] if s["scenario"] == "QCD_cavity_Boltzmann"][0]["R_wall_at_QNM"]) < 1e-9
    old_s = {s["scenario"]: s for s in old["part_c_regge_wheeler_echo_waveforms"]["echo_scenarios"]}
    for s in pc["echo_scenarios"]:
        L = s["L_cav_over_M"]
        Rw = 0.5 * np.ones_like(om) if s["scenario"].endswith("0p5") else np.exp(-4.0 * math.pi * om)
        ph = np.exp(-2j * om * L)
        K = Tf * Rw * ph / (1.0 - Rf * Rw * ph)
        h = np.fft.irfft(H0 * K, n=N)
        w = (t >= 20.0 + 2 * L - 60.0) & (t <= 20.0 + 2 * L + 60.0)
        A1 = float(np.max(np.abs(h[w]))) / A0
        row = {
            "scenario": s["scenario"],
            "A1_over_A0_before": old_s[s["scenario"]]["first_echo_A1_over_A0"],
            "A1_over_A0_after_repo": s["first_echo_A1_over_A0"],
            "A1_over_A0_indep": A1,
            "ET_SNR_before": old_s[s["scenario"]]["ET_echo_SNR_est"],
            "ET_SNR_after_repo": s["ET_echo_SNR_est"],
            "ET_SNR_indep": 200.0 * A1,
            "O5_SNR_after_repo": s["LIGO_O5_echo_SNR_est"],
            "rel_diff": rel(s["first_echo_A1_over_A0"], A1),
        }
        row["pass"] = bool(row["rel_diff"] < 0.15)
        ok &= row["pass"]
        res["scenarios"].append(row)
    res["gates_after"] = new["gates"]
    res["status_after"] = new["status"]
    res["pass"] = bool(ok)
    return res


# --------------------------------------------------------------------------------------------
# F57: dUrca T^4
# --------------------------------------------------------------------------------------------
def check_f57() -> dict:
    new, old = load("F57"), load("F57", before=True)
    # dimension check: lambda [MeV^3] = G_F^2 [MeV^-4] M^2 [MeV^2] mu_e [MeV] T^p  -> p = 4
    p_needed = 3 - (-4 + 2 + 1)
    worst = 0.0
    n = 0
    for key in ("Nucleon_Only", "Nucleon_plus_Delta"):
        for ro, rn in zip(old["part_a_hot_bns_bulk_viscosity"]["curves"][key], new["part_a_hot_bns_bulk_viscosity"]["curves"][key]):
            assert ro["n_over_n0"] == rn["n_over_n0"] and ro["T_MeV"] == rn["T_MeV"]
            if abs(ro["Y_Q_eq"] - rn["Y_Q_eq"]) > 1e-9:
                continue
            r = ro["ratio_dUrca_to_tot"]
            pred = r * ro["T_MeV"] ** 2 + (1.0 - r)
            got = rn["gamma_s_inv"] / ro["gamma_s_inv"]
            worst = max(worst, abs(got / pred - 1.0))
            n += 1
    g3n10 = next(r for r in new["part_a_hot_bns_bulk_viscosity"]["curves"]["Nucleon_Only"] if r["n_over_n0"] == 3.0 and r["T_MeV"] == 10.0)
    g3n10_old = next(r for r in old["part_a_hot_bns_bulk_viscosity"]["curves"]["Nucleon_Only"] if r["n_over_n0"] == 3.0 and r["T_MeV"] == 10.0)
    T_grid = sorted({r["T_MeV"] for r in new["part_a_hot_bns_bulk_viscosity"]["curves"]["Nucleon_Only"]})
    summ_new = new["part_a_hot_bns_bulk_viscosity"]["summary_by_density"]
    summ_old = old["part_a_hot_bns_bulk_viscosity"]["summary_by_density"]
    peaks = []
    for a, b in zip(summ_old, summ_new):
        peaks.append({
            "n_over_n0": b["n_over_n0"],
            "Delta_peak_T_before": a["Delta_peak_T_MeV"], "Delta_peak_T_after": b["Delta_peak_T_MeV"],
            "NoDelta_peak_T_before": a["NoDelta_peak_T_MeV"], "NoDelta_peak_T_after": b["NoDelta_peak_T_MeV"],
            "Delta_min_tau_ms_before": a["Delta_min_tau_damp_ms"], "Delta_min_tau_ms_after": b["Delta_min_tau_damp_ms"],
            "peak_ratio_before": a["peak_zeta_ratio_Delta_over_NoDelta"], "peak_ratio_after": b["peak_zeta_ratio_Delta_over_NoDelta"],
            "peak_interior_to_grid": bool(T_grid[0] < b["Delta_peak_T_MeV"] < T_grid[-1] and T_grid[0] < b["NoDelta_peak_T_MeV"] < T_grid[-1]),
        })
    gamma = g3n10["gamma_s_inv"]
    return {
        "T_power_required_by_dimensions": p_needed,
        "rows_compared": n,
        "max_rel_dev_gamma_ratio_vs_rT2_plus_1_minus_r": worst,
        "gamma_3n0_10MeV_NoDelta_before": g3n10_old["gamma_s_inv"],
        "gamma_3n0_10MeV_NoDelta_after": gamma,
        "gamma_within_decade_of_1e6": bool(1e5 <= gamma <= 1e7),
        "peaks": peaks,
        "gates_after": new["gates"],
        "status_after": new["status"],
        "pass": bool(p_needed == 4 and worst < 1e-3 and n > 0),
    }


# --------------------------------------------------------------------------------------------
# F60: instantaneous coverage
# --------------------------------------------------------------------------------------------
def check_f60() -> dict:
    new, old = load("F60"), load("F60", before=True)
    pa = new["part_a_submm_whiteholes_365ghz"]
    sky = 41252.96124941927
    om_planck = 8 * (math.pi / (4 * math.log(2))) * (4.94 / 60.0) ** 2
    fwhm_alma = math.degrees(1.13 * (C / 345e9) / 12.0)
    om_alma = (math.pi / (4 * math.log(2))) * fwhm_alma**2
    finst = {
        "Planck_HFI_353GHz": om_planck / sky,
        "SPT_3G_220GHz_equiv": 1.9 / sky,
        "CMB_S4_350GHz": 20.0 / sky,
        "ALMA_Band7_345GHz": om_alma / sky,
    }
    yrs = {"Planck_HFI_353GHz": 1.0, "SPT_3G_220GHz_equiv": 1.0, "CMB_S4_350GHz": 5.0, "ALMA_Band7_345GHz": 1.0}
    # rate at f_PBH = 1: rho_DM / (M T_univ), own unit conversion
    mpc_cm = 3.085677581491367e24
    yr_s = 3.15576e7
    ndot = 2.38e-30 / (2.77e26 * 1.38e10 * yr_s) * mpc_cm**3 * yr_s
    old_rows = {r["survey"]: r for r in old["part_a_submm_whiteholes_365ghz"]["transient_surveys_at_eta0p1"]}
    rows = []
    ok = True
    for r in pa["transient_surveys_at_eta0p1"]:
        V = 4.0 / 3.0 * math.pi * r["d_eff_cosmological_Mpc"] ** 3
        f_ind = min(1.0, 3.0 / (ndot * V * finst[r["survey"]] * yrs[r["survey"]]))
        row = {
            "survey": r["survey"],
            "f_sky_survey_area": r["f_sky"],
            "f_inst_repo": r["f_inst_instantaneous_coverage"],
            "f_inst_indep": finst[r["survey"]],
            "f_PBH_before": old_rows[r["survey"]]["f_PBH_max_transient_95CL"],
            "f_PBH_after_repo": r["f_PBH_max_transient_95CL"],
            "f_PBH_after_indep": f_ind,
            "weakening_factor": r["f_PBH_max_transient_95CL"] / old_rows[r["survey"]]["f_PBH_max_transient_95CL"],
            "rel_diff": rel(r["f_PBH_max_transient_95CL"], f_ind),
        }
        row["pass"] = bool(row["rel_diff"] < 1e-3)
        ok &= row["pass"]
        rows.append(row)
    return {"rate_at_fPBH1_Mpc3_yr_indep": ndot, "rate_repo": pa["local_rate_at_fPBH1_Mpc3_yr"], "rows": rows,
            "gates_after": new["gates"], "status_after": new["status"], "pass": bool(ok)}


def main() -> None:
    res: dict = {}
    res.update(check_f128_f132())
    res.update(check_f62_f66())
    res["F60"] = check_f60()
    res["F57"] = check_f57()
    res["F59"] = check_f59()
    res["all_pass"] = all(v["pass"] for k, v in res.items() if isinstance(v, dict) and "pass" in v)
    (HERE / "indep_results.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for k, v in res.items():
        if isinstance(v, dict):
            print(k, "pass =", v.get("pass"))
    print("all_pass =", res["all_pass"])


if __name__ == "__main__":
    main()
