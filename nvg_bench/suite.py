"""10-Test Standardized Physics Benchmark Engine for NVG-Bench."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import brentq

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIF_DIR = REPO_ROOT / "verification"
if str(VERIF_DIR) not in sys.path:
    sys.path.insert(0, str(VERIF_DIR))

import nvg_two_condensate_unified_audit as law2  # noqa: E402
import nvg_unified_calibration_envelope_probe as b6  # noqa: E402
import nvg_unified_dirac_hartree_probe as dh  # noqa: E402
import nvg_unified_hic_bns_thermal_bridge as b11  # noqa: E402
import nvg_unified_ns_microphysics_bridge as b9a  # noqa: E402
import nvg_unified_nuclear_benchmarks_bridge as b9b  # noqa: E402
import nvg_unified_trace_anomaly_dilaton_bridge as b10  # noqa: E402

from .models import CovariantModelSpec, get_builtin_model, list_builtin_models

GATE_NAMES: tuple[str, ...] = (
    "G1_vacuum_bounded_and_unique",
    "G2_saturation_in_empirical_window",
    "G3_causality_up_to_10n0",
    "G4_pulsar_mass_ge_2_08_Msun",
    "G5_tidal_and_radius_GW170817_NICER",
    "G6_zero_finite_nucleus_refit_k_fin_0",
    "G7_finite_nuclei_Pb208_Ca48_converged",
    "G8_ffm_positive_trace_anomaly_and_near_conformal",
    "G9_physical_bns_thermal_index_gt_1_3",
    "G10_rhic_bes_kurtosis_repulsive_suppression",
)


def run_benchmark(spec: CovariantModelSpec | str) -> dict[str, Any]:
    """Run all 10 multi-scale benchmarks on any CovariantModelSpec or built-in name."""
    if isinstance(spec, str):
        spec = get_builtin_model(spec)
    t0 = time.perf_counter()

    if spec.family == "nvg_two_condensate":
        p = b6.calibrate_envelope_point(
            float(spec.params["n0_fm3"]),
            float(spec.params["M_eff_over_M_N"]),
            float(spec.params["L_MeV"]),
            zeta_rmf=float(spec.params["zeta_RMF"]),
        )
        stab = law2.check_global_vacuum_stability(p)
        vac_ok = bool(stab["no_false_vacuum_or_runaway"])
        sym = b9b._compute_nvg_symmetry_observables(p)
        h_s = 0.004
        n0_v = float(p.n0_fm3)
        hc3_v = float(p.hbar_c) ** 3

        def _snm_epa(nf: float) -> float:
            nn_nat = nf * hc3_v
            st_z = law2.solve_zero_t_state(p, 0.5 * nn_nat, 0.5 * nn_nat)
            return float((st_z["eps"] / hc3_v) / nf - p.M_N)

        eb_s = [_snm_epa(n0_v + k * h_s) for k in (-2, -1, 0, 1, 2)]
        K_val = 9.0 * (n0_v**2) * ((-eb_s[0] + 16.0 * eb_s[1] - 30.0 * eb_s[2] + 16.0 * eb_s[3] - eb_s[4]) / (12.0 * h_s * h_s))
        sat = {
            "n0_fm3": n0_v,
            "B_over_A_MeV": float(eb_s[2]),
            "K_MeV": float(K_val),
            "M_eff_over_M_N": float(spec.params["M_eff_over_M_N"]),
            "J_MeV": float(sym["J_MeV"]),
            "L_MeV": float(sym["L_MeV"]),
            "K_sym_MeV": float(sym["K_sym_MeV"]),
        }

        def eval_beta(nf: float) -> dict[str, float]:
            return b9a._safe_solve_beta(p, nf)

        gc_guess = [(float(p.W0), 10.0, 5.0)]

        def eval_gc(T_val: float, mu_B: float) -> dict[str, Any]:
            res = b10.solve_gc_physical_branch(p, T_val, mu_B, n_quad=56, k_max=2800.0, guess=gc_guess[0])
            gc_guess[0] = (float(res["W_MeV"]), float(res["Phi_s_MeV"]), float(res["A0_MeV"]))
            return res

        # Evaluate Pb208 & Ca48 cleanly via SpectralDiracSolver and normalize keys
        fp_nvg = p.to_frozen_dict()
        pb_raw = dh.solve_nucleus_dirac_hartree(82, 126, fp_nvg, R_max=20.0, M_field=52, n_basis=32, n_quad=80, tol=1.0e-7)
        ca_raw = dh.solve_nucleus_dirac_hartree(20, 28, fp_nvg, R_max=16.0, M_field=52, n_basis=32, n_quad=80, tol=1.0e-7)

        def _norm_dh(r: dict[str, Any]) -> dict[str, Any]:
            return {
                "converged": bool(r["convergence"]["converged"]),
                "B_over_A_MeV": float(r["energies"]["B_over_A_eig_MeV"]),
                "R_ch_fm": float(r["radii"]["R_ch_fm"]),
                "Delta_R_np_fm": float(r["radii"]["Delta_R_np_fm"]),
            }

        nucl = {"Pb208": _norm_dh(pb_raw), "Ca48": _norm_dh(ca_raw)}

    elif spec.family == "cp_rmf":
        par = dict(spec.params)
        rmf_bulk = b9b._solve_rmf_bulk_and_ns(spec.name, par)
        vac_ok = bool(rmf_bulk["vacuum_audit"]["bounded_below"] and rmf_bulk["vacuum_audit"]["unique_vacuum"])
        sat = dict(rmf_bulk["saturation"])

        def eval_beta(nf: float) -> dict[str, float]:
            return b9b._solve_cp_rmf_beta_point(nf, par)

        def eval_gc(T_val: float, mu_B: float) -> dict[str, Any]:
            return b11._solve_rmf_gc_point(par, T_val, mu_B, n_quad=48, k_max=2600.0)

        pb208 = b9b._solve_rmf_nucleus(82, 126, par)
        ca48 = b9b._solve_rmf_nucleus(20, 28, par)
        nucl = {"Pb208": pb208, "Ca48": ca48}
    else:
        raise ValueError(f"Unsupported model family {spec.family!r}")

    # Cold beta-equilibrium EOS -> Causality 10 n0, TOV, Conformality, Direct Urca (computed once per model!)
    n_grid = np.unique(np.concatenate([np.linspace(0.06, 0.24, 12), np.linspace(0.28, 10.0 * sat["n0_fm3"], 38)]))
    beta_rows = [eval_beta(float(nf)) for nf in n_grid]
    eps_arr = np.array([r["eps_MeV_fm3"] for r in beta_rows])
    p_arr = np.array([r["P_MeV_fm3"] for r in beta_rows])
    cs2_arr = np.gradient(p_arr, eps_arr)
    causal_10n0 = bool(np.all((cs2_arr > 0.0) & (cs2_arr < 1.0)))

    delta_arr = (1.0 / 3.0) - p_arr / eps_arr
    delta_p_arr = (p_arr / eps_arr) - cs2_arr
    dc_arr = np.hypot(delta_arr, delta_p_arr)
    gamma_arr = cs2_arr * eps_arr / np.maximum(p_arr, 1.0e-12)

    mask_p = p_arr > 0.36
    eos = law2.TabulatedCrustCoreEOS(p_arr[mask_p], eps_arr[mask_p], crust_mode="dh_sly4")
    pc_hi = min(float(p_arr[-1]) * 0.92, 1100.0)
    pc_grid = np.geomspace(20.0, pc_hi, 14)
    tov_grid = [law2.solve_tov_tidal_star(eos, float(pc), rtol=1.0e-5, atol=1.0e-7, max_step=0.22) for pc in pc_grid]
    m_vals = [float(t[0]) for t in tov_grid]
    imax = int(np.argmax(m_vals))
    lo, hi = float(pc_grid[max(0, imax - 1)]), float(pc_grid[min(len(pc_grid) - 1, imax + 1)])
    fine_pc = np.linspace(lo, hi, 7)
    fine_m = [law2.solve_tov_tidal_star(eos, float(pc), rtol=1.0e-6, atol=1.0e-8, max_step=0.14)[0] for pc in fine_pc]
    jmax = int(np.argmax(fine_m))
    pc_mmax = float(fine_pc[jmax])
    m_max = float(fine_m[jmax])

    pc_14 = float(pc_grid[0])
    for i in range(imax):
        if m_vals[i] <= 1.4 <= m_vals[i + 1]:
            pc_14 = float(brentq(lambda x: law2.solve_tov_tidal_star(eos, float(x), rtol=1.0e-6, atol=1.0e-8, max_step=0.14)[0] - 1.4, float(pc_grid[i]), float(pc_grid[i + 1]), xtol=1.0e-3))
            break
    _, r_14, _, lam_14 = law2.solve_tov_tidal_star(eos, pc_14, rtol=1.0e-7, atol=1.0e-9, max_step=0.10)
    nc_mmax = float(np.interp(pc_mmax, p_arr, n_grid))
    conf = {
        "M_max_Msun": m_max,
        "R_1_4_km": float(r_14),
        "Lambda_1_4": float(lam_14),
        "Delta_Mmax": float(np.interp(nc_mmax, n_grid, delta_arr)),
        "d_c_Mmax": float(np.interp(nc_mmax, n_grid, dc_arr)),
        "gamma_Mmax": float(np.interp(nc_mmax, n_grid, gamma_arr)),
    }

    # Direct Urca check on beta_rows (durca_gap = x_p^(1/3) + x_e^(1/3) - (1 - x_p)^(1/3) >= 0)
    m_durca = None
    du_gaps = [
        (r["x_p"] ** (1.0 / 3.0) + r["x_e"] ** (1.0 / 3.0) - (1.0 - r["x_p"]) ** (1.0 / 3.0))
        if "x_e" in r
        else r.get("durca_gap_MeV", -1.0)
        for r in beta_rows
    ]
    for i in range(len(du_gaps) - 1):
        if du_gaps[i] < 0.0 <= du_gaps[i + 1]:
            p_du = float(0.5 * (p_arr[i] + p_arr[i + 1]))
            m_du_val = law2.solve_tov_tidal_star(eos, p_du, rtol=1.0e-5, atol=1.0e-7, max_step=0.22)[0]
            if m_du_val <= m_max:
                m_durca = float(m_du_val)
            break

    # Gate 9: Hot BNS thermal index Gamma_th at (n = 2 n0, T = 30 MeV) SNM
    n_bns = 2.0 * sat["n0_fm3"]
    nodes, weights = np.polynomial.legendre.leggauss(64)
    k_n = 0.5 * 3000.0 * (nodes + 1.0)
    wk_n = 0.5 * 3000.0 * weights
    if spec.family == "nvg_two_condensate":
        n_bns_nat = n_bns * (p.hbar_c**3)
        st_cold = law2.solve_zero_t_state(p, 0.5 * n_bns_nat, 0.5 * n_bns_nat)
        e_cold = st_cold["eps"] / (p.hbar_c**3)
        p_cold = st_cold["prs"] / (p.hbar_c**3)
        st_hot = b11._solve_fixed_density_T(p, n_bns, 30.0, 0.5, k_n, wk_n)
        gamma_th_2n0 = 1.0 + (st_hot["P_MeV_fm3"] - p_cold) / max(st_hot["eps_MeV_fm3"] - e_cold, 1.0e-9)
    else:
        st_cold = b9b._solve_cp_rmf_state(n_bns, 0.5, spec.params)
        e_cold = st_cold["eps_MeV_fm3"]
        p_cold = st_cold["P_MeV_fm3"]
        e_hot, p_hot = b11._solve_rmf_fixed_density_T(spec.params, n_bns, 30.0, k_n, wk_n)
        gamma_th_2n0 = 1.0 + (p_hot - p_cold) / max(e_hot - e_cold, 1.0e-9)

    # Gate 10: RHIC BES 7.7 GeV kurtosis kappa*sigma^2
    T_bes, mu_bes = b11.cleymans_freezeout(7.7)
    bes_cum = b11.compute_cumulants_at_point(eval_gc, T_bes, mu_bes)
    ks2_77 = float(bes_cum["kappa_sigma2"])

    runtime_s = time.perf_counter() - t0
    pb208 = nucl["Pb208"]
    ca48 = nucl["Ca48"]

    gates = {
        "G1_vacuum_bounded_and_unique": vac_ok,
        "G2_saturation_in_empirical_window": bool(0.14 <= sat["n0_fm3"] <= 0.17 and 200.0 <= sat["K_MeV"] <= 280.0 and 28.0 <= sat["J_MeV"] <= 36.0 and 40.0 <= sat["L_MeV"] <= 80.0),
        "G3_causality_up_to_10n0": causal_10n0,
        "G4_pulsar_mass_ge_2_08_Msun": bool(conf["M_max_Msun"] >= 2.08),
        "G5_tidal_and_radius_GW170817_NICER": bool(conf["Lambda_1_4"] <= 580.0 and conf["R_1_4_km"] <= 13.0),
        "G6_zero_finite_nucleus_refit_k_fin_0": bool(spec.k_fin_nuc == 0),
        "G7_finite_nuclei_Pb208_Ca48_converged": bool(pb208["converged"] and ca48["converged"] and pb208["Delta_R_np_fm"] > 0.0 and ca48["Delta_R_np_fm"] > 0.0),
        "G8_ffm_positive_trace_anomaly_and_near_conformal": bool(conf["Delta_Mmax"] > 0.0 and conf["d_c_Mmax"] < 0.20 and conf["gamma_Mmax"] < 1.75),
        "G9_physical_bns_thermal_index_gt_1_3": bool(1.30 < gamma_th_2n0 < 2.50),
        "G10_rhic_bes_kurtosis_repulsive_suppression": bool(0.0 < ks2_77 < 0.90),
    }
    passed_count = sum(1 for v in gates.values() if v)

    return {
        "model": spec.name,
        "family": spec.family,
        "k_bulk": spec.k_bulk,
        "k_fin_nuc": spec.k_fin_nuc,
        "gates_passed": passed_count,
        "gates_total": len(gates),
        "gates": gates,
        "runtime_seconds": float(runtime_s),
        "saturation": sat,
        "neutron_star": {
            "M_max_Msun": float(conf["M_max_Msun"]),
            "R_1_4_km": float(conf["R_1_4_km"]),
            "Lambda_1_4": float(conf["Lambda_1_4"]),
            "M_DUrca_Msun": m_durca,
            "max_cs2_up_to_10n0": float(np.max(cs2_arr)),
            "Delta_Mmax": float(conf["Delta_Mmax"]),
            "d_c_Mmax": float(conf["d_c_Mmax"]),
            "gamma_Mmax": float(conf["gamma_Mmax"]),
        },
        "finite_nuclei": {
            "Pb208_B_over_A_MeV": float(pb208["B_over_A_MeV"]),
            "Pb208_R_ch_fm": float(pb208["R_ch_fm"]),
            "Pb208_Delta_R_np_fm": float(pb208["Delta_R_np_fm"]),
            "Ca48_B_over_A_MeV": float(ca48["B_over_A_MeV"]),
            "Ca48_R_ch_fm": float(ca48["R_ch_fm"]),
            "Ca48_Delta_R_np_fm": float(ca48["Delta_R_np_fm"]),
        },
        "thermal_and_hic": {
            "BNS_Gamma_th_2n0_T30MeV": float(gamma_th_2n0),
            "RHIC_BES_7_7GeV_kappa_sigma2": float(ks2_77),
        },
    }


def run_benchmark_suite(models: Sequence[CovariantModelSpec | str] | None = None) -> list[dict[str, Any]]:
    targets = list(list_builtin_models()) if models is None else list(models)
    return [run_benchmark(m) for m in targets]
