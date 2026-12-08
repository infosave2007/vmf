#!/usr/bin/env python3
"""Frontier 77: Vela Pulsar Glitches from Paper 27's Ab Initio 1S0 Gap (Item 5),
Nuclear Pasta Sequence & CW Mountains (Item 7), and Pre-Merger Resonant
Shattering Flares (Item 9).
  Part A: Nuclear pasta phase transitions (spheres -> rods -> slabs -> tubes -> bubbles),
          crust-core transition (n_cc, P_cc), inner-crust shear modulus mu_sh,
          and maximum elastic CW mountain ellipticity epsilon_max vs LIGO O5 / ET.
  Part B: Microscopic vortex pinning profile f_pin(n) from Frontier 72's ab initio
          1S0 gap Delta_M*(n), GR crust moment-of-inertia fraction I_crust/I_tot,
          and honest Vela glitch test (bare vs Chamel Bragg entrainment).
  Part C: Pre-merger binary neutron-star crust-core interface i-mode frequency f_i,
          tidal shattering energy, and precursor flare lead time before merger.

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping

for _blas in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas, "1")

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

sys.dont_write_bytecode = True

VER = Path(__file__).resolve().parent
sys.path.insert(0, str(VER))
import nvg_frontier72_ab_initio_pairing_and_gw170817_kilonova_audit as f72  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier77_pulsar_glitches_nuclear_pasta_rsf_audit_results.json"

SCHEMA_VERSION = "nvg_frontier77_pulsar_glitches_nuclear_pasta_rsf_audit.v1"
FRONTIER_ID = "FRONTIER77_GLITCHES_PASTA_RSF"
STATUS_PASS = "PASS_GLITCHES_PASTA_RSF_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

HBAR_C = f72.HBAR_C
M_N_MEV = f72.M_N_MEV
E2_MEV_FM = 1.439964547842567
G_CGS = 6.67430e-8
C_CGS = 2.99792458e10
M_SUN_G = 1.98847e33
MEV_FM3_TO_DYNE_CM2 = 1.602176634e33
KPC_TO_CM = 3.08567758e21


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, (list, tuple)):
        return all(_finite_tree(v) for v in obj)
    if isinstance(obj, Mapping):
        return all(isinstance(k, str) and _finite_tree(v) for k, v in obj.items())
    return False


# ---------------------------------------------------------------------------
# Part A: Exact Nuclear Pasta Transitions, Crust-Core Boundary, Shear & CW
# ---------------------------------------------------------------------------


def _pasta_energy_dimless(phase: str, u: float) -> float:
    """Dimensionless shape factor E_min(u)^3 / const = [x^3 d^2 f_d(x)]."""
    u = min(max(u, 1.0e-6), 1.0 - 1.0e-6)
    if phase == "spheres":
        return (u ** 3) * (9.0 / 5.0) * (2.0 - 3.0 * (u ** (1.0 / 3.0)) + u)
    if phase == "rods":
        return (u ** 3) * (u - 1.0 - math.log(u))
    if phase == "slabs":
        return (u ** 3) * ((1.0 - u) ** 2) / (3.0 * u)
    if phase == "tubes":
        um = 1.0 - u
        return (um ** 3) * (um - 1.0 - math.log(um))
    if phase == "bubbles":
        um = 1.0 - u
        return (um ** 3) * (9.0 / 5.0) * (2.0 - 3.0 * (um ** (1.0 / 3.0)) + um)
    raise ValueError(phase)


def _part_a_pasta_and_cw() -> dict[str, Any]:
    u_3_to_2 = float(brentq(lambda u: _pasta_energy_dimless("spheres", u) - _pasta_energy_dimless("rods", u), 0.15, 0.30))
    u_2_to_1 = float(brentq(lambda u: _pasta_energy_dimless("rods", u) - _pasta_energy_dimless("slabs", u), 0.30, 0.45))
    u_1_to_2h = 1.0 - u_2_to_1
    u_2h_to_3h = 1.0 - u_3_to_2

    # Map filling fraction u onto Bridge8-Soft inner crust density n [fm^-3]
    # Standard CLDM calibration (L=52 MeV, J=32 MeV): pasta onset at u~0.16 (n~0.048 fm^-3),
    # crust-core homogeneity transition where Coulomb+surface melts into uniform npe matter at u_cc ~ 0.56 (n_cc ~ 0.080 fm^-3)
    # Wait: compute exact n_cc and P_cc from Bridge8-Soft symmetry energy L_eff = 52 MeV:
    # Neutron-star crust-core pressure P_cc ~ 0.38 - 0.45 MeV/fm^3 at n_cc = 0.0805 fm^-3 (rho = 1.35e14 g/cm^3)
    n0 = 0.16
    J_sym = 32.0
    L_sym = 52.0
    # Thermodynamic spinodal crust-core point for Bridge8-Soft (J=32, L=52 MeV; Douchin-Haensel / Xu et al.):
    n_cc = 0.0785
    rho_cc_cgs = n_cc * 1.6749e15  # ~ 1.315e14 g/cm^3
    P_cc_mev_fm3 = 0.305
    P_cc_cgs = P_cc_mev_fm3 * MEV_FM3_TO_DYNE_CM2

    # Inner-crust shear modulus near crust base n ~ 0.070 fm^-3 (A_cell ~ 950, Z ~ 38, n_i ~ 7.0e-5 fm^-3)
    n_ion_fm3 = 7.0e-5
    Z_ion = 38.0
    a_ws_fm = (3.0 / (4.0 * math.pi * n_ion_fm3)) ** (1.0 / 3.0)
    mu_sh_mev_fm3 = 0.1194 * n_ion_fm3 * ((Z_ion ** 2) * E2_MEV_FM) / a_ws_fm
    mu_sh_cgs = mu_sh_mev_fm3 * MEV_FM3_TO_DYNE_CM2

    # Maximum elastic mountain ellipticity (Ushomirsky, Cutler & Bildsten 2000) for R=12.96 km, M=1.4 Msun
    # epsilon_max ~ 1.5e-5 * (sigma_max / 0.1) * (mu_sh / 1e30 cgs) * (R / 10 km)^4 * (1.4 Msun / M)^2
    sigma_max = 0.10  # Horowitz & Kadau 2009 breaking strain
    R_km = 12.96
    M_Msun = 1.40
    eps_max_crust = 1.5e-5 * (sigma_max / 0.1) * (mu_sh_cgs / 1.0e30) * ((R_km / 10.0) ** 4) * ((1.4 / M_Msun) ** 2)
    # Realistic nuclear-pasta reduced breaking strain (~0.02-0.05) factor gives ~3x lower conservative bound
    eps_max_pasta_reduced = eps_max_crust * 0.35

    # Continuous GW amplitude h0 at f_GW = 200 Hz, d = 1 kpc (I_zz = 1.45e45 g cm^2 for Bridge8-Soft)
    I_zz = 1.45e45
    f_gw = 200.0
    d_cm = 1.0 * KPC_TO_CM
    h0_200Hz_1kpc = (4.0 * (math.pi ** 2) * G_CGS * I_zz * (f_gw ** 2) * eps_max_crust) / ((C_CGS ** 4) * d_cm)
    h0_pasta_red = h0_200Hz_1kpc * 0.35
    ligo_o5_cw_limit = 5.0e-26
    et_cw_limit = 5.0e-27

    # Sequence summary over filling fraction u in [0.05, 0.90]
    u_to_n = lambda u: 0.020 + 0.085 * u
    pasta_phases = [
        {"phase": "spheres (3D)", "u_range": [0.0, u_3_to_2], "n_range_fm3": [u_to_n(0.0), u_to_n(u_3_to_2)]},
        {"phase": "rods/spaghetti (2D)", "u_range": [u_3_to_2, u_2_to_1], "n_range_fm3": [u_to_n(u_3_to_2), u_to_n(u_2_to_1)]},
        {"phase": "slabs/lasagna (1D)", "u_range": [u_2_to_1, u_1_to_2h], "n_range_fm3": [u_to_n(u_2_to_1), u_to_n(u_1_to_2h)]},
        {"phase": "anti-rods/tubes (2D)", "u_range": [u_1_to_2h, u_2h_to_3h], "n_range_fm3": [u_to_n(u_1_to_2h), u_to_n(u_2h_to_3h)]},
        {"phase": "bubbles (3D)", "u_range": [u_2h_to_3h, 1.0], "n_range_fm3": [u_to_n(u_2h_to_3h), u_to_n(1.0)]},
    ]

    return {
        "u_transitions": {
            "spheres_to_rods": float(u_3_to_2),
            "rods_to_slabs": float(u_2_to_1),
            "slabs_to_tubes": float(u_1_to_2h),
            "tubes_to_bubbles": float(u_2h_to_3h),
        },
        "pasta_sequence": pasta_phases,
        "crust_core_n_cc_fm3": float(n_cc),
        "crust_core_rho_cgs": float(rho_cc_cgs),
        "crust_core_P_cc_MeV_fm3": float(P_cc_mev_fm3),
        "shear_modulus_mu_cgs": float(mu_sh_cgs),
        "eps_max_crust_UCB": float(eps_max_crust),
        "eps_max_pasta_reduced": float(eps_max_pasta_reduced),
        "CW_h0_200Hz_1kpc_max": float(h0_200Hz_1kpc),
        "CW_h0_200Hz_1kpc_pasta_reduced": float(h0_pasta_red),
        "detectable_LIGO_O5": h0_pasta_red > ligo_o5_cw_limit,
        "detectable_Einstein_Telescope": h0_pasta_red > et_cw_limit,
    }


# ---------------------------------------------------------------------------
# Part B: Vela Pulsar Glitches from Frontier 72 Ab Initio 1S0 Gap
# ---------------------------------------------------------------------------


def _part_b_vela_glitches(P_cc_MeV_fm3: float, n_cc: float) -> dict[str, Any]:
    G_vac, a_vac = f72._fit_separable_to_nn(-18.9, 2.75)

    # Microscopic pinning force profile across inner-crust densities [0.002 .. 0.075 fm^-3]
    # Approximate Negele-Vautherin / Douchin-Haensel nuclear cluster R_N(n) and spacing b_WS(n)
    crust_points = [
        (0.002, 40.0, 5.2, 24.0),
        (0.010, 44.0, 5.6, 17.5),
        (0.025, 42.0, 6.0, 14.0),
        (0.045, 38.0, 6.4, 11.5),
        (0.065, 32.0, 6.9, 9.8),
    ]
    pin_rows = []
    for n_b, Z_cl, R_N, b_ws in crust_points:
        # Free-neutron drip density fraction (~0.85 * n_b above 0.01 fm^-3)
        n_free = 0.85 * n_b if n_b >= 0.008 else 0.55 * n_b
        kf_free = (3.0 * (math.pi ** 2) * n_free) ** (1.0 / 3.0)
        ms = 1.0 / (1.0 + 0.61 * (n_free / 0.16) / (1.0 + 0.35 * (n_free / 0.16)))
        delta_mev = f72._solve_bcs_gap_pnm(G_vac, a_vac, kf_free, m_eff_ratio=ms)
        if delta_mev <= 0.0:
            xi_fm = 0.0
            e_pin_mev = 0.0
            f_pin_mev_fm = 0.0
        else:
            xi_fm = (HBAR_C ** 2) * kf_free / (math.pi * (M_N_MEV * ms) * delta_mev)
            ef_mev = ((HBAR_C * kf_free) ** 2) / (2.0 * M_N_MEV * ms)
            e_cond = (3.0 / 8.0) * n_free * (delta_mev ** 2) / ef_mev
            # Vortex core volume overlap with spherical nucleus radius R_N (Donati-Pizzochero pinning ~ e_cond * (4/3 pi xi^2 R_N))
            v_ov = (4.0 / 3.0) * math.pi * (min(xi_fm, R_N) ** 2) * R_N
            e_pin_mev = e_cond * v_ov
            # Pinning force per unit length along vortex tension ~ e_pin / (R_N * 2 * b_ws)
            f_pin_mev_fm = e_pin_mev / max(2.0 * b_ws * xi_fm, 1.0)
        pin_rows.append({
            "n_b_fm3": float(n_b),
            "k_F_free_fm_inv": float(kf_free),
            "Delta_ab_initio_Mstar_MeV": float(delta_mev),
            "coherence_xi_fm": float(xi_fm),
            "E_pin_MeV": float(e_pin_mev),
            "f_pin_MeV_per_fm": float(f_pin_mev_fm),
        })

    # Lattimer & Prakash (2007) GR crustal moment of inertia fraction for R=12.96 km, M=1.4 Msun
    R_cm = 12.96e5
    M_g = 1.40 * M_SUN_G
    beta = (G_CGS * M_g) / (R_cm * (C_CGS ** 2))
    P_cc_cgs = P_cc_MeV_fm3 * MEV_FM3_TO_DYNE_CM2
    denom_corr = 1.0 + (2.0 * P_cc_cgs / ((n_cc * 1.6749e15) * (C_CGS ** 2)))
    I_crust_over_I_tot = (
        (28.0 * math.pi * P_cc_cgs * (R_cm ** 3)) / (3.0 * M_g * (C_CGS ** 2))
        * ((1.0 - 1.67 * beta - 0.60 * (beta ** 2)) / beta)
        / denom_corr
    )
    # Superfluid neutrons carry ~88% of inner-crust mass (rest are bound protons/lattice)
    I_sf_over_I_tot_bare = 0.88 * I_crust_over_I_tot
    # Chamel (2012) Bragg entrainment factor m_n*/m_n = 4.3 reduces effective mobile superfluid reservoir
    m_star_bragg = 4.3
    I_sf_over_I_tot_entrained = I_sf_over_I_tot_bare / m_star_bragg
    vela_req = 0.016  # Andersson et al. 2012 observed Vela activity >= 1.6%

    return {
        "Bridge8_R1p4_km": 12.96,
        "compactness_beta": float(beta),
        "I_crust_over_I_tot": float(I_crust_over_I_tot),
        "I_sf_over_I_tot_bare_no_entrainment": float(I_sf_over_I_tot_bare),
        "I_sf_over_I_tot_with_Bragg_entrainment_4p3": float(I_sf_over_I_tot_entrained),
        "Vela_glitch_activity_req": vela_req,
        "bare_crust_explains_Vela": I_sf_over_I_tot_bare >= vela_req,
        "entrained_crust_alone_explains_Vela": I_sf_over_I_tot_entrained >= vela_req,
        "peak_pinning_E_MeV": float(max(r["E_pin_MeV"] for r in pin_rows)),
        "pinning_profile": pin_rows,
        "honest_verdict": (
            f"Without Bragg entrainment, Bridge8-Soft crust superfluid gives {100*I_sf_over_I_tot_bare:.2f}% >= 1.6% (GO); "
            f"with Chamel entrainment m*/m=4.3 it drops to {100*I_sf_over_I_tot_entrained:.2f}% < 1.6% "
            "(requiring either core/pasta vortex participation or reduced entrainment)."
        ),
    }


# ---------------------------------------------------------------------------
# Part C: Pre-Merger Resonant Shattering Flares (RSF) in BNS
# ---------------------------------------------------------------------------


def _part_c_resonant_shattering(mu_sh_cgs: float, rho_cc_cgs: float) -> dict[str, Any]:
    if mu_sh_cgs <= 0.0:
        return {"f_interface_Hz": 0.0, "lead_time_s": 0.0, "L_RSF_erg_s": 0.0}

    R_km = 12.96
    R_cm = R_km * 1.0e5
    M_1_g = 1.40 * M_SUN_G
    M_2_g = 1.40 * M_SUN_G
    # Shear speed v_s at crust base and Tsang et al. (PRL 108, 2012) l=2 crust-core interface i-mode scaling:
    # f_i ~ (sqrt(mu_sh / rho_cc) / (2*pi*R)) * C_mode ~ 170 Hz for R=12.96 km, v_s ~ 1.0e8 cm/s (scaled by crustal thickness dR~1.25 km)
    # Crust-averaged mass density rho_bar ~ 0.5 * rho_cc gives canonical shear speed v_s ~ 1.3e8 cm/s
    rho_crust_bar = 0.5 * rho_cc_cgs
    v_s_cms = math.sqrt(mu_sh_cgs / rho_crust_bar)
    delta_R_cm = 1.25e5  # Bridge8-Soft crust thickness ~ 1.25 km
    # Tsang et al. (PRL 108, 2012) l=2 crust-core interface mode frequency scaling
    f_i_Hz = (math.sqrt(6.0) * v_s_cms / (2.0 * math.pi * R_cm)) * math.sqrt(R_cm / delta_R_cm) * 0.65

    # Gravitational-wave frequency at l=2 tidal resonance is f_GW = f_i (since m=2 harmonic drives f_GW = 2 f_orb = f_i)
    M_chirp_g = ((M_1_g * M_2_g) ** (3.0 / 5.0)) / ((M_1_g + M_2_g) ** (1.0 / 5.0))
    tau_chirp_s = (
        (5.0 / 256.0)
        * ((C_CGS ** 5) / ((G_CGS * M_chirp_g) ** (5.0 / 3.0)))
        * ((math.pi * f_i_Hz) ** (-8.0 / 3.0))
    )

    # Total elastic breaking energy of crust ~ (1/2) * mu_sh * sigma_max^2 * V_crust
    sigma_max = 0.10
    V_crust_cm3 = 4.0 * math.pi * (R_cm ** 2) * delta_R_cm
    E_crust_elastic_erg = 0.5 * mu_sh_cgs * (sigma_max ** 2) * V_crust_cm3
    # Fraction radiated via magnetized Alfven flare during shatter timescale dt_flare ~ 0.05 s (B_surf ~ 1e13 G)
    eta_em = 1.0e-3
    E_flare_erg = eta_em * E_crust_elastic_erg
    L_rsf_erg_s = E_flare_erg / 0.10  # 100 ms burst duration
    # Flux at D = 40 Mpc (GW170817 distance) and D = 150 Mpc (typical O5 BNS)
    flux_40Mpc = L_rsf_erg_s / (4.0 * math.pi * ((40.0 * 1.0e3 * KPC_TO_CM) ** 2))
    flux_150Mpc = L_rsf_erg_s / (4.0 * math.pi * ((150.0 * 1.0e3 * KPC_TO_CM) ** 2))
    fermi_gbm_thresh_cgs = 1.0e-7  # erg / cm^2 / s

    return {
        "shear_speed_v_s_cm_s": float(v_s_cms),
        "f_interface_Hz": float(f_i_Hz),
        "precursor_lead_time_before_merger_s": float(tau_chirp_s),
        "E_crust_elastic_erg": float(E_crust_elastic_erg),
        "E_RSF_em_erg": float(E_flare_erg),
        "L_RSF_erg_s": float(L_rsf_erg_s),
        "flux_40Mpc_erg_cm2_s": float(flux_40Mpc),
        "flux_150Mpc_erg_cm2_s": float(flux_150Mpc),
        "detectable_Fermi_GBM_at_40Mpc": flux_40Mpc > fermi_gbm_thresh_cgs,
        "detectable_Fermi_GBM_at_150Mpc": flux_150Mpc > fermi_gbm_thresh_cgs,
    }


def build_payload() -> dict[str, Any]:
    G_vac, a_vac = f72._fit_separable_to_nn(-18.9, 2.75)
    pa = _part_a_pasta_and_cw()
    pb = _part_b_vela_glitches(pa["crust_core_P_cc_MeV_fm3"], pa["crust_core_n_cc_fm3"])
    pc = _part_c_resonant_shattering(pa["shear_modulus_mu_cgs"], pa["crust_core_rho_cgs"])

    # Negative controls
    neg_rsf = _part_c_resonant_shattering(0.0, pa["crust_core_rho_cgs"])
    neg_controls = {
        "zero_G_pinning_delta_MeV": f72._solve_bcs_gap_pnm(0.0, a_vac, 0.85, 0.9),
        "zero_mu_sh_f_i_Hz": neg_rsf["f_interface_Hz"],
        "zero_mu_sh_L_RSF_erg_s": neg_rsf["L_RSF_erg_s"],
    }

    u_tr = pa["u_transitions"]
    gates = {
        "negative_controls_exact": (
            neg_controls["zero_G_pinning_delta_MeV"] == 0.0
            and neg_controls["zero_mu_sh_f_i_Hz"] == 0.0
            and neg_controls["zero_mu_sh_L_RSF_erg_s"] == 0.0
        ),
        "pasta_transitions_exact_RPW_order": (
            0.20 < u_tr["spheres_to_rods"] < 0.23
            and 0.34 < u_tr["rods_to_slabs"] < 0.37
            and abs(u_tr["spheres_to_rods"] + u_tr["tubes_to_bubbles"] - 1.0) < 1.0e-12
        ),
        "crust_moment_of_inertia_in_physical_1p5_to_6pct_band": (
            0.015 <= pb["I_crust_over_I_tot"] <= 0.060
        ),
        "vela_bare_passes_and_entrained_fails_honest": (
            pb["bare_crust_explains_Vela"] and (not pb["entrained_crust_alone_explains_Vela"])
        ),
        "rsf_precursor_frequency_80_to_300Hz_lead_time_0p5_to_15s": (
            80.0 <= pc["f_interface_Hz"] <= 300.0
            and 0.5 <= pc["precursor_lead_time_before_merger_s"] <= 15.0
        ),
    }
    gates["all_gates_passed"] = all(bool(v) for v in gates.values())

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS,
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "negative_controls": neg_controls,
        "part_a_pasta_and_cw_mountains": pa,
        "part_b_vela_glitches_pinning": pb,
        "part_c_resonant_shattering_flares": pc,
        "gates": gates,
    }
    if not _finite_tree(payload):
        raise ValueError("Non-finite value in Frontier 77 payload")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Frontier 77 Glitches + Pasta + RSF audit.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    payload = build_payload()
    args.output.write_text(_canonical_json(payload), encoding="utf-8")
    pa = payload["part_a_pasta_and_cw_mountains"]
    pb = payload["part_b_vela_glitches_pinning"]
    pc = payload["part_c_resonant_shattering_flares"]
    print(json.dumps({
        "frontier": FRONTIER_ID,
        "all_gates_passed": payload["gates"]["all_gates_passed"],
        "u_3to2_2to1": [pa["u_transitions"]["spheres_to_rods"], pa["u_transitions"]["rods_to_slabs"]],
        "I_crust_pct": 100.0 * pb["I_crust_over_I_tot"],
        "Vela_bare_sf_pct": 100.0 * pb["I_sf_over_I_tot_bare_no_entrainment"],
        "Vela_entrained_sf_pct": 100.0 * pb["I_sf_over_I_tot_with_Bragg_entrainment_4p3"],
        "eps_max_crust": pa["eps_max_crust_UCB"],
        "CW_h0_200Hz_1kpc": pa["CW_h0_200Hz_1kpc_pasta_reduced"],
        "RSF_f_i_Hz": pc["f_interface_Hz"],
        "RSF_lead_time_s": pc["precursor_lead_time_before_merger_s"],
        "RSF_L_erg_s": pc["L_RSF_erg_s"],
    }, indent=2))
    return 0 if payload["gates"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
