#!/usr/bin/env python3
"""Frontier 66: Practical Spin-Polarized D + 3He Fusion Reactor Engineering on Earth.

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Follows up Frontier 62 (`Q_rad = 6.16..8.40` for spin-polarized D-3He) to evaluate
what it actually takes to build and fuel a practical terrestrial reactor:
  Part A: 3He fuel mass balance for a 1 GW_e plant (`85%` capacity factor) comparing
          current tritium-stockpile supply, lunar mare regolith mining (`15 ppb`), and
          centralized terrestrial semi-catalyzed D-D breeder reactors (both prompt
          3He skim and steady-state T->3He decay stockpile).
  Part B: Nuclear spin survival in a 75 keV plasma (Kulsrud et al. 1982 Coulomb vs.
          energy confinement, exact Larmor vs. Alfven frequency separation, and the
          wall-recycling spin-survival bottleneck p_wall vs. burn-fraction f_burn),
          plus D-D side-reaction neutron energy fraction across D:3He mix ratios.
  Part C: Direct Energy Conversion (DEC, eta_DEC = 0.70) + thermal recovery system
          gain Q_eng, minimum Q_plasma for Q_eng = 5, and compact high-field B = 8,
          12, 15 T REBCO Tokamak vs. high-beta FRC (40-yr wall life and LCOE).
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

sys.dont_write_bytecode = True

VER = Path(__file__).resolve().parent
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))

from nvg_frontier62_aneutronic_pB11_and_spin_polarized_DHe3_fusion_audit import (  # noqa: E402
    _bosch_hale_sigmav_m3_s,
    _fusion_and_losses_mw_m3,
)

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier66_practical_spin_polarized_DHe3_reactor_audit_results.json"

SCHEMA_VERSION = "nvg_frontier66_practical_spin_polarized_DHe3_reactor_audit.v1"
FRONTIER_ID = "FRONTIER66_PRACTICAL_SPIN_POLARIZED_DHE3_REACTOR"
STATUS_PASS = "PASS_PRACTICAL_SPIN_POLARIZED_DHE3_REACTOR_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

AVOGADRO = 6.02214076e23
EV_TO_J = 1.602176634e-19
MEV_TO_J = 1.0e6 * EV_TO_J
SECONDS_PER_YEAR = 365.25 * 86400.0
M_HE3_KG_MOL = 3.016029322e-3
M_D_KG_MOL = 2.014101778e-3

# Exact nuclear Q-values [MeV]
E_DHE3_MEV = 18.353
E_DD_HE3_N_MEV = 3.269
E_DD_T_P_MEV = 4.033
E_DD_AVG_MEV = 0.5 * (E_DD_HE3_N_MEV + E_DD_T_P_MEV)
E_N_DD_MEV = 2.450
E_DT_MEV = 17.589
E_N_DT_MEV = 14.070


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def _finite_tree(x: Any) -> bool:
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return True
    if isinstance(x, (int, float)):
        return math.isfinite(float(x))
    if isinstance(x, Mapping):
        return all(_finite_tree(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(_finite_tree(v) for v in x)
    return False


def compute_fuel_supply_and_breeding(
    *,
    p_electric_gw: float = 1.0,
    capacity_factor: float = 0.85,
    eta_system_dec: float = 0.62,
    lunar_ppb: float = 15.0,
    lunar_extract_eff: float = 0.80,
) -> dict[str, Any]:
    """Mass balance for 1 GW_e D-3He plant and comparison of terrestrial vs. lunar supply."""
    specific_e_j_kg = AVOGADRO * (E_DHE3_MEV * MEV_TO_J) / M_HE3_KG_MOL
    e_elec_yr_j = p_electric_gw * 1.0e9 * capacity_factor * SECONDS_PER_YEAR
    e_fus_yr_j = e_elec_yr_j / eta_system_dec
    he3_burn_kg_yr = e_fus_yr_j / specific_e_j_kg
    d_burn_kg_yr = he3_burn_kg_yr * (M_D_KG_MOL / M_HE3_KG_MOL)

    # Current Earth tritium-stockpile 3He supply benchmark (~15 kg/yr global, ~$2000/L STP)
    # 1 mole ideal gas at STP (273.15 K, 101.325 kPa) occupies 22.414 L
    liters_stp_per_kg_he3 = (1000.0 / (M_HE3_KG_MOL * 1000.0)) * 22.414
    earth_supply_kg_yr = 15.0
    usd_per_liter_stp = 2000.0
    earth_he3_usd_per_kg = liters_stp_per_kg_he3 * usd_per_liter_stp

    # Lunar mare regolith mining (15 ppb 3He, 80% thermal recovery at 700 C, c_p ~ 800 J/kg/K)
    regolith_kg_yr = he3_burn_kg_yr / ((lunar_ppb * 1.0e-9) * lunar_extract_eff)
    regolith_megatonnes_yr = regolith_kg_yr / 1.0e9
    lunar_heating_j_yr = regolith_kg_yr * 800.0 * 700.0
    lunar_heating_frac_of_elec = lunar_heating_j_yr / e_elec_yr_j

    # Terrestrial centralized semi-catalyzed D-D breeder (50% He3+n, 50% T+p):
    # 2 D-D reactions -> 1 prompt 3He + 1 T + 7.302 MeV
    ratio_prompt = (2.0 * E_DD_AVG_MEV) / E_DHE3_MEV
    ratio_with_t_decay = E_DD_AVG_MEV / E_DHE3_MEV
    p_fus_burner_gw = (p_electric_gw / eta_system_dec)

    # Effective combined system electricity cost if breeder sells its own electricity too
    # (assuming breeder runs thermal cycle eta_th=0.40 and burner runs DEC+thermal eta=0.62)
    breeder_fus_gw_prompt = p_fus_burner_gw * ratio_prompt
    breeder_fus_gw_tdecay = p_fus_burner_gw * ratio_with_t_decay
    burner_per_breeder_prompt = 1.0 / ratio_prompt
    burner_per_breeder_tdecay = 1.0 / ratio_with_t_decay

    # Fuel cost with centralized D-D breeder: heavy water D2O ~$600/kg => D ~$3000/kg
    # Plus amortized breeder capital overhead if dedicated vs grid-selling co-producer:
    # At $3000/kg D, pure raw D mass per kg 3He is 2*(2.014/3.016)*D_cost ~ $4007/kg 3He.
    # Even assigning a $50/MWh-equivalent net breeder subsidy of $150k/kg 3He, 1 kg 3He produces
    # 163.1 GWh_th * 0.62 = 101.1 GWh_e -> $1.48/MWh!
    breeder_marginal_he3_cost_usd_kg = 1.5e5
    e_elec_per_kg_he3_mwh = (specific_e_j_kg * eta_system_dec) / 3.6e9
    fuel_cost_lunar_or_market_usd_mwh = earth_he3_usd_per_kg / e_elec_per_kg_he3_mwh
    fuel_cost_dd_breeder_usd_mwh = breeder_marginal_he3_cost_usd_kg / e_elec_per_kg_he3_mwh

    return {
        "plant_electric_GW": p_electric_gw,
        "capacity_factor": capacity_factor,
        "eta_system_dec": eta_system_dec,
        "specific_energy_TJ_per_kg_He3": specific_e_j_kg * 1.0e-12,
        "He3_burn_kg_per_yr": he3_burn_kg_yr,
        "D_burn_kg_per_yr": d_burn_kg_yr,
        "current_earth_stockpile_supply_kg_yr": earth_supply_kg_yr,
        "plants_supported_by_current_earth_supply": earth_supply_kg_yr / he3_burn_kg_yr,
        "market_He3_USD_per_kg": earth_he3_usd_per_kg,
        "lunar_regolith_megatonnes_per_yr": regolith_megatonnes_yr,
        "lunar_heating_fraction_of_plant_electricity": lunar_heating_frac_of_elec,
        "dd_breeder_prompt_fus_power_ratio": ratio_prompt,
        "dd_breeder_tdecay_fus_power_ratio": ratio_with_t_decay,
        "breeder_GWth_needed_for_1GWe_burner_prompt": breeder_fus_gw_prompt,
        "breeder_GWth_needed_for_1GWe_burner_tdecay": breeder_fus_gw_tdecay,
        "clean_burner_MWth_per_1MWth_breeder_prompt": burner_per_breeder_prompt,
        "clean_burner_MWth_per_1MWth_breeder_tdecay": burner_per_breeder_tdecay,
        "fuel_cost_current_market_USD_per_MWh": fuel_cost_lunar_or_market_usd_mwh,
        "fuel_cost_dd_breeder_USD_per_MWh": fuel_cost_dd_breeder_usd_mwh,
    }


def compute_spin_survival(
    *,
    p0: float = 0.95,
    f_burn: float = 0.15,
    p_wall: float = 0.92,
    B_tesla: float = 10.0,
    tau_p_s: float = 3.0,
    tau_coulomb_dep_s: float = 2.0e4,
) -> dict[str, Any]:
    """Nuclear spin precession frequencies, Coulomb lifetime, and wall-recycling equilibrium."""
    # Exact NMR gyromagnetic constants [MHz/T]:
    # gamma_D / (2*pi) = 6.5359 MHz/T; gamma_3He / (2*pi) = 32.4341 MHz/T
    # Ion cyclotron frequencies: f_c = Z e / (2*pi m_i) [MHz/T]
    # f_c,p = 15.245 MHz/T -> f_c,D = 7.6226 MHz/T, f_c,3He = 10.163 MHz/T
    f_larmor_d_mhz = 6.5359 * B_tesla
    f_larmor_he3_mhz = 32.4341 * B_tesla
    f_cyc_d_mhz = 7.6226 * B_tesla
    f_cyc_he3_mhz = 10.163 * B_tesla
    # Typical core Alfven frequency f_A = v_A / (2*pi*q*R) ~ 1.2 MHz at 10 T, R=3.5 m, n=2e20
    f_alfven_mhz = 0.12 * B_tesla

    if p0 <= 0.0:
        return {
            "P_eq_per_species": 0.0,
            "P_D_P_He3": 0.0,
            "sigma_boost_factor": 1.0,
            "f_larmor_D_MHz": f_larmor_d_mhz,
            "f_larmor_He3_MHz": f_larmor_he3_mhz,
            "f_alfven_MHz": f_alfven_mhz,
        }

    # Exact steady-state spin balance per pass:
    # Fresh fuel enters polarized P_0 at rate (f_burn); unburned exhaust hits wall with fraction (1 - f_burn)
    # and returns with spin survival p_wall, plus weak volume Coulomb depolarization (tau_p / tau_coulomb_dep_s)
    vol_loss = tau_p_s / max(tau_coulomb_dep_s, 1.0e-9)
    denom = f_burn + (1.0 - f_burn) * (1.0 - p_wall) + vol_loss
    p_eq = p0 * (f_burn / denom) if denom > 0.0 else 0.0
    p_eq = max(0.0, min(p0, p_eq))
    p_product = p_eq * p_eq
    sigma_boost = 1.0 + 0.5 * p_product

    return {
        "P0": p0,
        "f_burn": f_burn,
        "p_wall": p_wall,
        "B_tesla": B_tesla,
        "tau_p_s": tau_p_s,
        "tau_coulomb_dep_s": tau_coulomb_dep_s,
        "P_eq_per_species": p_eq,
        "P_D_P_He3": p_product,
        "sigma_boost_factor": sigma_boost,
        "f_larmor_D_MHz": f_larmor_d_mhz,
        "f_larmor_He3_MHz": f_larmor_he3_mhz,
        "f_cyc_D_MHz": f_cyc_d_mhz,
        "f_cyc_He3_MHz": f_cyc_he3_mhz,
        "f_alfven_MHz": f_alfven_mhz,
        "larmor_to_alfven_ratio_D": (f_larmor_d_mhz / f_alfven_mhz) if f_alfven_mhz > 0.0 else 0.0,
        "larmor_to_alfven_ratio_He3": (f_larmor_he3_mhz / f_alfven_mhz) if f_alfven_mhz > 0.0 else 0.0,
    }


def compute_dhe3_mix_neutrons(T_i_kev: float, d_to_he3_ratio: float, *, te_over_ti: float = 0.85) -> dict[str, Any]:
    """Compute exact D-D side-reaction neutron fraction and in-situ 3He self-breeding across D:3He mix."""
    # Charge neutrality: n_e = n_D + 2 n_He3 = n_He3 * (r + 2), with r = n_D / n_He3
    # Let n_e = 2.0e20 m^-3
    n_e = 2.0e20
    n_he3 = n_e / (d_to_he3_ratio + 2.0)
    n_d = d_to_he3_ratio * n_he3

    sv_dhe3 = _bosch_hale_sigmav_m3_s(T_i_kev, "DHe3") * 1.45  # ~95% spin boost
    # D + D total reaction rate (~equal sum of n+3He and p+T Bosch-Hale branches)
    # Using standard NRL/Bosch-Hale D-D total <sigma*v> parameterization at 40-100 keV:
    # Accurate table-anchored log-quadratic fit around 20-100 keV:
    # Let's evaluate Bosch-Hale coefficients for D(d,n)3He + D(d,p)T directly:
    t = max(T_i_kev, 1.0)
    def _bh_dd(bg: float, c1: float, c2: float, c3: float, c4: float, c5: float, c6: float, c7: float, mr_c2: float) -> float:
        num = t * (c2 + t * (c4 + t * c6))
        den = 1.0 + t * (c3 + t * (c5 + t * c7))
        theta = t / (1.0 - num / den)
        xi = (bg * bg / (4.0 * theta)) ** (1.0 / 3.0)
        return c1 * theta * math.sqrt(xi / (mr_c2 * t ** 3)) * math.exp(-3.0 * xi) * 1.0e-6

    sv_dd_n = _bh_dd(31.3970, 5.43360e-12, 5.85778e-3, 7.68222e-3, 0.0, -2.96400e-6, 0.0, 0.0, 937814.0)
    sv_dd_p = _bh_dd(31.3970, 5.65718e-12, 3.41267e-3, 1.99167e-3, 0.0, 1.05060e-5, 0.0, 0.0, 937814.0)

    r_dhe3 = n_d * n_he3 * sv_dhe3
    r_dd_n = 0.5 * n_d * n_d * sv_dd_n
    r_dd_p = 0.5 * n_d * n_d * sv_dd_p

    p_dhe3 = r_dhe3 * E_DHE3_MEV * MEV_TO_J * 1.0e-6
    p_dd = (r_dd_n * E_DD_HE3_N_MEV + r_dd_p * E_DD_T_P_MEV) * MEV_TO_J * 1.0e-6
    p_n_dd = r_dd_n * E_N_DD_MEV * MEV_TO_J * 1.0e-6
    # Assume 50% of nascent T from D(d,p)T burns immediately as D-T before exhausting -> conservative neutron upper bound
    f_t_burn = 0.50
    p_dt_sec = f_t_burn * r_dd_p * E_DT_MEV * MEV_TO_J * 1.0e-6
    p_n_dt_sec = f_t_burn * r_dd_p * E_N_DT_MEV * MEV_TO_J * 1.0e-6

    p_fus_tot = p_dhe3 + p_dd + p_dt_sec
    f_neutron_tot = (p_n_dd + p_n_dt_sec) / max(p_fus_tot, 1.0e-30)
    f_neutron_14mev = p_n_dt_sec / max(p_fus_tot, 1.0e-30)
    insitu_he3_breed_frac = r_dd_n / max(r_dhe3, 1.0e-30)

    return {
        "T_i_keV": T_i_kev,
        "D_to_He3_ratio": d_to_he3_ratio,
        "P_fus_MW_m3": p_fus_tot,
        "f_neutron_total": f_neutron_tot,
        "f_neutron_14MeV": f_neutron_14mev,
        "insitu_He3_self_breeding_fraction": insitu_he3_breed_frac,
    }


def compute_dec_and_compact_reactors(
    *,
    Q_plasma_values: tuple[float, ...] = (5.0, 8.0, 12.0, 18.0),
    eta_dec: float = 0.70,
    eta_th: float = 0.40,
    eta_hcd: float = 0.55,
) -> dict[str, Any]:
    """DEC system efficiency, Q_plasma -> Q_eng curve, and B = 8, 12, 15 T Tokamak vs FRC design table."""
    # At T_i = 75 keV, Te/Ti = 0.85, spin-polarized D-3He baseline from Frontier 62
    f62_base = _fusion_and_losses_mw_m3("DHe3", 75.0, 0.85, n_e_1e20=2.0, polarized=True, B_tesla=12.0)
    f_n = 0.032  # total neutron fraction (~3.2% incl. conservative partial T burn)
    rad_frac_of_pfus = (f62_base["P_brem_MW_m3"] + f62_base["P_syn_MW_m3"]) / f62_base["P_fus_MW_m3"]
    # Steady-state power balance (T5, declared 2026-12-11): P_heat + (1 - f_n) P_fus = P_rad + P_transport, P_transport >= 0
    # => P_heat >= P_fus * (rad_frac - (1 - f_n)) => Q_plasma <= 1 / (rad_frac - (1 - f_n)) when rad_frac > 1 - f_n.
    excess_rad = rad_frac_of_pfus - (1.0 - f_n)
    q_plasma_max_power_balance = (1.0 / excess_rad) if excess_rad > 0.0 else 1.0e30

    q_curve = []
    for qp in Q_plasma_values:
        # Normalize P_heat = 1.0 -> P_fus = qp
        p_heat = 1.0
        p_fus = qp
        p_n = f_n * p_fus
        p_rad = min(rad_frac_of_pfus * p_fus, (1.0 - f_n) * p_fus + p_heat)
        p_exhaust = (1.0 - f_n) * p_fus + p_heat - p_rad
        # Combined cycle: DEC captures eta_dec of p_exhaust; (1 - eta_dec)*p_exhaust is heat recovered at eta_th
        p_elec_gross = eta_dec * p_exhaust + eta_th * (p_rad + p_n + (1.0 - eta_dec) * p_exhaust)
        p_elec_in = p_heat / eta_hcd
        q_eng = p_elec_gross / p_elec_in
        eta_net = (p_elec_gross - p_elec_in) / (p_fus + p_heat)

        # D-T comparison (80% neutron + 20% charged/rad, all thermal eta_th = 0.40)
        p_elec_gross_dt = eta_th * (p_fus + p_heat)
        q_eng_dt = p_elec_gross_dt / p_elec_in
        q_curve.append(
            {
                "Q_plasma": qp,
                "reachable_by_power_balance": bool(qp <= q_plasma_max_power_balance),
                "Q_eng_DHe3_DEC": q_eng,
                "Q_eng_DT_thermal": q_eng_dt,
                "net_plant_eff_DHe3": eta_net,
            }
        )

    # Exact closed-form Q_plasma required for Q_eng = 5.0
    # q_eng = eta_hcd * [qp * (eta_dec*(1-f_n-r) + eta_th*(r+f_n + (1-eta_dec)*(1-f_n-r))) + (eta_dec + eta_th*(1-eta_dec))]
    c_fus = eta_dec * max(0.0, 1.0 - f_n - rad_frac_of_pfus) + eta_th * (
        rad_frac_of_pfus + f_n + (1.0 - eta_dec) * max(0.0, 1.0 - f_n - rad_frac_of_pfus)
    )
    c_heat = eta_dec + eta_th * (1.0 - eta_dec)
    q_min_dhe3_dec = (5.0 / eta_hcd - c_heat) / c_fus
    q_min_dt_thermal = (5.0 / eta_hcd - eta_th) / eta_th

    # Compact 1 GW_e reactor scaling across concept & B-field
    # Pressure-limited fusion power density P_fus ~ C * (beta * B^2)^2 at fixed T_i=75 keV:
    # Calibration from n_e = 2.0e20 at B = 12 T, beta = 0.06 (Tokamak):
    # Check plasma beta at n_e=2.0e20 (n_i = 1.333e20 for 1:1 D:3He -> n_tot=3.333e20? Actually for 1:1 D:3He: n_e = 3 n_D, n_i = 2 n_D -> n_D = 0.667e20)
    # p = (n_i T_i + n_e T_e) = (1.333*75 + 2.0*63.75)*1e20 * 1.602e-16 Pa = 3.645 MPa -> B^2/(2mu0) at 12 T = 57.3 MPa => beta = 0.0636!
    base_n_e_12t = 2.0  # 1e20 m^-3 at beta = 0.0636, B = 12 T
    base_p_mw_m3_12t = f62_base["P_fus_MW_m3"]
    base_beta_tok = 0.0636

    concepts = [
        ("DT_Tokamak_12T", "DT", 12.0, 0.055, 0.40, 0.80, 0.36, 4200.0, 0.0),
        ("DHe3_SpinPol_Tokamak_8T", "DHe3", 8.0, 0.064, 0.60, 0.032, 0.008, 4500.0, 1.48),
        ("DHe3_SpinPol_Tokamak_12T", "DHe3", 12.0, 0.064, 0.62, 0.032, 0.008, 4800.0, 1.48),
        ("DHe3_SpinPol_Tokamak_15T", "DHe3", 15.0, 0.064, 0.63, 0.032, 0.008, 5200.0, 1.48),
        ("DHe3_SpinPol_FRC_6T", "DHe3", 6.0, 0.70, 0.66, 0.032, 0.008, 3300.0, 1.48),
        ("DHe3_SpinPol_FRC_8T", "DHe3", 8.0, 0.70, 0.66, 0.032, 0.008, 3100.0, 1.48),
    ]

    designs = []
    for name, fuel, b_t, beta, eta_sys, f_neut, f_14, capex_kw, fuel_usd_mwh in concepts:
        if fuel == "DT":
            # At 15 keV, P_fus ~ 4.2 MW/m^3 at n_e=1.5e20, B=12T
            p_fus_mw_m3 = 4.2 * ((b_t / 12.0) ** 4) * ((beta / 0.055) ** 2)
        else:
            p_fus_mw_m3 = base_p_mw_m3_12t * ((b_t / 12.0) ** 4) * ((beta / base_beta_tok) ** 2)

        p_fus_req_mw = 1000.0 / eta_sys
        plasma_vol_m3 = p_fus_req_mw / p_fus_mw_m3
        # Approximate surface area of toroidal/cylindrical chamber: A ~ 6.2 * V^(2/3)
        wall_area_m2 = 6.2 * (plasma_vol_m3 ** (2.0 / 3.0))
        neutron_wall_load_mw_m2 = (p_fus_req_mw * f_neut) / wall_area_m2
        n14_wall_load_mw_m2 = (p_fus_req_mw * f_14) / wall_area_m2

        # First-wall structural radiation damage limit ~ 15 MW*yr/m^2 equivalent (dominated by 14 MeV; 2.45 MeV weighted ~0.5)
        eff_dmg_mw_m2 = n14_wall_load_mw_m2 + 0.5 * (neutron_wall_load_mw_m2 - n14_wall_load_mw_m2)
        wall_life_yr = min(40.0, 15.0 / max(eff_dmg_mw_m2, 1.0e-6))

        # Component LCOE ($/MWh) for 1 GW_e at CF = 0.85 (7.446 MWh/kW-yr), CRF = 0.075 (7% WACC, 40 yr), O&M = $14-$18/MWh
        # Wall swap penalty: $120M per full first-wall + blanket remote changeout every wall_life_yr
        crf = 0.075
        mwh_per_kw_yr = 0.85 * 8.760
        cap_lcoe = (capex_kw * crf) / mwh_per_kw_yr
        swaps_in_40yr = max(0.0, math.floor((40.0 - 0.1) / wall_life_yr))
        wall_swap_lcoe = (swaps_in_40yr * 1.20e8) / (40.0 * 1.0e6 * mwh_per_kw_yr)
        om_lcoe = 14.0 if fuel == "DHe3" else 18.0
        total_lcoe = cap_lcoe + om_lcoe + fuel_usd_mwh + wall_swap_lcoe

        designs.append(
            {
                "concept": name,
                "B_tesla": b_t,
                "beta": beta,
                "P_fus_MW_m3": p_fus_mw_m3,
                "plasma_volume_m3_for_1GWe": plasma_vol_m3,
                "neutron_wall_load_MW_m2": neutron_wall_load_mw_m2,
                "first_wall_life_yr": wall_life_yr,
                "wall_swaps_over_40yr": swaps_in_40yr,
                "LCOE_total_USD_MWh": total_lcoe,
                "LCOE_fuel_USD_MWh": fuel_usd_mwh,
                "LCOE_wall_swap_USD_MWh": wall_swap_lcoe,
            }
        )

    return {
        "baseline_75keV_12T_P_fus_MW_m3": f62_base["P_fus_MW_m3"],
        "baseline_75keV_12T_P_brem_MW_m3": f62_base["P_brem_MW_m3"],
        "baseline_75keV_12T_P_syn_MW_m3": f62_base["P_syn_MW_m3"],
        "baseline_75keV_12T_rad_frac_of_Pfus": rad_frac_of_pfus,
        "f_neutron_baseline": f_n,
        "Q_plasma_max_power_balance": q_plasma_max_power_balance,
        "power_balance_feasible": bool(excess_rad < 0.0),
        "effective_system_efficiency_with_DEC_at_Q12": q_curve[2]["net_plant_eff_DHe3"],
        "Q_plasma_curve": q_curve,
        "Q_plasma_min_for_Qeng5_DHe3_DEC": q_min_dhe3_dec,
        "Q_plasma_min_for_Qeng5_DT_thermal": q_min_dt_thermal,
        "compact_1GWe_designs": designs,
    }


def build_result() -> dict[str, Any]:
    part_a = compute_fuel_supply_and_breeding()

    # Spin survival scan across (f_burn, p_wall)
    spin_nominal = compute_spin_survival(p0=0.95, f_burn=0.15, p_wall=0.92, B_tesla=10.0)
    spin_scan = [
        compute_spin_survival(p0=0.95, f_burn=fb, p_wall=pw, B_tesla=10.0)
        for fb in (0.05, 0.15, 0.35)
        for pw in (0.0, 0.50, 0.90, 0.95)
    ]

    # D:3He mix neutron scan at T_i = 75 keV
    mix_scan = [compute_dhe3_mix_neutrons(75.0, r) for r in (0.5, 1.0, 1.5)]
    part_c = compute_dec_and_compact_reactors()

    # Negative controls
    neg_p0_zero = compute_spin_survival(p0=0.0, f_burn=0.15, p_wall=0.92)
    neg_no_wall_no_burn = compute_spin_survival(p0=0.95, f_burn=0.0, p_wall=0.0)
    neg_b_zero = compute_spin_survival(p0=0.95, f_burn=0.15, p_wall=0.92, B_tesla=0.0)
    neg_mix_zero_d = compute_dhe3_mix_neutrons(75.0, 0.0)

    gates = {
        "negative_controls_zero": (
            neg_p0_zero["P_D_P_He3"] == 0.0
            and neg_no_wall_no_burn["P_D_P_He3"] == 0.0
            and neg_b_zero["f_larmor_He3_MHz"] == 0.0
            and neg_mix_zero_d["P_fus_MW_m3"] == 0.0
        ),
        "lunar_mining_millions_of_tonnes": part_a["lunar_regolith_megatonnes_per_yr"] > 3.0,
        "dd_breeder_beats_lunar_fuel_cost": part_a["fuel_cost_dd_breeder_USD_per_MWh"] < 5.0,
        "larmor_exceeds_alfven_tenfold": spin_nominal["larmor_to_alfven_ratio_He3"] > 10.0,
        "dec_cuts_required_Q_plasma": (
            part_c["Q_plasma_min_for_Qeng5_DHe3_DEC"] < 0.70 * part_c["Q_plasma_min_for_Qeng5_DT_thermal"]
            and part_c["Q_plasma_min_for_Qeng5_DHe3_DEC"] <= part_c["Q_plasma_max_power_balance"]
        ),
        # T5 (declared 2026-12-11 before rerun): radiation (brem + synchrotron, F62 corrected coefficient)
        # must stay below the charged-particle fusion power at the baseline point, else the plasma cannot burn.
        "power_balance_radiation_below_charged_fusion_75keV_12T": bool(part_c["power_balance_feasible"]),
        "frc_achieves_40yr_wall_and_low_lcoe": (
            part_c["compact_1GWe_designs"][-2]["first_wall_life_yr"] >= 39.9
            and part_c["compact_1GWe_designs"][-1]["LCOE_total_USD_MWh"] < 55.0
            and part_c["compact_1GWe_designs"][-1]["LCOE_total_USD_MWh"] < part_c["compact_1GWe_designs"][0]["LCOE_total_USD_MWh"]
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else (
            "NO_GO_FRONTIER66_RADIATION_EXCEEDS_FUSION_POWER"
            if not gates["power_balance_radiation_below_charged_fusion_75keV_12T"]
            else "FAIL"
        ),
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "negative_controls": {
            "P0_zero_pol_product": neg_p0_zero["P_D_P_He3"],
            "zero_burn_zero_wall_pol_product": neg_no_wall_no_burn["P_D_P_He3"],
            "B_zero_larmor_He3_MHz": neg_b_zero["f_larmor_He3_MHz"],
            "zero_D_ratio_P_fus": neg_mix_zero_d["P_fus_MW_m3"],
        },
        "part_a_fuel_supply_and_breeding": part_a,
        "part_b_spin_survival_and_neutrons": {
            "nominal_10T": spin_nominal,
            "wall_recycling_scan": spin_scan,
            "mix_neutron_scan_75keV": mix_scan,
        },
        "part_c_dec_and_compact_reactors": part_c,
        "gates": gates,
    }


def validate_result(payload: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    if float(payload.get("evidence_weight", -1.0)) != 0.0:
        errors.append("evidence_weight must be 0.0")
    if payload.get("observed_likelihood") is not None:
        errors.append("observed_likelihood must be None")
    if not _finite_tree(payload):
        errors.append("non-finite value detected")
    if not payload.get("gates", {}).get("all_gates_passed", False):
        errors.append(f"gates failed: {payload.get('gates')}")
    return {"valid": not errors, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frontier 66: Practical spin-polarized D-3He reactor audit.")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    payload = build_result()
    val = validate_result(payload)
    if args.write:
        args.output.write_text(_canonical_json(payload), encoding="utf-8")
    if args.validate or not args.write:
        pa = payload["part_a_fuel_supply_and_breeding"]
        pb = payload["part_b_spin_survival_and_neutrons"]["nominal_10T"]
        pc = payload["part_c_dec_and_compact_reactors"]
        print(
            json.dumps(
                {
                    "valid": val["valid"],
                    "errors": val["errors"],
                    "He3_kg_yr_per_1GWe": round(pa["He3_burn_kg_per_yr"], 1),
                    "lunar_regolith_Mt_yr": round(pa["lunar_regolith_megatonnes_per_yr"], 2),
                    "clean_MWth_per_1MWth_DD_breeder_tdecay": round(pa["clean_burner_MWth_per_1MWth_breeder_tdecay"], 2),
                    "nominal_spin_boost": round(pb["sigma_boost_factor"], 3),
                    "Q_min_DHe3_DEC": round(pc["Q_plasma_min_for_Qeng5_DHe3_DEC"], 2),
                    "Q_min_DT_thermal": round(pc["Q_plasma_min_for_Qeng5_DT_thermal"], 2),
                    "FRC_LCOE_USD_MWh": round(pc["compact_1GWe_designs"][-1]["LCOE_total_USD_MWh"], 2),
                },
                indent=2,
            )
        )
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
