#!/usr/bin/env python3
"""The fiber-ring picture applied to NVG with baby universes, and the 'speed of time'.

Ring dictionary (optical_fiber_embryo page -> NVG):
  loop        : the whole universe, cycle after cycle, through the cuscuton bounce
                H^2 = rho (1 - rho/rho_c) / (3 M^2)      (covariant_bounce_completion_audit.py)
  splitter    : black holes; their interiors bounce (Frontier 47) into daughter regions
  photodiode  : daughter universes (branches leaving the loop)
  gamma       : fraction of the state that survives one lap
  u_t         : new input each lap (baryogenesis, entropy from stars)
Output: universe_ring_model.json next to this file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp

C = 299_792_458.0
G = 6.67430e-11
HBAR = 1.054571817e-34
K_B = 1.380649e-23
M_SUN = 1.98847e30
MEV_J = 1.602176634e-13
HBARC_MEV_M = 197.3269804e-15
L_P = math.sqrt(HBAR * G / C**3)
M_PL_MEV = math.sqrt(HBAR * C / G) * C**2 / MEV_J          # 1.22e22 MeV
T0_MEV = 2.7255 * K_B / MEV_J
LN10 = math.log(10.0)

RHO_C_MEV4 = 1.05 * 859.0**4 / 4.0                           # author's rho_c = U_W(0)
RHO_C_MS_MEV4 = 7.146e10                                     # Migdal-Shifman variant (Paper 2)
out: dict = {"inputs": {"rho_c_MeV4": RHO_C_MEV4, "rho_c_MS_MeV4": RHO_C_MS_MEV4}}


def rho_si(rho_mev4: float) -> float:
    """MeV^4 (natural units) -> J/m^3."""
    return rho_mev4 / HBARC_MEV_M**3 * MEV_J


# ---------------------------------------------------------------- scales
rho_c = rho_si(RHO_C_MEV4)
ell = math.sqrt(3.0 * C**4 / (8.0 * math.pi * G * rho_c))     # de Sitter radius at rho_c
m_ell = C**2 * ell / G                                        # 'ell_NVG' in mass units
m_baby = m_ell / 2.0                                          # r_s = ell
m_crit = 3.0 * math.sqrt(3.0) / 4.0 * m_ell                   # Hayward extremal mass
out["scales"] = {
    "rho_c_J_m3": rho_c,
    "rho_c_kg_m3": rho_c / C**2,
    "ell_km": ell / 1e3,
    "M_ell_Msun": m_ell / M_SUN,
    "M_baby_Msun": m_baby / M_SUN,
    "M_crit_Msun": m_crit / M_SUN,
    "M_crit_over_M_baby": m_crit / m_baby,
}

# ------------------------------------------- 1. the loop: bounce temperature
def t_max(rho_mev4: float, gstar: float) -> float:
    return (30.0 * rho_mev4 / (math.pi**2 * gstar)) ** 0.25

gstar_qgp = 2 + 16 + 7 / 8 * (3 * 12 + 2 * 4 + 3 * 2)          # g, gluons, u d s, e mu, 3 nu
out["loop_bounce"] = {
    "gstar_ideal_QGP_uds": gstar_qgp,
    "T_max_MeV_ideal_QGP": t_max(RHO_C_MEV4, gstar_qgp),
    "T_max_MeV_g40": t_max(RHO_C_MEV4, 40.0),
    "T_max_MeV_MS_variant_ideal_QGP": t_max(RHO_C_MS_MEV4, gstar_qgp),
    "T_QCD_crossover_MeV": 156.5,
    "T_electroweak_MeV": 159e3,
    "heaviest_thermal_freezeout_relic_GeV_x_f_20": 20.0 * t_max(RHO_C_MEV4, gstar_qgp) / 1e3,
}

# horizon-scale GW frequency today for the maximal expansion rate (rho = rho_c/2)
h_max = math.sqrt(2.0 * math.pi * G * rho_c / (3.0 * C**2))   # 1/s
t_star = t_max(RHO_C_MEV4 / 2.0, gstar_qgp)
gs_star, gs_0 = gstar_qgp, 3.909
a_ratio = (gs_0 / gs_star) ** (1.0 / 3.0) * T0_MEV / t_star
out["loop_bounce"]["H_max_per_s"] = h_max
out["loop_bounce"]["horizon_GW_frequency_today_Hz"] = h_max / (2.0 * math.pi) * a_ratio
out["loop_bounce"]["PTA_band_Hz"] = [1e-9, 1e-7]

# ------------------------------------------- 2. can a black hole cross the bounce?
# A black hole is a separate object at the bounce only if r_s < c/H_max (Carr & Coley 2011).
r_h_min = C / h_max
m_survive_max = C**2 * r_h_min / (2.0 * G)
out["bh_through_bounce"] = {
    "min_Hubble_radius_km": r_h_min / 1e3,
    "min_Hubble_radius_over_ell": r_h_min / ell,
    "M_max_to_survive_Msun": m_survive_max / M_SUN,
    "M_min_for_a_horizon_Msun": m_crit / M_SUN,
    "ratio_M_crit_over_M_survive": m_crit / m_survive_max,
    "ratio_exact_3sqrt3_over_4": 3.0 * math.sqrt(3.0) / 4.0,
    "window_empty": m_crit > m_survive_max,
}

# ------------------------------------------- 3. entropy per lap (Tolman problem)
S = {  # k_B units, Egan & Lineweaver 2010 (ApJ 710, 1825), rounded
    "CMB": 2.03e89, "relic_neutrinos": 1.93e89, "SMBH": 3.1e104,
    "stellar_BH": 5.9e97, "stars": 9.5e80, "gas": 2.7e80,
}
s_thermal = S["CMB"] + S["relic_neutrinos"]
s_bh = S["SMBH"] + S["stellar_BH"]
growth_if_bh_thermalized = (s_thermal + s_bh) / s_thermal
laps_no_export = math.log(s_thermal) / math.log(growth_if_bh_thermalized)
deltas = {"stars_and_gas_only": (S["stars"] + S["gas"]) / s_thermal,
          "with_starlight_EBL_upper": 1.0e-3}
laps_export = {k: math.log(s_thermal) / math.log1p(v) for k, v in deltas.items()}
out["entropy_per_lap"] = {
    "S_thermal_kB": s_thermal,
    "S_black_holes_kB": s_bh,
    "growth_per_lap_if_BH_entropy_returns_to_loop": growth_if_bh_thermalized,
    "max_past_laps_without_daughters": laps_no_export,
    "growth_per_lap_if_BH_entropy_exported": {k: 1.0 + v for k, v in deltas.items()},
    "max_past_laps_with_daughters": laps_export,
    "stellar_BH_count_observable_universe": 4.0e19,
}

# ------------------------------------------- 4. the splitter: throat capacity vs content
def throat_bits(m_kg: float) -> float:
    r_s = 2.0 * G * m_kg / C**2
    r_star = (r_s * ell**2) ** (1.0 / 3.0)          # matching radius, R_min ~ M^(1/3) (F47)
    return math.pi * r_star**2 / L_P**2 / math.log(2.0)

def bh_bits(m_kg: float) -> float:
    r_s = 2.0 * G * m_kg / C**2
    return math.pi * r_s**2 / L_P**2 / math.log(2.0)

nucleons_per_msun = M_SUN / 1.67262192369e-27
splitter = {}
for label, m in (("M_crit", m_crit), ("10_Msun", 10 * M_SUN), ("SgrA", 4.3e6 * M_SUN)):
    content = 10.0 * nucleons_per_msun * (m / M_SUN) / math.log(2.0)   # ~10 k_B per nucleon
    splitter[label] = {
        "throat_capacity_bits": throat_bits(m),
        "BH_entropy_bits": bh_bits(m),
        "infalling_matter_bits_10kB_per_nucleon": content,
        "throat_over_content": throat_bits(m) / content,
    }
out["splitter_capacity"] = splitter

# ------------------------------------------- 5. daughters: can one grow into a universe like ours?
m_hubble = 9.24e52
out["daughters"] = {
    "efolds_needed_M_crit_to_Hubble_mass": math.log(m_hubble / m_crit) / 3.0,
    "efolds_available_quartic_hilltop": 4.6e-18,
    "efolds_available_MS_variant": 1.54,
}

# ------------------------------------------- 6. speed of the time flow inside a black hole
# River (Painleve-Gullstrand) speed v = c sqrt(2 m(r)/r); Hayward m = M r^3/(r^3 + 2 M ell^2).
def river_max(m_kg: float) -> tuple[float, float]:
    r_s = 2.0 * G * m_kg / C**2
    r_peak = (2.0 * r_s * ell**2) ** (1.0 / 3.0)
    return (2.0 * r_s / ell) ** (1.0 / 3.0) / math.sqrt(3.0), r_peak

def river_numeric(m_kg: float) -> float:
    r_s = 2.0 * G * m_kg / C**2
    r = np.geomspace(1e-6 * ell, 1e3 * r_s, 400_001)
    return float(np.max(np.sqrt(r_s * r**2 / (r**3 + r_s * ell**2))))

river = {}
for label, m in (("M_crit", m_crit), ("3_Msun", 3 * M_SUN), ("10_Msun", 10 * M_SUN),
                 ("SgrA_4.3e6", 4.3e6 * M_SUN), ("M87_6.5e9", 6.5e9 * M_SUN)):
    v, r_peak = river_max(m)
    river[label] = {"v_max_over_c": v, "v_max_numeric": river_numeric(m), "r_peak_km": r_peak / 1e3}
out["river_speed"] = river

# ------------------------------------------- 7. the cuscuton time field
X, eps, mu2 = sp.symbols("X epsilon mu2", positive=True)
cs2 = {}
for branch, sign in (("bounce_branch_minus", -1), ("plus_branch", 1)):
    L = sign * mu2 * sp.sqrt(2 * X) + eps * X / 2
    lx = sp.diff(L, X)
    cs2[branch] = sp.simplify(lx / (lx + 2 * X * sp.diff(L, X, 2)))
out["cuscuton_time_field"] = {
    "cs2_regularized_bounce_branch": str(sp.simplify(cs2["bounce_branch_minus"])),
    "cs2_regularized_plus_branch": str(sp.simplify(cs2["plus_branch"])),
    "pure_cuscuton_kinetic_coefficient": str(sp.simplify(
        sp.diff(-mu2 * sp.sqrt(2 * X), X) + 2 * X * sp.diff(-mu2 * sp.sqrt(2 * X), X, 2))),
}

# matter perturbations through the bounce (w = 1 benchmark used by the author)
def cs2_matter(x: float, k: np.ndarray) -> np.ndarray:
    a = x * (1 - x) / 3
    n = a * k * k + 2 * x * x * (2 * x + 1) * k + x**3 * (2 + (1 - x) * (8 * x + 1))
    d = a * k * k + 2 * x * x * k + 3 * x**3 * (x + 1)
    return n / d

kk = np.geomspace(1e-6, 1e6, 200_001)
pert = {}
for x in (1.0, 0.9, 0.5, 0.1, 0.01):
    vals = cs2_matter(x, kk)
    i = int(np.argmax(vals))
    pert[f"x={x}"] = {"cs_long_wave": float(math.sqrt(vals[0])), "cs_short_wave": float(math.sqrt(vals[-1])),
                      "cs_max": float(math.sqrt(vals[i])), "K_at_max": float(kk[i])}
out["matter_perturbation_speed_through_bounce"] = pert

path = Path(__file__).with_suffix(".json")
path.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
print(json.dumps(out, indent=1, default=str))
