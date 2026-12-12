#!/usr/bin/env python3
"""C7: Hubble-bubble mass at T_reh = 300 MeV and the e-folds needed to reach today's universe.

Assumptions (stated, not tuned):
  radiation energy density rho = (pi^2/30) g* T^4, GR Hubble rate H^2 = 8 pi G rho / (3 c^2)
  Hubble mass M_H = c^3 / (2 G H)   (mass inside the Hubble sphere of a flat universe)
  horizon condition: a_end H_inf >= a_0 H_0, instant reheating, de Sitter phase at the same rho
  a_end/a_0 = (g_s0/g_s)^(1/3) T_0/T_reh   (entropy conservation), g_s0 = 3.909
Variants are listed in full so that the reader can see which convention gives which number.
"""
import json
import math
from pathlib import Path

from scipy import constants as sc

c, G, hbar, kB = sc.c, sc.G, sc.hbar, sc.k
MEV = sc.e * 1e6
HBARC_MEV_M = hbar * c / MEV
M_SUN = 1.98847e30
MPC = 3.0856775814913673e22
GLY = 9.4607304725808e15 * 1e9
T0_MEV = 2.7255 * kB / MEV
GS0 = 3.909


def rho_SI(rho_mev4):
    return rho_mev4 / HBARC_MEV_M**3 * MEV  # J/m^3


def scales(rho_mev4):
    rho = rho_SI(rho_mev4)
    H = math.sqrt(8 * math.pi * G * rho / (3 * c**2))
    ell = c / H
    return {"rho_MeV4": rho_mev4, "H_per_s": H, "ell_km": ell / 1e3,
            "Hubble_mass_Msun": c**3 / (2 * G * H) / M_SUN,
            "M_ell_Msun": c**2 * ell / G / M_SUN}


def efolds(T_reh, g, H_inf, H0, use_gs=True, R_today=None):
    """N needed. Default target: today's Hubble radius. R_today (m) overrides the target size."""
    a_ratio = T0_MEV / T_reh * ((GS0 / g) ** (1 / 3) if use_gs else 1.0)
    if R_today is None:
        return math.log(a_ratio * H_inf / H0)
    return math.log(a_ratio * R_today * H_inf / c)


out = {"T0_MeV": T0_MEV}
res = {}
for H0_kms in (67.4, 70.0):
    H0 = H0_kms * 1e3 / MPC
    blk = {}
    for g in (61.75, 47.5, 10.75):
        rho = math.pi**2 / 30 * g * 300.0**4
        s = scales(rho)
        s.update({
            "N_Hubble_radius_with_gs": efolds(300.0, g, s["H_per_s"], H0, True),
            "N_Hubble_radius_no_gs_factor": efolds(300.0, g, s["H_per_s"], H0, False),
            "N_particle_horizon_46.1Gly_with_gs": efolds(300.0, g, s["H_per_s"], H0, True, 46.14 * GLY),
            "N_particle_horizon_46.1Gly_no_gs_factor": efolds(300.0, g, s["H_per_s"], H0, False, 46.14 * GLY),
            "N_mass_ratio_ln(M_H0/M_bubble)/3": math.log((c**3 / (2 * G * H0)) / (s["Hubble_mass_Msun"] * M_SUN)) / 3,
        })
        blk[f"g*={g}"] = s
    res[f"H0={H0_kms}"] = blk
out["T_reh_300MeV"] = res

# repo's own setting: rho_c = 1.05 * 859^4 / 4 MeV^4, g* = 61.75 (verify_cosmology/recheck.py, verify_gr/gr_checks.py)
rho_c = 1.05 * 859.0**4 / 4
s = scales(rho_c)
H0 = 67.4e3 / MPC
T_c = (30 * rho_c / (math.pi**2 * 61.75)) ** 0.25
s.update({"T_reh_MeV_from_rho_c_g61.75": T_c,
          "N_Hubble_radius_with_gs": efolds(T_c, 61.75, s["H_per_s"], H0, True),
          "N_Hubble_radius_no_gs_factor": efolds(T_c, 61.75, s["H_per_s"], H0, False),
          "M_baby_rs=ell_Msun": s["M_ell_Msun"] / 2,
          "M_crit_Hayward_Msun": 3 * math.sqrt(3) / 4 * s["M_ell_Msun"],
          "N_mass_M_crit_to_9.24e52kg": math.log(9.24e52 / (3 * math.sqrt(3) / 4 * s["M_ell_Msun"] * M_SUN)) / 3})
out["repo_setting_rho_c"] = s

out["gs_factor_shift_in_efolds_g61.75"] = -math.log((GS0 / 61.75) ** (1 / 3))
out["quoted"] = {"N_external": 24.7, "N_repo": 23.7, "bubble_mass_Msun_external": 0.695}
out["reading"] = ("0.695 M_sun is the GR Hubble mass c^3/(2GH) of radiation at T = 300 MeV with g* = 61.75. "
                  "23.7-23.8 is the horizon condition with the entropy factor (g_s0/g_s)^(1/3); "
                  "24.7 is the same condition with that factor dropped (a ~ 1/T), shift = ln((61.75/3.909)^(1/3)) = 0.92.")

Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
