"""Independent recheck of C7 numbers: Hubble mass at T_reh = 300 MeV and required e-folds.

Route: everything in natural units (MeV) with the reduced Planck mass, then converted; the horizon
condition is written as a ratio of comoving Hubble radii, N = ln[(a_reh H_reh)/(a_0 H_0)].
Also the flatness-style variant with the particle horizon today, and the repo setting (rho_c of NVG).
"""
import json, math
from pathlib import Path

hbar_MeV_s = 6.582119569e-22
MeV_kg = 1.78266192e-30            # MeV/c^2 in kg
G = 6.67430e-11; c = 299792458.0; hbar = 1.054571817e-34
M_pl_MeV = math.sqrt(hbar * c / G) / MeV_kg          # non-reduced Planck mass, MeV
M_red = M_pl_MeV / math.sqrt(8 * math.pi)
Msun_MeV = 1.98841e30 / MeV_kg                       # IAU nominal GM_sun/G
kB_MeV_K = 8.617333262e-11
T0 = 2.7255 * kB_MeV_K
PC = 149597870700.0 * 648000.0 / math.pi

def hubble_MeV(T, g):                 # GR radiation era
    rho = math.pi**2 / 30 * g * T**4
    return math.sqrt(rho / 3) / M_red

def hubble_mass_Msun(T, g):           # (4 pi/3) rho R_H^3 = 4 pi M_red^2 / H  (natural units)
    return 4 * math.pi * M_red**2 / hubble_MeV(T, g) / Msun_MeV

def N_required(T, g, H0_kms, gs0=3.909, with_entropy_factor=True, H_reh=None):
    H0 = H0_kms * 1e3 / (1e6 * PC) * hbar_MeV_s
    H = hubble_MeV(T, g) if H_reh is None else H_reh
    a = T0 / T * ((gs0 / g) ** (1 / 3) if with_entropy_factor else 1.0)
    return math.log(a * H / H0)

out = {"M_pl_MeV": M_pl_MeV, "T0_MeV": T0}
out["hubble_mass_Msun"] = {f"g={g}": hubble_mass_Msun(300.0, g) for g in (61.75, 47.5, 10.75, 100.0)}
out["H_300MeV_g61.75_per_s"] = hubble_MeV(300.0, 61.75) / hbar_MeV_s
rows = {}
for H0 in (67.4, 70.0):
    for g in (61.75, 47.5):
        rows[f"H0={H0},g={g}"] = {
            "N_with_entropy_factor": N_required(300.0, g, H0),
            "N_without_entropy_factor": N_required(300.0, g, H0, with_entropy_factor=False),
            "shift": math.log((g / 3.909) ** (1 / 3)),
        }
out["N_required_T300"] = rows
# repo setting: rho_c = lambda W0^4/4 with lambda = 1.05, W0 = 859 MeV; T(rho_c) for g = 61.75; H = de Sitter at rho_c
rho_c = 1.05 * 859.0**4 / 4
T_c = (30 * rho_c / (math.pi**2 * 61.75)) ** 0.25
H_c = math.sqrt(rho_c / 3) / M_red
out["repo_setting"] = {"rho_c_MeV4": rho_c, "T_rhoc_MeV": T_c, "H_rhoc_per_s": H_c / hbar_MeV_s,
                       "ell_km": c / (H_c / hbar_MeV_s) / 1e3,
                       "N_horizon": N_required(T_c, 61.75, 67.4, H_reh=H_c),
                       "N_horizon_no_entropy_factor": N_required(T_c, 61.75, 67.4, H_reh=H_c, with_entropy_factor=False)}
# hilltop roll: e-folds before the field W leaves the top (seed H/2pi, grows as exp(m t), ends at W0/2)
m_tach = math.sqrt(1.05) * 859.0
out["hilltop"] = {"tachyon_mass_MeV": m_tach, "m_over_H": m_tach / H_c,
                  "efolds_to_W0_half_from_seed_H_over_2pi": (H_c / m_tach) * math.log((859.0 / 2) / (H_c / (2 * math.pi)))}
# what 24.7 corresponds to: scan simple variants, report all (no selection)
out["variants_for_24.7"] = {
    "ln(a H/H0) no entropy factor, g=61.75, H0=67.4": N_required(300.0, 61.75, 67.4, with_entropy_factor=False),
    "ln(R_H0 / (R_H_reh * T/T0)) same thing": None,
    "(1/3) ln(M_H0 / M_H_reh) mass ratio rule": (1 / 3) * math.log((c**3 / (2 * G * 67.4e3 / (1e6 * PC)) / 1.98841e30) / hubble_mass_Msun(300.0, 61.75)),
}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
