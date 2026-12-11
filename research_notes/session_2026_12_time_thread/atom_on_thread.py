#!/usr/bin/env python3
"""The hydrogen atom described on the 'time thread' (fiber-ring + layered-time picture).

Three nested windings per unit of time:
  1. space ring: the Bohr standing wave, n de Broglie wavelengths per orbit (like the fiber loop)
  2. time ring: a stationary state rotates its phase exp(-iEt/hbar) from layer to layer;
     |gamma| = 1 for the ground state (no forgetting), |gamma| < 1 for excited states
     (natural linewidth = forgetting rate, exactly the Embryo law S_t = gamma S_{t-1})
  3. inner threads: the electron Compton clock (Zitterbewegung helix) and the nucleon clock,
     whose rate NVG ties to the W condensate (M = g_s W0)
Plus: how the layer lapse changes the atom's rate (gravitational redshift), how strongly
atoms already test the direction of the layers, and what happens to an atom on the
black-hole limit surface.  Output: atom_on_thread.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

H_PL = 6.62607015e-34
HBAR = H_PL / (2 * math.pi)
C = 299_792_458.0
E_CH = 1.602176634e-19
ME = 9.1093837015e-31
MP = 1.67262192369e-27
ALPHA = 7.2973525693e-3
A0 = 5.29177210903e-11
RY_EV = 13.605693122994
MEV = 1.602176634e-13
G_EARTH = 9.80665

out: dict = {}

# 1. space ring: Bohr orbits as standing waves on a closed loop
ring = {}
for n in (1, 2, 3, 10):
    r = n * n * A0
    v = ALPHA * C / n
    lam = H_PL / (ME * v)
    lap = 2 * math.pi * r / v
    ring[f"n={n}"] = {"radius_m": r, "speed_m_s": v, "speed_over_c": v / C,
                      "de_Broglie_m": lam, "wavelengths_per_orbit": 2 * math.pi * r / lam,
                      "lap_time_s": lap}
out["space_ring_Bohr"] = ring
out["fiber_ring_for_comparison"] = {"light_speed_in_glass_m_s": 2.0e8, "lap_time_s": 3.2768e-6,
                                    "cells": 32768}

# 2. time ring: phase rotation per unit time and forgetting (natural linewidth)
def level(n):  # hydrogen binding energy, nonrelativistic
    return -RY_EV / n**2

states = {
    # name: (transition energy eV, lifetime s, lap time of the upper orbit s)
    "H 2p -> 1s (Lyman alpha)": (level(2) - level(1), 1.5961e-9, ring["n=2"]["lap_time_s"]),
    "H 3p total lifetime (12% via 2s)": (level(3) - level(1), 5.27e-9, ring["n=3"]["lap_time_s"]),
    "H 2s -> 1s (two-photon)": (level(2) - level(1), 1 / 8.2290823, ring["n=2"]["lap_time_s"]),
    "Sr-87 clock 3P0 -> 1S0 (measured ~118 s)": (1.77514, 118.0, None),
    "Th-229m in CaF2 (nuclear clock)": (8.35574, 630.0, None),
}
forget = {}
for name, (de, tau, lap) in states.items():
    omega = de * E_CH / HBAR
    gamma_rate = 1.0 / tau
    q = omega / gamma_rate
    row = {"transition_eV": de, "frequency_Hz": omega / (2 * math.pi), "lifetime_s": tau,
           "quality_factor_omega_over_Gamma": q,
           "phase_cycles_before_1_over_e": q / (2 * math.pi)}
    if lap:
        loss_per_lap = gamma_rate * lap            # probability lost per orbit
        row.update({"amplitude_gamma_per_lap": math.exp(-0.5 * loss_per_lap),
                    "amplitude_memory_horizon_laps": 2.0 / loss_per_lap,
                    "population_memory_horizon_laps": 1.0 / loss_per_lap})
    forget[name] = row
forget["H 1s F=0 ground state"] = {"amplitude_gamma_per_lap": 1.0, "memory_horizon_laps": "infinite",
                                   "why": "lowest eigenstate: nothing to decay to"}
forget["H 1s F=1 (21 cm)"] = {"lifetime_years": 1.1e7,
                              "amplitude_memory_horizon_laps": 2 * 1.1e7 * 3.15576e7 / ring["n=1"]["lap_time_s"]}
out["time_ring_forgetting"] = forget
out["Embryo_gamma_grid_for_comparison"] = {"gamma_min": 0.8825, "gamma_max": 0.9995,
                                           "horizon_tokens": [8, 2048]}

# 3. inner threads: Compton clocks and Zitterbewegung helix
w0_mev = 859.0
m_p_mev = MP * C**2 / MEV
out["inner_threads"] = {
    "electron_Compton_frequency_Hz": ME * C**2 / H_PL,
    "electron_Zitterbewegung_angular_freq_per_s": 2 * ME * C**2 / HBAR,
    "electron_Zitterbewegung_radius_m": HBAR / (2 * ME * C),
    "proton_Compton_frequency_Hz": MP * C**2 / H_PL,
    "NVG_W0_frequency_Hz": w0_mev * MEV / H_PL,
    "NVG_g_s_if_M_equals_g_s_W0": m_p_mev / w0_mev,
    "Compton_ticks_per_Bohr_lap_electron": (ME * C**2 / H_PL) * ring["n=1"]["lap_time_s"],
    "proton_ticks_per_electron_tick": MP / ME,
    "measured_Compton_clock": "Lan et al., Science 339, 554 (2013): Cs atom Compton frequency via atom interferometry",
}

# 4. the atom rides the layer lapse: gravitational redshift
out["layer_lapse"] = {
    "fractional_rate_change_per_metre": G_EARTH / C**2,
    "per_millimetre": G_EARTH * 1e-3 / C**2,
    "measured": "Bothwell et al., Nature 602, 420 (2022): redshift across a 1 mm Sr sample",
    "Sr_clock_shift_per_cm_Hz": 429.228e12 * G_EARTH * 0.01 / C**2,
}

# 5. does the atom feel the layers themselves? (verifier estimate, metric coupling only)
out["layer_effects_on_atoms_today"] = {
    "redshift_correction_2_x0_U": 3.6e-55,
    "preferred_frame_PPN_type_x0_U_w2": 3.9e-60,
    "clock_precision": 1e-18,
    "note": "untestable with atoms; spin-dependent Hughes-Drever bounds test a different (CPT-odd) coupling",
}

# 6. an atom on the black-hole limit surface (lapse floor ~1.8e-44 for 10 Msun)
lapse_floor = 1.8e-44
f_lya = forget["H 2p -> 1s (Lyman alpha)"]["frequency_Hz"]
year = 3.15576e7
out["atom_at_black_hole_limit_surface"] = {
    "lapse_floor_10Msun": lapse_floor,
    "Lyman_alpha_rate_as_labelled_by_outer_layers_Hz": f_lya * lapse_floor,
    "one_Lyman_alpha_cycle_takes_years": 1.0 / (f_lya * lapse_floor) / year,
    "note": "the limit surface is inside the horizon: not observable from outside; the falling atom's own clock is unaffected",
}

path = Path(__file__).with_suffix(".json")
path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=1))
