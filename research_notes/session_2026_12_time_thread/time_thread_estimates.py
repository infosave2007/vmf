#!/usr/bin/env python3
"""Order-of-magnitude test of a 'universe on one time thread' picture.

The optical-fiber memory of the CMF Embryo page stores a state vector serially in a
loop: S_t = F(gamma S_{t-1} + u_t), one cell per 1/f_s, one splitter node.  Here the
same architecture is scaled to the observable universe and confronted with
standard physical bounds and with NVG numbers.  Output: time_thread_estimates.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

# CODATA 2018 / Planck 2018
C = 299_792_458.0
G = 6.67430e-11
HBAR = 1.054571817e-34
K_B = 1.380649e-23
M_P_KG = 1.67262192369e-27
MEV_J = 1.602176634e-13
MPC_M = 3.085677581e22
H0 = 67.4e3 / MPC_M                      # 1/s
T0 = 13.80e9 * 365.25 * 86400.0          # s, age of the universe
OMEGA_B = 0.0493
R_PARTICLE = 46.5e9 * 9.4607e15          # m, comoving particle horizon
LN2 = math.log(2.0)

L_P = math.sqrt(HBAR * G / C**3)
T_P = L_P / C
R_H = C / H0
RHO_CRIT = 3.0 * H0**2 / (8.0 * math.pi * G)          # kg/m^3

# NVG inputs
W0_MEV = 859.0
LAMBDA = 1.05
RHO_C_MEV4 = LAMBDA * W0_MEV**4 / 4.0                   # = U_W(0)
HBARC_MEV_FM = 197.3269804

out: dict = {}

# 0. The fiber ring itself (check of the page numbers)
v_fiber, fs = 2.0e8, 1.0e10
ring = {}
for name, m_cells in (("Compact", 8192), ("GDN", 26214), ("HybridK", 32768)):
    t_lap = m_cells / fs
    ring[name] = {"cells": m_cells, "lap_time_s": t_lap, "length_m": v_fiber * t_lap}
out["fiber_ring_check"] = ring

# 1. How much state the universe holds (bits)
def bits_holo(radius_m: float) -> float:
    return math.pi * radius_m**2 / L_P**2 / LN2       # S/k = A / (4 l_P^2), A = 4 pi R^2
out["state_bits"] = {
    "holographic_bound_Hubble_radius": bits_holo(R_H),
    "holographic_bound_particle_horizon": bits_holo(R_PARTICLE),
    "actual_entropy_total_Egan_Lineweaver_2010": 3.1e104 / LN2,
    "actual_entropy_CMB_photons": 2.03e89 / LN2,
}

# 2. A single thread with one node (the fiber architecture, Planck cells)
n_1d = R_H / L_P
ticks = T0 / T_P
s_holo = out["state_bits"]["holographic_bound_Hubble_radius"]
s_cmb = out["state_bits"]["actual_entropy_CMB_photons"]
s_act = out["state_bits"]["actual_entropy_total_Egan_Lineweaver_2010"]
e_horizon = RHO_CRIT * (4.0 / 3.0) * math.pi * R_H**3 * C**2
ops_lloyd = 2.0 * e_horizon * T0 / (math.pi * HBAR)      # Margolus-Levitin
out["single_thread_one_node"] = {
    "planck_length_m": L_P,
    "planck_time_s": T_P,
    "cells_on_thread_of_Hubble_length": n_1d,
    "ticks_since_big_bang": ticks,
    "deficit_vs_holographic_bits": s_holo / n_1d,
    "deficit_vs_actual_entropy": s_act / n_1d,
    "deficit_vs_CMB_entropy": s_cmb / n_1d,
    "thread_length_needed_for_actual_entropy_m": s_act * L_P,
    "thread_length_needed_over_Hubble_radius": s_act * L_P / R_H,
    "lap_time_for_actual_entropy_s": s_act * T_P,
    "lap_time_over_age": s_act * T_P / T0,
    "ops_one_node_since_big_bang": ticks,
    "ops_universe_Margolus_Levitin_bound": ops_lloyd,
    "ops_deficit": ops_lloyd / ticks,
    "sqrt_holographic_bits": math.sqrt(s_holo),
}

# 3. Locality: a 3D lattice of n^3 cells serialized row-major on one thread.
#    z-neighbours sit n^2 cells apart; a signal along the thread at c is n^2 times slower.
n_side = R_H / L_P
d_earth_moon = 3.844e8
out["locality_cost"] = {
    "slowdown_factor_row_major_planck_lattice": n_side**2,
    "earth_moon_light_time_s": d_earth_moon / C,
    "note": "If turns of the folded thread couple by contact, locality returns, but then the"
            " dynamics is a 3D lattice and the thread is only an index (a relabelling).",
}

# 4. A literal thin string carrying the mass of the observable universe
m_h = RHO_CRIT * (4.0 / 3.0) * math.pi * R_H**3
mu = m_h / R_H
g_mu = G * mu / C**2
out["literal_string"] = {
    "mass_inside_Hubble_radius_kg": m_h,
    "G_mu_over_c2": g_mu,
    "deficit_angle_rad": 8.0 * math.pi * g_mu,
    "max_force_tension_G_mu_limit": 0.25,
    "CMB_bound_G_mu": 1.5e-7,
    "excess_over_CMB_bound": g_mu / 1.5e-7,
}

# 5. Wheeler's one-electron universe (one worldline weaving back and forth in time)
n_baryon = OMEGA_B * m_h / M_P_KG
out["one_electron_universe"] = {
    "electrons_in_Hubble_volume": 0.88 * n_baryon,
    "positrons_predicted": 0.88 * n_baryon,
    "positrons_observed": "negligible fraction (no annihilation gamma background at that level)",
}

# 6. NVG numbers on the thread
a_w_m = HBARC_MEV_FM / W0_MEV * 1e-15
t_w = a_w_m / C
# Bekenstein bound for one cubic cell of side 1/W0 filled at the NVG limiting density
e_cell_mev = RHO_C_MEV4 / W0_MEV**3                # natural units: rho_c * a^3
r_cell = math.sqrt(3.0) / 2.0 / W0_MEV              # 1/MeV
bits_cell = 2.0 * math.pi * e_cell_mev * r_cell / LN2
n_w = R_H / a_w_m
out["nvg_thread"] = {
    "cell_length_hbar_c_over_W0_fm": HBARC_MEV_FM / W0_MEV,
    "tick_s": t_w,
    "rho_c_MeV4": RHO_C_MEV4,
    "max_bits_per_cell_Bekenstein_at_rho_c": bits_cell,
    "cells_on_Hubble_length": n_w,
    "bits_on_Hubble_length": n_w * bits_cell,
    "ticks_since_big_bang": T0 / t_w,
    "deficit_vs_CMB_entropy": s_cmb / (n_w * bits_cell),
    "deficit_vs_actual_entropy": s_act / (n_w * bits_cell),
    "planck_over_W0_length_ratio": L_P / a_w_m,
    "F70_xi_needed_for_W_to_induce_gravity": 8.04e36,
}

# 7. Large-N thread (0+1D quantum mechanics with many channels, as in matrix models)
out["large_N_thread"] = {
    "channels_needed_per_cell_planck_spacing": s_holo / n_1d,
    "matrix_N_for_N2_equal_holographic_bits": math.sqrt(s_holo),
    "N_over_R_H_div_l_P": math.sqrt(s_holo) / n_1d,
    "fiber_page_channels_CWDM": 7,
}

path = Path(__file__).with_suffix(".json")
path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
for sec, vals in out.items():
    print(f"[{sec}]")
    for k, v in vals.items():
        print(f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}")
