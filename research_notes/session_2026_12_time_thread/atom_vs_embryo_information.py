#!/usr/bin/env python3
"""How much information fits in a hydrogen atom, compared with the CMF Embryo ring state.

Embryo numbers are taken from the optical_fiber_embryo page: 7 recurrent layers, each
holding a state of M = 32 768 numbers in the HybridK ring, stored at INT4 ... 8 bits.
Atom: (a) Bekenstein bound S <= 2 pi E R / (hbar c); (b) Holevo: a d-level system yields at
most log2 d readable bits; (c) how long the atom keeps a bit.  Output: .json next to this file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HBARC_EV_M = 1.973269804e-7
A0 = 5.29177210903e-11
LN2 = math.log(2.0)
M_H_EV = 938.783e6 + 0.0          # hydrogen atom rest energy (proton + electron - 13.6 eV)
W0_EV, G_S = 859.0e6, 1.0923
out: dict = {}

# Embryo ring state
layers, cells = 7, 32768
numbers = layers * cells
out["embryo_state"] = {"recurrent_layers": layers, "numbers_per_layer": cells, "numbers_total": numbers,
                       "bits_INT4": numbers * 4, "bits_8bit": numbers * 8,
                       "bits_at_ENOB_6_to_8": [numbers * 6, numbers * 8],
                       "ring_volume_m3_SMF28_core_655m": math.pi * (4.5e-6) ** 2 * 655.0}

# (a) Bekenstein bound for hydrogen
def bekenstein_bits(e_ev, r_m):
    return 2 * math.pi * e_ev * r_m / HBARC_EV_M / LN2

beck = {
    "full_rest_energy_R_a0": bekenstein_bits(M_H_EV, A0),
    "binding_energy_only_13p6eV_R_a0": bekenstein_bits(13.6057, A0),
    "full_rest_energy_Rydberg_n100_R": bekenstein_bits(M_H_EV, 1e4 * A0),
    "proton_alone_R_0p84fm": bekenstein_bits(938.272e6, 0.8409e-15),
    "NVG_condensate_share_g_s_W0_over_M": G_S * W0_EV / 938.272e6,
}
out["atom_bekenstein_bound_bits"] = beck
v_atom = 4 / 3 * math.pi * A0**3
out["density_bits_per_m3"] = {
    "atom_bekenstein": beck["full_rest_energy_R_a0"] / v_atom,
    "embryo_ring_8bit": numbers * 8 / out["embryo_state"]["ring_volume_m3_SMF28_core_655m"],
}

# (b) Holevo: readable bits = log2(dimension)
def dim_up_to(n_max, spins=2 * 2):   # 2 electron spin x 2 nuclear spin, n^2 orbitals per n
    return spins * sum(n * n for n in range(1, n_max + 1))

hol = {"ground_state_1s_hyperfine_states": 4, "ground_state_bits": math.log2(4)}
for n_max in (1, 2, 10, 100, 300, 1000):
    hol[f"bits_up_to_n={n_max}"] = math.log2(dim_up_to(n_max))
out["atom_readable_bits_Holevo"] = hol

# (c) how long the atom keeps the information
out["memory_time"] = {
    "hyperfine_21cm_lifetime_years": 1.1e7,
    "ground_state_electron_level": "stable",
    "Rydberg_n100_radiative_lifetime_s_order": 1e-3 * (100 / 30) ** 3,  # ~ n^3 scaling, n=30 ~ 1e-3 s at 0 K? rough
}

# comparisons
emb8 = numbers * 8
out["comparison"] = {
    "Bekenstein_atom_over_Embryo_8bit": beck["full_rest_energy_R_a0"] / emb8,
    "Embryo_8bit_over_atom_ground_readable": emb8 / hol["ground_state_bits"],
    "Embryo_8bit_over_atom_n100_readable": emb8 / hol["bits_up_to_n=100"],
    "hydrogen_atoms_to_store_Embryo_state_ground_state": emb8 / 2,
    "atoms_in_one_microgram_H": 1e-9 / 1.6735e-27,
}
path = Path(__file__).with_suffix(".json")
path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=1))
