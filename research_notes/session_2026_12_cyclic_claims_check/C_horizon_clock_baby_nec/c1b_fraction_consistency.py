#!/usr/bin/env python3
"""C1 addendum: is 'real entropy / S_max = 1.37e-18' a like-for-like comparison?

Inputs read from the arXiv abstract of Egan & Lineweaver 2010 (0909.3983), fetched to lit/more_abs3.xml:
  S_obs (observable universe, particle horizon)      = 3.1e104 k
  S_CEH (cosmic event horizon, their cosmology)      = 2.6e122 k
  S_CEHint (entropy inside the cosmic event horizon) = 1.2e103 k
My own numbers (c1_c2_c4_horizon_entropy.json): Hubble sphere, event horizon, flat LCDM, H0 = 67.4, Omega_m = 0.315.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
b = json.loads((HERE / "c1_c2_c4_horizon_entropy.json").read_text())["H0_67.4"]
GLY = 9.4607304725808e15 * 1e9
R_H = b["R_H_m"] / GLY
R_E = b["event_horizon_radius_Gly"]
R_P = 46.14  # Gly, particle horizon (repo horizon_sink_regimes.json: 46.138)
S_OBS, S_CEH_EL, S_CEHINT = 3.1e104, 2.6e122, 1.2e103

out = {
    "radii_Gly": {"Hubble": R_H, "event_horizon": R_E, "particle_horizon": R_P},
    "volume_fraction_Hubble_sphere_of_observable": (R_H / R_P) ** 3,
    "volume_fraction_event_horizon_of_observable": (R_E / R_P) ** 3,
    "external_fraction_S_obs_over_S_Hubble": S_OBS / b["S_Hubble_kB"],
    "Egan_Lineweaver_like_for_like_S_CEHint_over_S_CEH": S_CEHINT / S_CEH_EL,
    "entropy_inside_Hubble_sphere_volume_scaled_kB": S_CEHINT * (R_H / R_E) ** 3,
    "like_for_like_fraction_Hubble_sphere": S_CEHINT * (R_H / R_E) ** 3 / b["S_Hubble_kB"],
    "S_Hubble_kB": b["S_Hubble_kB"],
    "S_event_horizon_now_kB_mine": b["S_event_horizon_now_kB"],
    "S_de_Sitter_asymptotic_kB_mine": b["S_de_Sitter_asymptotic_kB"],
    "repo_values": {"event_horizon_now_kB": 2.9945684071389673e122, "de_Sitter_asymptotic_kB": 3.3071907683106775e122,
                    "source": "research_notes/session_2026_12_time_thread/horizon_sink_regimes.json:19,21"},
    "note": "3.1e104 k is the entropy of the whole observable universe (particle-horizon volume). The Hubble sphere holds about 3.1 percent of "
            "that volume. A like-for-like ratio is about 3.5e-20 (4.6e-20 for the event horizon in their own numbers), not 1.37e-18. The arithmetic 3.1e104/2.265e122 itself is right. "
            "Volume scaling assumes a uniform black-hole entropy density, as Egan and Lineweaver do for the event-horizon interior.",
}
out["ratio_external_to_like_for_like"] = out["external_fraction_S_obs_over_S_Hubble"] / out["like_for_like_fraction_Hubble_sphere"]
(HERE / "c1b_fraction_consistency.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
