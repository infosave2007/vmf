#!/usr/bin/env python3
"""C3: what the repo's time-thread session actually says about ~4e61 'channels', and the algebra of the match.

Reads repo files (read-only), records file:line hits, and evaluates the identity
  external:  dS_max/dt * t_Pl [bits] = 3 pi (1+w) (R_H/l_P) / ln 2
  repo:      channels per Planck cell = S_holo[bits] / (R_H/l_P) = pi (R_H/l_P) / ln 2
  ratio   =  3 (1+w)
"""
import json
import math
import re
from pathlib import Path

REPO = Path("/home/user/vmf")
SESS = REPO / "research_notes/session_2026_12_time_thread"

hits = []
pat = re.compile(r"канал|channel|10⁶¹|e\+61|R_H/l_P|R_H / L_P|N_over_R_H")
for f in sorted(SESS.rglob("*")):
    if f.suffix not in (".md", ".json", ".py") or "__pycache__" in f.parts:
        continue
    try:
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        continue
    for i, line in enumerate(lines, 1):
        if pat.search(line):
            hits.append({"file": str(f.relative_to(REPO)), "line": i, "text": line.strip()[:260]})

d = json.loads((SESS / "time_thread_estimates.json").read_text())
repo_channels = d["large_N_thread"]["channels_needed_per_cell_planck_spacing"]
repo_cells = d["single_thread_one_node"]["cells_on_thread_of_Hubble_length"]
repo_ratio = d["large_N_thread"]["N_over_R_H_div_l_P"]

mine = json.loads(Path(__file__).with_name("c1_c2_c4_horizon_entropy.json").read_text())["H0_67.4"]
ext_rate = mine["dS_dt_bits_per_Planck_time"]

out = {
    "repo_hits": hits,
    "repo_numbers": {
        "cells_on_thread_R_H_over_l_P": repo_cells,
        "channels_needed_per_cell": repo_channels,
        "definition_in_repo_code": "time_thread_estimates.py:142  s_holo / n_1d  = holographic bits of the Hubble sphere divided by R_H/l_P",
        "sqrt(S_holo)/(R_H/l_P)": repo_ratio,
    },
    "external_rate_bits_per_Planck_time": ext_rate,
    "ratio_external_to_repo": ext_rate / repo_channels,
    "identity": {
        "ratio_formula": "3 (1 + w_eff)",
        "ratio_today_1+w=0.315": 3 * 0.315,
        "ratio_matter_era_1+w=1": 3.0,
        "ratio_radiation_era_1+w=4/3": 4.0,
        "ratio_de_Sitter": 0.0,
        "both_are": "(R_H/l_P) times an O(1) factor: pi/ln2 = %.4f for the repo, 3 pi (1+w)/ln2 = %.4f today for the external text"
                    % (math.pi / math.log(2), 3 * math.pi * 0.315 / math.log(2)),
        "why_near_1_today": "3 * Omega_m = 0.945 because Omega_m happens to be close to 1/3 today; at other epochs the ratio is 3, 4 or tends to 0",
    },
    "repo_verdict_on_the_channels_variant": {
        "README.md:26": "table row 'thread with N channels per cell (matrix models)': N ~ 3.8e61 channels per cell, last column 'physically admissible'",
        "README.md:46-53": "'what stays alive': one time axis with a huge number of channels exists in real physics (BFSS, SYK, Page-Wootters); N ~ 2 R_H/l_P is called 'known numerology of holography, not a new prediction'",
        "README.md:59-62": "only 'one time, huge number of channels' is admissible; it coincides with known holographic and matrix models; NVG calculations neither single it out nor refute it",
        "meaning_of_repo_number": "a static count: how many channels PER PLANCK CELL OF A THREAD OF LENGTH R_H are needed to store the whole holographic bound; not a rate per tick",
        "meaning_of_external_number": "a rate: growth of the Hubble-sphere area bound per Planck time",
    },
}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "repo_hits"}, indent=2, ensure_ascii=False))
print("hits:", len(hits))
for h in hits:
    print(h["file"], h["line"], h["text"][:150])
