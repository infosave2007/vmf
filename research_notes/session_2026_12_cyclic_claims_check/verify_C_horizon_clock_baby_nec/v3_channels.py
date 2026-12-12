"""C3: the repo number and the external number are both multiples of R_H/l_P. Own algebra and numbers."""
import json, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
b = json.loads((HERE / "v1_horizon_numeric.json").read_text())["H0_67.4"]
x = b["R_H_over_lP"]
repo = math.pi * x / math.log(2)                 # S_holo[bits] / (R_H/l_P)  (time_thread_estimates.py:142)
ext = b["dSdt_finite_difference_bits_per_tP"]    # from the numerical history, not from the formula
out = {"R_H_over_lP": x, "repo_channels_per_cell": repo, "repo_json_value": 3.848804709892571e61,
       "external_bits_per_planck_time": ext, "ratio_external_to_repo": ext / repo,
       "identity": "dS/dt = 3(1+w) H S  =>  (dS/dt) t_P = 3(1+w) * S / (R_H/l_P); ratio = 3(1+w)",
       "ratio_by_era": {"today (1+w = 0.315)": 0.945, "matter (w = 0)": 3.0, "radiation (w = 1/3)": 4.0, "de Sitter (w = -1)": 0.0},
       "repo_refs": {"time_thread_estimates.py:142": "channels_needed_per_cell_planck_spacing = s_holo / n_1d",
                     "time_thread_estimates.json:74": 3.848804709892571e61, "time_thread_estimates.json:28": 8.491833370374998e60,
                     "README.md:26": "row 'thread with N channels per cell (matrix models)': 'physically admissible'",
                     "README.md:46-53": "'what stays alive'; 'known numerology of holography, not a new prediction'",
                     "README.md:59-62": "NVG calculations neither single it out nor refute it"},
       "meaning": "repo: static count (bound divided by number of Planck cells on a thread of length R_H); external: growth rate of the bound per Planck time. No independent verifier folder of the time-thread session mentions channels (grep), so 'survived the check' is the README's own classification."}
(HERE / "v3_channels.json").write_text(json.dumps(out, indent=2) + "\n"); print(json.dumps(out, indent=2))
