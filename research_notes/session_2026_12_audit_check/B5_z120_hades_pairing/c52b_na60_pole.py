#!/usr/bin/env python3
"""Side check for 5.2: rho pole mass on the NA60 trajectory used by f102 (paper quotes '790.0 MeV')."""
import json, math, sys, warnings
from pathlib import Path
sys.dont_write_bytecode = True; warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; VER = HERE.parents[2] / "verification"; sys.path.insert(0, str(VER))
import numpy as np
if not hasattr(np, "trapz"): np.trapz = np.trapezoid
import nvg_frontier5_hades_spectral_dileptons as f5
p5, _ = f5.load_b5_winner_params(); kg = f5.b5._gl_grid(); hc3 = p5["hbar_c"] ** 3; n0 = p5["n0_fm3"]
t = np.linspace(2.5, 11.0, 12); fr = (t - 2.5) / 8.5
nr = 1.20 * np.power(0.25 / 1.20, np.power(fr, 1.1)); T = 158.0 * np.power(118.0 / 158.0, np.power(fr, 0.85))
g = (p5["W0"], 20.0, 5.0, -1.0, 400.0, 5.0); rows = []
for Tv, n in zip(T, nr):
    bn = float(n * n0 * hc3); st = f5.b5._solve_fixed_BDT_point(p5, float(Tv), bn, 0.10 * bn, guess=g, k_grid=kg)
    g = (st["W"], st["s"], st["A0"], st["rho0"], st["mu_B"], st["mu_D"]); po = f5.vector_pole_masses(p5, st)
    rows.append({"T": round(float(Tv), 1), "n_over_n0": round(float(n), 3), "m_rho_eff_MeV": round(po["m_rho_eff_MeV"], 1), "m_omega_T_MeV": round(po["m_omega_T_MeV"], 1), "m_rho_BR_MeV": round(po["m_rho_brown_rho_control_MeV"], 1)})
out = {"na60_trajectory_f102": rows, "m_rho_eff_range_MeV": [min(r["m_rho_eff_MeV"] for r in rows), max(r["m_rho_eff_MeV"] for r in rows)],
       "note": "f102 lines 99-110 define the quoted 'pole' as argmax over a 10-MeV grid in 480..950 MeV of spectrum*exp(M/150)/M^1.5, not as m_rho_eff"}
(HERE / "c52b_na60_pole.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
