#!/usr/bin/env python3
"""5.2 side check: share of the time-integrated HADES-trajectory yield emitted while the rho pole is above 950 MeV.
Uses the pole table saved by c52_c53_hades_star.py (no repo solver call); rate formula re-typed from f5 lines 133-148."""
import json, math
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
tr = json.loads((HERE / "c52_c53_hades_star.json").read_text())["5.2_hades_trajectory"]
MPI, MRV, GRV, AL, n0 = 139.57039, 775.3, 149.1, 1 / 137.035999, 0.16
import sys; sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2] / "verification"))
import nvg_frontier5_hades_spectral_dileptons as f5
MPI, GRV, AL = f5.M_PI, f5.GAMMA_RHO_VAC, f5.ALPHA_EM
times = np.linspace(1.0, 11.0, 16); w = np.full(16, times[1] - times[0]); w[0] *= 0.5; w[-1] *= 0.5
def rate(M, r):
    T, nr, mr, mo = r["T"], r["n_over_n0"], r["m_rho_eff_own_MeV"], r["m_omega_T_MeV"]
    gr, go = 120.0 * nr / 1.5, 50.0 * nr / 1.5
    gpp = GRV * (MRV / M) * ((M * M - 4 * MPI ** 2) / (MRV ** 2 - 4 * MPI ** 2)) ** 1.5 if M > 2 * MPI else 0.0
    gt = gpp + gr
    rho = mr ** 4 * M * gt / ((M * M - mr * mr) ** 2 + (M * gt) ** 2); om = (1 / 9) * mo ** 4 * M * go / ((M * M - mo * mo) ** 2 + (M * go) ** 2)
    return (300.0 / (nr * n0)) * AL ** 2 / (3 * math.pi ** 3 * M) / math.expm1(M / T) * (rho + om)
out = {}
for M in (200.0, 300.0, 500.0, 700.0, 800.0, 900.0):
    y = np.array([rate(M, r) for r in tr]) * w
    hi = np.array([r["m_rho_eff_own_MeV"] > 950.0 for r in tr])
    out[str(int(M))] = {"share_of_yield_from_steps_with_pole_above_950MeV": round(float(y[hi].sum() / y.sum()), 3)}
out["steps_with_pole_above_950"] = int(sum(r["m_rho_eff_own_MeV"] > 950.0 for r in tr)); out["n_steps"] = len(tr)
(HERE / "c52c_yield_by_step.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
