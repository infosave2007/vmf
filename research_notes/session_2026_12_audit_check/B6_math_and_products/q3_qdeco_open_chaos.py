#!/usr/bin/env python3
"""B6 6.6: spot checks of qdeco-bench v0.3.1 open_quantum / chaos / exporters against analytic results.
Usage: python -B q3_qdeco_open_chaos.py <src-dir>"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad
sys.path.insert(0, sys.argv[1])
from qdeco_bench import open_quantum as OQ, chaos as CH, exporters as EX, decoherence as D
out = {}
# 1. Liouvillian: qubit amplitude damping + detuning, analytic solution
g, w, t = 0.7, 2.3, 1.9
H = 0.5 * w * np.array([[1, 0], [0, -1]], complex); Lm = math.sqrt(g) * np.array([[0, 1], [0, 0]], complex)  # |0><1|
rho0 = np.array([[0.3, 0.4 - 0.1j], [0.4 + 0.1j, 0.7]], complex)
Lsup = OQ.build_liouvillian_superoperator(H, [Lm])
from scipy.linalg import expm
rho_t = (expm(Lsup * t) @ rho0.reshape(-1, order="F")).reshape(2, 2, order="F")
p1 = 0.7 * math.exp(-g * t); c01 = (0.4 - 0.1j) * np.exp(-1j * w * t - g * t / 2)
out["amplitude_damping_max_abs_err"] = float(max(abs(rho_t[1, 1] - p1), abs(rho_t[0, 0] - (1 - p1)), abs(rho_t[0, 1] - c01)))
# 2. random GKSL generator d=4: trace preservation and positivity of Choi matrix of exp(L t)
rng = np.random.default_rng(5); d = 4
A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); Hh = (A + A.conj().T) / 2
Ls = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(3)]
E = expm(OQ.build_liouvillian_superoperator(Hh, Ls) * 0.37)
choi = np.zeros((d * d, d * d), complex)
for i in range(d):
    for j in range(d):
        e = np.zeros((d, d), complex); e[i, j] = 1
        choi += np.kron(e, (E @ e.reshape(-1, order="F")).reshape(d, d, order="F"))
tr = [abs(np.trace((E @ np.eye(d)[:, [i]].dot(np.eye(d)[[j], :]).astype(complex).reshape(-1, order="F")).reshape(d, d, order="F")) - (1 if i == j else 0)) for i in range(d) for j in range(d)]
out["random_gksl_d4"] = {"max_trace_err": float(max(tr)), "choi_min_eig": float(np.linalg.eigvalsh((choi + choi.conj().T) / 2)[0])}
# 3. spacing-ratio surmise densities: normalisation and means; large-N reference constants
for ens, exact in (("poisson", 2 * math.log(2) - 1), ("goe", 4 - 2 * math.sqrt(3)), ("gue", 2 * math.sqrt(3) / math.pi - 0.5)):
    n0 = quad(lambda r: float(CH.wigner_surmise_r_pdf(np.array([r]), ens)[0]), 0, 1)[0]
    m0 = quad(lambda r: r * float(CH.wigner_surmise_r_pdf(np.array([r]), ens)[0]), 0, 1)[0]
    out[f"surmise_{ens}"] = {"norm": n0, "mean": m0, "exact_surmise_mean": exact}
out["package_reference_constants"] = {"R_MEAN_GOE": CH.R_MEAN_GOE, "R_MEAN_GUE": CH.R_MEAN_GUE,
    "note": "0.5307 / 0.5996 are large-N numerical values of Atas et al.; the 3x3 surmise means are 0.5359 / 0.6027"}
# 4. estimator on sampled GOE / GUE matrices (N=400, 30 samples)
def rmean(kind):
    vals = []
    for _ in range(30):
        M = rng.normal(size=(400, 400)) + (1j * rng.normal(size=(400, 400)) if kind == "gue" else 0)
        vals.append(CH.spacing_ratio_stats(np.linalg.eigvalsh((M + M.conj().T) / 2))["mean"])
    return float(np.mean(vals)), float(np.std(vals) / math.sqrt(len(vals)))
out["sampled_GOE_<r>"] = rmean("goe"); out["sampled_GUE_<r>"] = rmean("gue")
# 5. exporter calibration: L = sqrt(Gamma/2) sigma_z -> coherence exp(-Gamma t); phase damping p = 1-exp(-2 Gamma t)
cfg = D.DEFAULT_OPTOMECHANICAL_PLATFORMS[1]
spec = EX.export_qutip_dephasing_spec(cfg); Gam = spec["gamma_total_hz"]
ops = [c["matrix"] for c in spec["channels"]]
tt = 0.3 / Gam
r = (expm(OQ.build_liouvillian_superoperator(np.zeros((2, 2), complex), ops) * tt) @ np.array([[.5, .5], [.5, .5]], complex).reshape(-1, order="F")).reshape(2, 2, order="F")
qk = EX.export_qiskit_noise_params(cfg, gate_time_s=tt)
out["exporter"] = {"coherence_ratio_lindblad": float(abs(r[0, 1]) / 0.5), "exp(-Gamma t)": math.exp(-0.3), "sqrt(1-p_phase)": math.sqrt(1 - qk["p_phase"])}
# 6. speed limit / uncertainty constants
x = np.linspace(-12, 12, 2048); u = OQ.analyze_wavefunction_uncertainty(x, np.exp(-x * x / 2).astype(complex))
out["gaussian_state"] = {"dx_dp": u["Heisenberg_dx_dp"], "Sx+Sp": u["BBM_sum_Sx_Sp"], "1+ln(pi)": 1 + math.log(math.pi), "CramerRao": u["Cramer_Rao_varx_IF"]}
out["MT_qsl_1GeV_s"] = [OQ.mandelstam_tamm_qsl_s(1.0), math.pi * 6.582119569e-25 / 2]
Path(__file__).with_name("q3_qdeco_open_chaos.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
