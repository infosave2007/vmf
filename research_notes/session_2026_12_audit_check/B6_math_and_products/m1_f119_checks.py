#!/usr/bin/env python3
"""B6 checks 6.3 / 6.4: f119 Bakry-Emery applicability and 'continuum' limit of the transfer matrix.
Imports the repo module read-only (run with python -B); never calls its main()."""
import json, math, sys
from pathlib import Path
import numpy as np, sympy as sp
from scipy.special import ive
from scipy.linalg import eigh
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "verification"))
import nvg_frontier119_math_yang_mills_stueckelberg_mass_gap_audit as f119
import nvg_frontier5_hades_spectral_dileptons as f5

out = {}
p5, _ = f5.load_b5_winner_params()
w0, lw, q = float(p5["W0"]), float(p5["lam_W"]), float(p5["q_phi"])
out["params"] = {"W0": w0, "lam_W": lw, "q_phi": q, "q_phi*W0": q * w0}

# --- 6.3: global convexity of V(W,A) used in the script -------------------------------------
W, A1, A2, A3 = sp.symbols("W A1 A2 A3", real=True)
w0s, lws, qs = sp.symbols("w0 lw q", positive=True)
V = (lws / 4) * (W**2 - w0s**2) ** 2 + sp.Rational(1, 2) * qs**2 * W**2 * (A1**2 + A2**2 + A3**2)
H = sp.hessian(V, [W, A1, A2, A3])
out["hessian_WW"] = str(sp.simplify(H[0, 0]))
sub = {w0s: w0, lws: lw, qs: q}
def min_eig(pt):
    Hn = np.array(H.subs(sub).subs(pt).evalf(), dtype=float)
    return float(np.linalg.eigvalsh(Hn)[0])
pts = {
    "vacuum W=W0,A=0": {W: w0, A1: 0, A2: 0, A3: 0},
    "W=0,A=0": {W: 0, A1: 0, A2: 0, A3: 0},
    "W=0.5*W0,A=0": {W: 0.5 * w0, A1: 0, A2: 0, A3: 0},
    "W=W0,A1=2*W0": {W: w0, A1: 2 * w0, A2: 0, A3: 0},
    "W=W0,A1=5*W0": {W: w0, A1: 5 * w0, A2: 0, A3: 0},
}
out["min_hessian_eigenvalue_MeV2"] = {k: min_eig(v) for k, v in pts.items()}
# 2x2 block (W, A1) determinant, A2=A3=0
det2 = sp.factor(sp.simplify(H[0, 0] * H[1, 1] - H[0, 1] ** 2).subs({A2: 0, A3: 0}))
out["det_WA1_block"] = str(det2)
# threshold |A| at W=W0 above which Hessian is indefinite: lw(3W^2-w0^2) < 3 q^2 A^2
out["A_threshold_at_vacuum_W_MeV"] = math.sqrt(2 * lw * w0**2 / (3 * q**2))
# normalisability of exp(-V): int d^3A exp(-q^2 W^2 A^2/2) = (2pi)^{3/2}/(qW)^3  -> int dW W^-3 diverges at 0
eps = sp.symbols("eps", positive=True)
Wp = sp.symbols("Wp", positive=True)
out["int_d3A_exp(-V_A)"] = "(2*pi)**(3/2)/(q*W)**3"
out["int_eps^1_W^-3_dW"] = str(sp.integrate(Wp**-3, (Wp, eps, 1)))
out["gibbs_measure_exp(-V)_normalisable"] = False
# what the script actually evaluates: Hessian at ONE point
r = f119._symbolic_bakry_emery_theorem(w0, lw, q)
out["script_result"] = r
out["gap_equals_input_q_phi_times_W0"] = abs(r["bakry_emery_strict_mass_gap_MeV"] - q * w0) < 1e-9

# --- 6.4: what the transfer matrix is, and its 'continuum' limit ------------------------------
# state space = ONE angle theta on a circle -> kernel K(theta,theta') : 0+1D quantum mechanics (planar rotor/pendulum)
conv = [f119._lattice_transfer_gap(n, beta=20.0, a_m0=0.5) for n in (16, 32, 64, 128)]
out["gap_beta20_am0_0p5"] = conv
out["gap_beta4_am0_0p5_as_in_paper_text"] = f119._lattice_transfer_gap(128, beta=4.0, a_m0=0.5)
out["harmonic_estimate_am0/sqrt(beta)_beta20"] = 0.5 / math.sqrt(20.0)
# massless control: free rotor, eigenvalues ~ I_n(beta): gap = -ln(I1/I0) ~ 1/(2 beta)
for b in (20.0, 100.0):
    out[f"massless_gap_beta{int(b)}"] = {"script": f119._lattice_transfer_gap(128, beta=b, a_m0=0.0)["a_m_gap"],
                                         "bessel_-ln(I1/I0)": -math.log(ive(1, b) / ive(0, b)), "1/(2beta)": 1 / (2 * b)}
# own independent transfer matrix (not using script) + continuum scan exactly as the script defines it
def own_gap(n, beta, am0):
    th = -math.pi + 2 * math.pi * np.arange(n) / n
    S = beta * (1 - np.cos(th[:, None] - th[None, :])) + 0.5 * am0**2 * ((1 - np.cos(th))[:, None] + (1 - np.cos(th))[None, :])
    ev = np.sort(eigh(np.exp(-S) * (2 * math.pi / n), eigvals_only=True))[::-1]
    return -math.log(ev[1] / ev[0])
m_phys = r["m_omega_MeV"] * 1e-3
rows = []
for a in (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
    beta = 1.0 / (0.1 * a)
    n = 128 if a >= 0.125 else 512
    g_own = own_gap(n, beta, m_phys * a)
    g_scr = f119._lattice_transfer_gap(n, beta=beta, a_m0=m_phys * a)["a_m_gap"]
    rows.append({"a_GeV_inv": a, "beta": beta, "N": n, "a_m_gap_own": g_own, "a_m_gap_script": g_scr,
                 "m_from_gap_GeV": g_own / a, "ratio_to_input_0p7826": g_own / a / m_phys,
                 "sqrt(0.1*a)_prediction_of_ratio": math.sqrt(0.1 * a)})
out["continuum_scan_script_convention"] = rows
out["continuum_scan_in_script_gates"] = False  # cont_rows stored but no gate uses them (script lines 137-147)
stored = json.loads((REPO / "verification" / "nvg_frontier119_math_yang_mills_stueckelberg_mass_gap_audit_results.json").read_text())
out["stored_continuum_scaling_check"] = stored.get("continuum_scaling_check")
out["stored_gates"] = stored.get("gates")
Path(__file__).with_name("m1_f119_checks.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
print(json.dumps(out, indent=2, default=str))
