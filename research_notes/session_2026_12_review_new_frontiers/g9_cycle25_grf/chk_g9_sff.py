#!/usr/bin/env python3
"""F134 calibration: same SFF pipeline on GUE/GOE random matrices and on the cavity at alpha=0."""
import math, sys
from pathlib import Path
import numpy as np
RUN = Path(__file__).resolve().parent / "run" / "verification"
sys.path.insert(0, str(RUN))
import nvg_frontier134_spectral_form_factor_ramp_black_hole_scrambling_audit as f
from nvg_frontier125_math_2d_magnetic_quantum_chaos_gue_riemann_audit import _build_hayward_sinai_2d

taus = np.linspace(0.03, 1.50, 90)
dip = (taus >= 0.06) & (taus <= 0.25); ramp = (taus >= 0.22) & (taus <= 0.85); plat = (taus >= 1.05) & (taus <= 1.42)
def metrics(k):
    return float(np.min(k[dip])), float(np.polyfit(taus[ramp], k[ramp], 1)[0]), float(np.mean(k[plat]))

rng = np.random.default_rng(1)
N = 700
def gue():
    a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)); return np.linalg.eigvalsh((a + a.conj().T) / 2)
def goe():
    a = rng.normal(size=(N, N)); return np.linalg.eigvalsh((a + a.T) / 2)
for name, gen in (("GUE", gue), ("GOE", goe)):
    for rep in range(3):
        runs = [f._sff_curve(f._unfold_polynomial(gen()), taus) for _ in range(5)]
        print(name, rep, "dip=%.3f slope=%.3f plateau=%.3f" % metrics(f._smooth(np.mean(runs, axis=0), 5)))

# cavity without magnetic flux (time-reversal symmetric => GOE expected)
centers = [(0.52, 0.37), (0.56, 0.41), (0.48, 0.34), (0.54, 0.35), (0.50, 0.40)]
for alpha in (0.0, 0.137, 0.25):
    runs = []
    for cx, cy in centers:
        ev, _, n = _build_hayward_sinai_2d(cx, cy, alpha_flux=alpha)
        runs.append(f._sff_curve(f._unfold_polynomial(np.real(ev)), taus))
    print("cavity alpha=%.3f n_sites=%d" % (alpha, n), "dip=%.3f slope=%.3f plateau=%.3f" % metrics(f._smooth(np.mean(runs, axis=0), 5)))
# other center sets for the flux cavity
rng2 = np.random.default_rng(7)
for trial in range(4):
    cs = [(0.45 + 0.15 * rng2.random(), 0.30 + 0.15 * rng2.random()) for _ in range(5)]
    runs = [f._sff_curve(f._unfold_polynomial(np.real(_build_hayward_sinai_2d(cx, cy, 0.137)[0])), taus) for cx, cy in cs]
    print("cavity alpha=0.137 random centers trial", trial, "dip=%.3f slope=%.3f plateau=%.3f" % metrics(f._smooth(np.mean(runs, axis=0), 5)))
