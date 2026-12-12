#!/usr/bin/env python3
"""B6 6.8: own check of the Paper26 LLG trace identity  chi''_xx + chi''_yy = 2 mu0 Ms / dH  on Kittel resonance
(preprints/Paper26...tex:110,149).  Linearised LLG with Gilbert damping, stiffness fields Hx, Hy (tesla units)."""
import json, math
from pathlib import Path
import numpy as np
g = 1.760859630e11  # rad s^-1 T^-1
def chi(Hx, Hy, Ms, alpha, w):
    # m_dot = -g m x H_eff + alpha m x m_dot, linearised about z; drive h along x or y
    A = np.array([[1j * w, g * Hy + 1j * alpha * w], [-(g * Hx + 1j * alpha * w), 1j * w]], dtype=complex)
    # A @ (mx,my) = g*Ms * (hy, -hx)
    inv = np.linalg.inv(A)
    cx = inv @ (g * Ms * np.array([0, -1.0]))   # response to hx
    cy = inv @ (g * Ms * np.array([1.0, 0]))    # response to hy
    return cx[0], cy[1]
rows = []
for name, Ms, dH in (("illustrative slab A (own values Ms=0.178 T, dH=28.4 Oe; not the paper table)", 0.178, 28.4e-4), ("illustrative slab B (own values Ms=0.35 T, dH=100 Oe)", 0.35, 100e-4), ("sphere-like Hx=Hy (own values)", 0.178, 28.4e-4)):
    w = 2 * math.pi * 12.815e9
    B0 = w / g
    if "sphere" in name: Hx = Hy = B0
    else:
        Hy = -Ms / 2 + math.sqrt(Ms * Ms / 4 + B0 * B0); Hx = Hy + Ms   # tangential slab: w = g sqrt(Hy (Hy + Ms))
    alpha = g * dH / (2 * w)
    cxx, cyy = chi(Hx, Hy, Ms, alpha, w)
    s = abs(cxx.imag) + abs(cyy.imag)
    rows.append({"case": name, "Hx_T": Hx, "Hy_T": Hy, "alpha": alpha, "chi''_xx+chi''_yy": s, "2Ms/dH": 2 * Ms / dH, "ratio": s / (2 * Ms / dH),
                 "w_y": abs(cyy.imag) / s, "Hx/(Hx+Hy)": Hx / (Hx + Hy)})
Path(__file__).with_name("p1_paper26_llg_trace.json").write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps(rows, indent=1))
