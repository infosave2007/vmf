#!/usr/bin/env python3
"""B3: where the factor 1e11-1e12 of task K comes from, and why it is close to (H_b/H_0)^(1/2).

Task K (repo files): growth of q-1 AFTER the bounce, in the saturated phase x > 1, by x_b^(1/4) = a(x=1)/a_b.
x_b = rho_bounce / rho_c, where the bounce is at curvature radius a_b = l (closed universe) and the radiation
density is extrapolated back from today at constant entropy (task H inputs: H0 = 67.4, T0 = 2.7255 K,
g_s0 = 3.909, g* = 106.75; Omega_K = -0.0005, -0.002, -0.01).
Here x_b is recomputed from scratch and compared with the GR number (H_b/H_0)^(1/2), H_b = c/l.
Identity derived below:  x_b = Omega_r,eff / Omega_K^2 * (c/(H_0 l))^2,  so
    x_b^(1/4) = [Omega_r,eff^(1/4) / |Omega_K|^(1/2)] * (H_b/H_0)^(1/2).
"""
import json, math
from pathlib import Path

c = 299792458.0; G = 6.67430e-11; hbar = 1.054571817e-34; kB = 1.380649e-23
Mpc = 3.0856775814913673e22
ell = 2201.7                               # m, fixed repo number
H0 = 67.4e3 / Mpc
T0 = 2.7255; g_s0 = 3.909; g_star = 106.75
rho_c = 3 * c ** 4 / (8 * math.pi * G * ell ** 2)          # J/m^3 (critical density of the tower: l^2 H^2 = x/(1+x))
rho_crit0 = 3 * H0 ** 2 * c ** 2 / (8 * math.pi * G)       # J/m^3 today
a_rad = math.pi ** 2 / 30 * kB ** 4 / (hbar ** 3 * c ** 3)  # energy density per g per T^4
Hb = c / ell
out = {"inputs": {"ell_m": ell, "H0_km_s_Mpc": 67.4, "T0_K": T0, "g_s0": g_s0, "g_star": g_star},
       "rho_c_J_m3": rho_c, "H_b_over_H_0": Hb / H0, "log10": math.log10(Hb / H0),
       "(H_b/H_0)^(1/2)": math.sqrt(Hb / H0), "log10 (H_b/H_0)^(1/2)": 0.5 * math.log10(Hb / H0)}
# effective radiation fraction today if all g* species were still relativistic at conserved entropy
Omega_r_eff = a_rad * g_star * (T0 * (g_s0 / g_star) ** (1 / 3)) ** 4 / rho_crit0
out["Omega_r_eff = g* (g_s0/g*)^(4/3) a T0^4 / rho_crit0"] = Omega_r_eff
rows = []
repo_xb = {-0.0005: 5.49e47, -0.002: 3.43e46, -0.01: 1.37e45}
c_prof = {"P1": 0.3955, "P2": 0.1136, "P3": 0.0729}
for OmK in (-0.0005, -0.002, -0.01):
    RK0 = c / (H0 * math.sqrt(abs(OmK)))
    a0_over_ab = RK0 / ell                               # bounce at curvature radius l (x_b >> 1)
    Tb = T0 * (g_s0 / g_star) ** (1 / 3) * a0_over_ab
    xb = a_rad * g_star * Tb ** 4 / rho_c
    xb_identity = Omega_r_eff / OmK ** 2 * (Hb / H0) ** 2
    N_sat = 0.25 * math.log(xb)
    rows.append({"Omega_K": OmK, "a0/a_b": a0_over_ab, "x_b (mine)": xb, "x_b (repo, task H/K)": repo_xb[OmK], "mine/repo": xb / repo_xb[OmK],
                 "x_b via identity": xb_identity, "x_b^(1/2)": math.sqrt(xb), "x_b^(1/2) / (H_b/H_0)": math.sqrt(xb) / (Hb / H0),
                 "x_b^(1/4)": xb ** 0.25, "log10 x_b^(1/4)": 0.25 * math.log10(xb),
                 "x_b^(1/4) / (H_b/H_0)^(1/2)": xb ** 0.25 / math.sqrt(Hb / H0),
                 "prefactor Omega_r_eff^(1/4)/|Omega_K|^(1/2)": Omega_r_eff ** 0.25 / math.sqrt(abs(OmK)),
                 "efolds saturated phase after bounce = ln x_b^(1/4)": N_sat,
                 "threshold amplitude 1.2/(c x_b^(1/4)) for P1,P2,P3": {k: 1.2 / (v * xb ** 0.25) for k, v in c_prof.items()}})
out["rows"] = rows
out["external_number"] = {"10^11.4": 10 ** 11.4, "meaning in the external text": "GR growing mode of zeta in radiation contraction from H_0 to H_b = c/l"}
out["reading"] = ("x_b^(1/2) is NOT H_b/H_0: it is (sqrt(Omega_r_eff)/|Omega_K|) * H_b/H_0. The two numbers share the factor (c/(H_0 l))^(1/2) "
                  "because both use the radiation scaling a ~ H^(-1/2) between H = c/l and H_0: the external text for the length of a GR contraction, "
                  "task H for the size of the closed universe (curvature radius over l) at x = 1. They differ by Omega_r_eff^(1/4)/|Omega_K|^(1/2).")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
