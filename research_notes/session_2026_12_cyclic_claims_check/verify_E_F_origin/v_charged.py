#!/usr/bin/env python3
"""Charged semi-closed world: what is mathematics and what is not.
Exterior Reissner-Nordstrom, f(R) = 1 - 2M/R + Q^2/R^2 (G = c = 1, Gaussian charge).
On a time-symmetric slice dR/dl = +-sqrt(f). A semi-closed interior arrives at its boundary with dR/dl < 0,
so the exterior must contain a minimal sphere f = 0. This exists only if M >= |Q|.
"""
import json, math, os
from scipy import constants as C
HERE = os.path.dirname(os.path.abspath(__file__))
c, G, hbar = C.c, C.G, C.hbar
k = 1 / (4 * math.pi * C.epsilon_0)
mPl = math.sqrt(hbar * c / G); lPl = math.sqrt(hbar * G / c**3)
out = {}
Mmin = C.e * math.sqrt(k / G)                       # minimal exterior mass for charge e
out["M_min_for_Q=e_kg"] = Mmin
out["M_min_in_GeV"] = Mmin * c**2 / (1e9 * C.e)
out["M_min_over_m_e"] = Mmin / C.m_e
out["M_min_over_m_p"] = Mmin / C.m_p
out["throat_radius_m"] = G * Mmin / c**2
out["throat_radius_in_l_Planck"] = G * Mmin / c**2 / lPl
for nm, m in (("electron", C.m_e), ("proton", C.m_p)):
    ratio = m / Mmin                                 # M/|Q| in geometric units
    out[nm] = dict(M_over_Q_geometric=ratio, f_min=1 - ratio**2,
                   has_minimal_sphere=bool(ratio >= 1))
# Is 'field above the Schwinger value' a sufficient criterion for discharge? Counter-example: the proton surface.
ES = C.m_e**2 * c**3 / (C.e * hbar)
E_p = k * C.e / (0.8414e-15)**2
out["Schwinger_field_V_m"] = ES
out["proton_surface_field_over_Schwinger"] = E_p / ES
out["radius_inside_which_field_of_charge_e_exceeds_Schwinger_m"] = math.sqrt(k * C.e / ES)
# energetic criterion for discharge of a charged black hole: e * Phi_horizon > m_e c^2
# e*Q/r_+ in SI units is k e^2 / r_+
ePhi = k * C.e**2 / (G * Mmin / c**2)
out["e_Phi_horizon_GeV_extremal_Q=e"] = ePhi / (1e9 * C.e)
out["e_Phi_horizon_over_me_c2"] = ePhi / (C.m_e * c**2)
out["Z_alpha_for_Q=e"] = C.fine_structure
out["reading"] = ("Mathematics inside classical Einstein-Maxwell theory: a semi-closed charged world needs M >= |Q|/sqrt(G); "
                  "the electron misses this by a factor 2e21, so it has no throat. "
                  "The discharge argument: the field exceeds the Schwinger value near ANY point charge e inside about 3e-14 m "
                  "(the proton surface field is about 1500 Schwinger fields and the proton does not discharge), "
                  "so 'field above Schwinger' alone is not the criterion. The energetic criterion e*Phi_horizon > m_e c^2 is met "
                  "by a factor 2e21, so discharge is expected semiclassically (from memory: Gibbons 1975), "
                  "but the horizon radius is 0.085 Planck lengths, outside the domain of classical geometry.")
json.dump(out, open(os.path.join(HERE, "v_charged.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
