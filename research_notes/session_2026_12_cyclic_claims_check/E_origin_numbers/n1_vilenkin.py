"""N1: Vilenkin tunnelling weight exp(-24 pi^2 M_Pl^4 / V) and the Hartle-Hawking weight."""
import json, math
import mpmath as mp
import common as K

mp.mp.dps = 40
out = {"inputs": {"m_P_GeV_nonreduced": K.m_P_GeV, "M_Pl_reduced_GeV": K.M_Pl_red_GeV}}

# identity: 24 pi^2 M_red^4 = (3/8) m_P^4 = 3/(8 G^2) in hbar = c = 1
lhs = 24 * math.pi**2 * K.M_Pl_red_GeV**4
rhs = 3.0 / 8.0 * K.m_P_GeV**4
out["identity_24pi2_Mred4_over_3_8_mP4"] = lhs / rhs

def exponent(E_GeV, M=K.M_Pl_red_GeV):
    """B = 24 pi^2 M^4 / V with V = E^4."""
    return 24 * mp.pi**2 * (mp.mpf(M) / mp.mpf(E_GeV))**4

rows = {}
for name, E in [("V^(1/4) = reduced Planck mass 2.435e18 GeV", K.M_Pl_red_GeV),
                ("V^(1/4) = 2.4e18 GeV (as quoted)", 2.4e18),
                ("V^(1/4) = non-reduced Planck mass 1.22e19 GeV", K.m_P_GeV),
                ("V^(1/4) = 2e16 GeV (GUT)", 2e16),
                ("V^(1/4) = 1e16 GeV (inflation scale upper range)", 1e16),
                ("V^(1/4) = 0.3 GeV", 0.3),
                ("V^(1/4) = 2.25e-12 GeV (today's dark energy, 2.25 meV)", 2.25e-12)]:
    B = exponent(E)
    rows[name] = {"B": float(B) if B < 1e300 else str(B),
                  "log10_P_tunnelling": float(-B / mp.log(10)),
                  "log10_P_hartle_hawking": float(+B / mp.log(10))}
out["table"] = rows

# if the non-reduced mass were used in the same formula at V = m_P^4
out["if_formula_used_with_nonreduced_mass_at_V_eq_mP4_log10P"] = float(-24 * mp.pi**2 / mp.log(10))
out["correct_value_at_V_eq_mP4_nonreduced_log10P"] = float(-mp.mpf(3) / 8 / mp.log(10))

# where is B = 1 (weight exp(-1)), and B = ln 2
E1 = (24 * math.pi**2) ** 0.25 * K.M_Pl_red_GeV
out["B_equals_1_at_V14_GeV"] = E1
out["B_equals_1_at_V14_in_reduced_Planck_masses"] = E1 / K.M_Pl_red_GeV
out["B_equals_1_at_V14_in_nonreduced_Planck_masses"] = E1 / K.m_P_GeV
out["B_equals_1_V_over_mP4_nonreduced"] = 3.0 / 8.0
# de Sitter radius of the nucleated universe a0 = sqrt(3 M^2 / V) (hbar=c=1), in Planck lengths
for tag, E in [("at_B_eq_1", E1), ("at_V14_eq_Mred", K.M_Pl_red_GeV)]:
    H = math.sqrt(E**4 / (3 * K.M_Pl_red_GeV**2))        # GeV
    a0_lP = (1.0 / H) * K.m_P_GeV                         # in units of l_P = 1/m_P
    out["nucleation_radius_in_Planck_lengths_" + tag] = a0_lP
# de Sitter entropy check: S_dS = pi a0^2 / l_P^2 = 24 pi^2 M^4/V  (so |B| = S_dS)
H = math.sqrt(K.M_Pl_red_GeV**4 / (3 * K.M_Pl_red_GeV**2))
out["check_B_equals_dS_entropy_at_V_eq_Mred4"] = math.pi * (K.m_P_GeV / H) ** 2 / (24 * math.pi**2)

# exact cross-check at today's dark-energy density: B must equal the de Sitter entropy pi R_dS^2 / l_P^2
R_dS = K.c / (K.H0 * math.sqrt(K.Omega_L))
S_dS = math.pi * R_dS**2 / K.l_P**2
rho_L_GeV4 = K.Omega_L * K.rho_c * K.c**2 / K.GeV * (K.hbar * K.c / K.GeV) ** 3     # energy density in GeV^4
out["dark_energy_scale_V14_GeV"] = rho_L_GeV4 ** 0.25
out["B_at_todays_dark_energy"] = 24 * math.pi**2 * K.M_Pl_red_GeV**4 / rho_L_GeV4
out["de_Sitter_entropy_pi_R2_over_lP2"] = S_dS
out["ratio_B_over_S_dS"] = out["B_at_todays_dark_energy"] / S_dS
# observational ceiling on the inflation scale (tensor bound, from memory: V^(1/4) < about 1.6e16 GeV)
out["log10_P_tunnelling_at_1.6e16_GeV"] = float(-exponent(1.6e16) / mp.log(10))

json.dump(out, open("n1_vilenkin.json", "w"), indent=1)
print(json.dumps(out, indent=1))
