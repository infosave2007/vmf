"""N5: Bekenstein bound numbers. N6: 9.2e52 kg, R_H and other identifiable numbers."""
import json, math
import common as K

ln2 = math.log(2)
out = {"inputs": K.summary()}

def bek(R, E):
    """S/k_B <= 2 pi R E / (hbar c)."""
    return 2 * math.pi * R * E / (K.hbar * K.c)

B = {}
E_p = K.m_p * K.c**2
radii = {"charge radius 0.8414 fm (CODATA 2018)": 0.8414e-15,
         "charge radius 0.84075 fm (CODATA 2022)": 0.84075e-15,
         "older 0.877 fm": 0.877e-15, "1 fm": 1e-15,
         "reduced Compton wavelength 0.2103 fm": K.hbar / (K.m_p * K.c)}
B["proton"] = {k: {"S_over_kB": bek(R, E_p), "bits": bek(R, E_p) / ln2} for k, R in radii.items()}
B["proton_claimed"] = {"S_over_kB": 25.1, "bits": 36}
# holographic bound for the same sphere, for comparison
R = 0.8414e-15
B["proton_holographic_A_over_4_kB"] = math.pi * R**2 / K.l_P**2
# Planck cell
B["planck_cell"] = {
    "holographic A/4 for sphere of radius l_P: S/kB": math.pi, "bits": math.pi / ln2,
    "Bekenstein with R = l_P, E = m_P c^2: S/kB": bek(K.l_P, K.m_P * K.c**2),
    "Bekenstein with R = l_P, E = m_P c^2 / 2 (black hole of radius l_P): S/kB": bek(K.l_P, K.m_P * K.c**2 / 2),
    "holographic for sphere of diameter l_P: S/kB": math.pi / 4,
    "holographic for cube face l_P^2: S/kB": 0.25}
B["planck_cell_claimed"] = {"S_over_kB": math.pi, "bits": 4.5}
# universe
S_univ = 3.1e104
B["universe_entropy_used_kB"] = S_univ
B["deficit_vs_proton_25.1"] = S_univ / bek(0.8414e-15, E_p)
B["deficit_vs_planck_cell_pi"] = S_univ / math.pi
B["deficit_in_bits_vs_36_bits"] = (S_univ / ln2) / (bek(0.8414e-15, E_p) / ln2)
# other entropy inventories (Egan and Lineweaver 2010 values quoted from the fetched abstract / from memory)
B["other_inventories_kB"] = {"SMBH (Egan-Lineweaver)": 3.1e104, "CMB photons (from memory)": 5.5e89,
                             "cosmic event horizon (Egan-Lineweaver)": 2.6e122}
# own estimate of the CMB photon entropy inside the particle horizon: s = (4/3) a T^3
a_rad = 4 * 5.670374419e-8 / K.c
s_cmb = 4.0 / 3.0 * a_rad * K.T_cmb**3 / K.kB       # per m^3 in units of kB
V_obs = 4 / 3 * math.pi * (46.133 * K.Gly) ** 3
B["CMB_entropy_inside_particle_horizon_kB_own"] = s_cmb * V_obs
# Bekenstein bound for the whole Hubble sphere content, and the Gibbons-Hawking entropy
E_H = K.rho_c * K.c**2 * 4 / 3 * math.pi * K.R_H**3
B["Bekenstein_bound_Hubble_sphere_with_critical_energy_kB"] = bek(K.R_H, E_H)
B["Hubble_sphere_area_over_4_kB"] = math.pi * K.R_H**2 / K.l_P**2
out["N5"] = B

N6 = {}
N6["R_H_m"] = K.R_H
N6["R_H_Gly"] = K.R_H / K.Gly
N6["c^3/(2GH0)_kg"] = K.c**3 / (2 * K.G * K.H0)
N6["rho_c*V_Hubble_kg"] = K.rho_c * 4 / 3 * math.pi * K.R_H**3
N6["Schwarzschild_radius_of_9.2e52_kg_m"] = 2 * K.G * 9.2e52 / K.c**2
N6["Schwarzschild_radius_of_9.2e52_kg_Gly"] = 2 * K.G * 9.2e52 / K.c**2 / K.Gly
N6["9.2e52_kg_in_proton_masses"] = 9.2e52 / K.m_p
N6["9.2e52_kg_in_solar_masses"] = 9.2e52 / K.M_sun
V_obs = 4 / 3 * math.pi * (46.133 * K.Gly) ** 3
N6["matter_mass_inside_particle_horizon_kg"] = K.Omega_m * K.rho_c * V_obs
N6["baryon_mass_inside_particle_horizon_kg (Omega_b = 0.0493)"] = 0.0493 * K.rho_c * V_obs
N6["matter_mass_inside_Hubble_sphere_kg"] = K.Omega_m * N6["rho_c*V_Hubble_kg"]
N6["critical_mass_inside_particle_horizon_kg"] = K.rho_c * V_obs
N6["proton_Schwarzschild_radius_m"] = 2 * K.G * K.m_p / K.c**2
N6["Planck_mass_Schwarzschild_radius_m"] = 2 * K.G * K.m_P / K.c**2
N6["reduced_Planck_mass_GeV"] = K.M_Pl_red_GeV
N6["nonreduced_Planck_mass_GeV"] = K.m_P_GeV
N6["age_13.8_Gyr_s"] = K.AGE
N6["particle_horizon_diameter_Gly"] = 2 * 46.133
N6["rho_c_kg_m3"] = K.rho_c
N6["rho_c_protons_per_m3"] = K.rho_c / K.m_p
out["N6"] = N6
json.dump(out, open("n5_n6_bounds_and_misc.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "inputs"}, indent=1))
