"""N4: closed dust Friedmann interior cut at chi_0 and glued to Schwarzschild (Oppenheimer-Snyder type)."""
import json, math
import sympy as sp
import mpmath as mp
import common as K

mp.mp.dps = 60
out = {}

# ---------------- symbolic part (units c = G = 1 inside sympy) ----------------
eta, chi, am, chi0 = sp.symbols("eta chi a_max chi_0", positive=True)
a = am / 2 * (1 - sp.cos(eta))                 # scale factor, conformal-time parametrisation
t = am / 2 * (eta - sp.sin(eta))               # cosmic time
adot = sp.simplify(sp.diff(a, eta) / sp.diff(t, eta))
# Friedmann equation for k = +1 dust: adot^2 + 1 = a_max / a   (i.e. 8 pi rho a^3 / 3 = a_max)
fried = sp.simplify(adot**2 + 1 - am / a)
R = a * sp.sin(chi)                            # areal radius
# Misner-Sharp mass: m = (R/2) (1 - g^{ab} dR_a dR_b) = (R/2) (1 + Rdot^2 - (dR/dchi)^2 / a^2)
m_MS = sp.simplify(R / 2 * (1 + (adot * sp.sin(chi))**2 - (a * sp.cos(chi))**2 / a**2))
m_target = am / 2 * sp.sin(chi)**3
ms_check = sp.simplify(m_MS - m_target)
# proper (bare) mass of the dust inside chi_0: integral of rho over proper volume, rho = 3 a_max / (8 pi a^3)
rho = 3 * am / (8 * sp.pi * a**3)
x = sp.symbols("x", positive=True)
M_proper = sp.simplify(sp.integrate(rho * 4 * sp.pi * a**3 * sp.sin(x)**2, (x, 0, chi0)))
# time-symmetric slice (eta = pi): continuity of dR/dl across the junction.
# interior: dR/dl = cos(chi_0); exterior Schwarzschild slice: dR/dl = +- sqrt(1 - 2M/R0)
R0 = am * sp.sin(chi0)
Mext = am / 2 * sp.sin(chi0)**3
slope_check = sp.simplify(sp.cos(chi0)**2 - (1 - 2 * Mext / R0))
# full-time check: junction is a radial geodesic of Schwarzschild with energy e = cos(chi_0):
# (dR/dtau)^2 = e^2 - 1 + 2M/R  must equal (adot sin chi_0)^2
geo_check = sp.simplify((adot * sp.sin(chi0))**2 - (sp.cos(chi0)**2 - 1 + 2 * Mext / (a * sp.sin(chi0))))
out["symbolic"] = {
    "friedmann_identity_residual": str(fried),
    "Misner_Sharp_mass": str(sp.simplify(m_MS)),
    "Misner_Sharp_minus_(a_max/2)sin^3": str(ms_check),
    "proper_mass_inside_chi0 (G=c=1)": str(M_proper),
    "slice_matching_residual cos^2 - (1 - 2M/R0)": str(slope_check),
    "geodesic_matching_residual": str(geo_check),
    "sign_of_dR_dl_at_junction": "cos(chi_0): positive for chi_0 < pi/2 (ordinary ball), negative for chi_0 > pi/2 (semi-closed)",
    "symmetry": "M_ext(chi_0) = M_ext(pi - chi_0) because sin is symmetric; maximum at chi_0 = pi/2 where R0 = r_s = a_max",
    "minimal_sphere_on_time_symmetric_slice": "for chi_0 > pi/2 the areal radius keeps decreasing outside the junction down to R = r_s = a_max sin^3(chi_0), then grows: the throat is r_s, not R0",
}

# ---------------- numbers ----------------
c, G = mp.mpf(K.c), mp.mpf(K.G)
num = {}
M_quoted = mp.mpf("9.2e52")
a_from_M = 2 * G * M_quoted / c**2
M_from_H0 = c**3 / (2 * G * mp.mpf(K.H0))
num["a_max_if_prefactor_mass_is_9.2e52_kg_m"] = float(a_from_M)
num["a_max_in_Gly"] = float(a_from_M / K.Gly)
num["R_H_for_H0_67.4_m"] = K.R_H
num["c^3/(2 G H0)_for_H0_67.4_kg"] = float(M_from_H0)
num["H0_that_gives_exactly_9.2e52_kg_km_s_Mpc"] = float(c**3 / (2 * G * M_quoted) * K.Mpc / 1e3)
num["total_proper_mass_of_closed_universe_(3pi/2)M_kg"] = float(3 * mp.pi / 2 * M_quoted)
num["prefactor_mass_equals_critical_density_times_Hubble_volume_kg"] = float(
    K.rho_c * 4 / 3 * math.pi * K.R_H**3)

def case(name, Mext):
    Mext = mp.mpf(Mext)
    s3 = Mext / M_quoted
    delta = mp.asin(s3 ** (mp.mpf(1) / 3))
    R0 = a_from_M * mp.sin(delta)              # junction areal radius at maximum expansion
    rs = 2 * G * Mext / c**2                    # throat (bifurcation sphere) = gravitational radius
    d = {
        "M_ext_kg": float(Mext),
        "delta_rad": float(delta),
        "junction_radius_R0_m": float(R0),
        "throat_radius_r_s_m": float(rs),
        "r_s_over_Planck_length": float(rs / K.l_P),
        "R0_over_r_s = 1/sin^2(delta)": float(R0 / rs),
        "R0_over_c_s (light crossing of junction radius)": float(R0 / c),
        "throat_pinch_proper_time_pi_G_M_over_c3_s": float(mp.pi * G * Mext / c**3),
        "pinch_time_over_Planck_time": float(mp.pi * G * Mext / c**3 / K.t_P),
        "formal_Hawking_evaporation_time_s": float(5120 * mp.pi * G**2 * Mext**3 / (mp.mpf(K.hbar) * c**4)),
        "proper_mass_inside_ordinary_cut_chi0=delta_kg": float(
            3 * M_quoted / 2 * (delta - mp.sin(delta) * mp.cos(delta))),
        "proper_mass_inside_semi_closed_cut_chi0=pi-delta_kg": float(
            3 * M_quoted / 2 * ((mp.pi - delta) + mp.sin(delta) * mp.cos(delta))),
        # scale factor at which the junction crosses its own horizon: a sin(delta) = a_max sin^3(delta)
        "a_over_a_max_when_junction_crosses_horizon": float(mp.sin(delta) ** 2),
        # sanity: radius of a ball of dust at density rho(max expansion) that holds M_ext
        "radius_of_ball_with_M_ext_at_density_3c^2/(8 pi G a_max^2)_m": float(
            (Mext / (4 * mp.pi / 3 * 3 * c**2 / (8 * mp.pi * G * a_from_M**2))) ** (mp.mpf(1) / 3)),
    }
    return d

num["proton_mass_outside"] = case("proton", K.m_p)
num["planck_mass_outside"] = case("planck", K.m_P)
num["claimed"] = {"delta_proton": 2.6e-27, "R0_proton_m": 0.36, "R0_planck_m": 848e3,
                  "collapse": "nanoseconds to milliseconds"}
num["interior_time_from_max_expansion_to_crunch_Gyr = (pi/2) a_max/c"] = float(
    mp.pi / 2 * a_from_M / c / K.Gyr)
num["interior_full_lifetime_Gyr = pi a_max/c"] = float(mp.pi * a_from_M / c / K.Gyr)
# free-fall time of a 0.36 m ball holding one proton mass (Newtonian, equals the line above by construction)
R0p = num["proton_mass_outside"]["junction_radius_R0_m"]
num["free_fall_time_of_R0_ball_with_proton_mass_Gyr"] = float(
    math.pi / 2 * math.sqrt(R0p**3 / (2 * K.G * K.m_p)) / K.Gyr)
# which closed dust model has a_max = c/H0 today?  a_max = (c/H0) Om/(Om-1)^1.5
f = lambda Om: Om / (Om - 1) ** 1.5 - 1
Om_star = mp.findroot(f, 3.0)
num["closed_dust_Omega_m_for_which_a_max_equals_c/H0"] = float(Om_star)
num["a_max_over_R_H_for_closed_dust_Omega_m=1.002"] = 1.002 / 0.002**1.5

# ---------------- charged case (Markov-Frolov friedmon), from memory ----------------
Q = K.e_ch
M_ext_min = Q / math.sqrt(4 * math.pi * K.eps0 * K.G)        # extremal Reissner-Nordstrom: G M^2 = Q^2/(4 pi eps0)
num["charged_friedmon_from_memory"] = {
    "relation": "exterior Reissner-Nordstrom mass M >= |Q| / sqrt(4 pi eps0 G); the almost closed charged world tends to the extremal value",
    "M_for_Q=e_kg": M_ext_min,
    "M_over_Planck_mass = sqrt(alpha)": M_ext_min / K.m_P,
    "sqrt_alpha": math.sqrt(K.alpha),
    "M_over_proton_mass": M_ext_min / K.m_p,
    "M_c2_GeV": M_ext_min * K.c**2 / K.GeV,
    "extremal_horizon_radius_G M/c^2_m": K.G * M_ext_min / K.c**2,
    "that_radius_over_Planck_length": K.G * M_ext_min / K.c**2 / K.l_P,
}

# proper radial distance on the time-symmetric slice from the junction R0 down to the throat r_s:
# L = int_{r_s}^{R0} dR / sqrt(1 - r_s/R) = sqrt(R0 (R0 - r_s)) + r_s * atanh(sqrt(1 - r_s/R0))
def neck_length(R0, rs):
    R0, rs = mp.mpf(R0), mp.mpf(rs)
    return mp.sqrt(R0 * (R0 - rs)) + rs * mp.atanh(mp.sqrt(1 - rs / R0))
for key in ["proton_mass_outside", "planck_mass_outside"]:
    d = num[key]
    d["proper_distance_junction_to_throat_m"] = float(neck_length(d["junction_radius_R0_m"], d["throat_radius_r_s_m"]))
# illustration with a moderate angle (delta = 0.3): slope at the junction and location of the minimal sphere
dl = mp.mpf("0.3")
num["illustration_delta_0.3_in_units_of_a_max"] = {
    "R0": float(mp.sin(dl)), "r_s": float(mp.sin(dl) ** 3),
    "dR/dl_interior_side_at_chi0=pi-delta": float(mp.cos(mp.pi - dl)),
    "dR/dl_exterior_side_(minus_branch)": float(-mp.sqrt(1 - mp.sin(dl) ** 3 / mp.sin(dl))),
    "minimal_sphere_radius": float(mp.sin(dl) ** 3),
    "proper_distance_junction_to_throat": float(neck_length(mp.sin(dl), mp.sin(dl) ** 3))}

# variant with a_max = c/H0 for H0 = 67.4 and prefactor mass c^3/(2 G H0) (reproduces the quoted 848 km)
aH = mp.mpf(K.R_H); MH = M_from_H0
num["variant_a_max_equals_R_H_67.4"] = {
    "a_max_m": float(aH), "prefactor_mass_kg": float(MH),
    "delta_proton": float((mp.mpf(K.m_p) / MH) ** (mp.mpf(1) / 3)),
    "R0_proton_m": float(aH * (mp.mpf(K.m_p) / MH) ** (mp.mpf(1) / 3)),
    "delta_planck": float((mp.mpf(K.m_P) / MH) ** (mp.mpf(1) / 3)),
    "R0_planck_m": float(aH * (mp.mpf(K.m_P) / MH) ** (mp.mpf(1) / 3)),
    "R0_planck_over_c_s": float(aH * (mp.mpf(K.m_P) / MH) ** (mp.mpf(1) / 3) / c),
    "R0_proton_over_c_s": float(aH * (mp.mpf(K.m_p) / MH) ** (mp.mpf(1) / 3) / c)}
out["numbers"] = num
json.dump(out, open("n4_friedmon.json", "w"), indent=1)
print(json.dumps(out, indent=1))
