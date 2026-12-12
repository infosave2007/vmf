"""N2: dark energy inside a horizon vs brains and starlight; what stopping the expansion needs."""
import json, math
import numpy as np
from scipy.integrate import solve_ivp, quad
import common as K

out = {"inputs": K.summary()}
J = {}
u_L = K.Omega_L * K.rho_c * K.c**2            # J/m^3
J["dark_energy_density_J_m3"] = u_L
J["dark_energy_density_kg_m3"] = K.Omega_L * K.rho_c


def sphere(R):
    return 4.0 / 3.0 * math.pi * R**3


radii = {"Hubble radius c/H0": K.R_H, "event horizon 16.68 Gly": 16.679 * K.Gly,
         "particle horizon 46.13 Gly": 46.133 * K.Gly}
E_DE = {k: u_L * sphere(R) for k, R in radii.items()}
J["dark_energy_inside_J"] = E_DE
# which input set gives exactly 5.69e69 J?
alt = {}
for H0k, OL in [(67.4, 0.685), (67.4, 0.6847), (67.66, 0.6889), (67.7, 0.69), (70.0, 0.7), (67.4, 0.69)]:
    H0 = H0k * 1e3 / K.Mpc
    rc = 3 * H0**2 / (8 * math.pi * K.G)
    alt[f"H0={H0k}, Omega_L={OL}"] = OL * rc * K.c**2 * sphere(K.c / H0)
J["Hubble_sphere_dark_energy_for_other_inputs_J"] = alt
# closed form: E = Omega_L c^5 / (2 G H0)
J["closed_form_Omega_L_c5_over_2GH0_J"] = K.Omega_L * K.c**5 / (2 * K.G * K.H0)

E_brain = 8e9 * 20.0 * K.AGE
E_star = 2e22 * K.L_sun * K.AGE
J["brains_8e9_x_20W_x_13.8Gyr_J"] = E_brain
J["stars_2e22_x_Lsun_x_13.8Gyr_J"] = E_star
J["fractions_vs_claimed_5.69e69"] = {"brains": E_brain / 5.69e69, "stars": E_star / 5.69e69,
                                     "stars_percent": 100 * E_star / 5.69e69}
J["fractions_vs_recomputed"] = {k: {"brains": E_brain / v, "stars_percent": 100 * E_star / v} for k, v in E_DE.items()}
# realistic variants
J["brains_realistic_3e5yr_J"] = 8e9 * 20.0 * 3e5 * K.yr
J["brains_cumulative_1.1e11_people_x_50yr_J"] = 1.1e11 * 20.0 * 50 * K.yr
# consistency of the star count with observed luminosity density
Mpc3 = K.Mpc**3
J["implied_luminosity_density_Lsun_per_Mpc3"] = {
    "2e22 stars spread over Hubble sphere": 2e22 / (sphere(K.R_H) / Mpc3),
    "2e22 stars spread over observable universe": 2e22 / (sphere(46.133 * K.Gly) / Mpc3),
    "observed bolometric today (from memory, order of magnitude)": 3e8}
# energy density of all starlight ever emitted, from the extragalactic background light (from memory ~ 100 nW/m^2/sr total)
u_ebl = 4 * math.pi * 100e-9 / K.c
J["EBL_energy_density_J_m3_from_memory_100nW_m2_sr"] = u_ebl
J["EBL_over_dark_energy_density"] = u_ebl / u_L
J["CMB_energy_density_J_m3"] = 4 * 5.670374419e-8 / K.c * K.T_cmb**4
J["CMB_over_dark_energy_density"] = J["CMB_energy_density_J_m3"] / u_L
out["energies"] = J

# ---------- what the acceleration equation needs ----------
P = {}
q0 = 0.5 * K.Omega_m + K.Omega_r - K.Omega_L
P["deceleration_parameter_q0"] = q0
P["rho_plus_3p_today_in_units_of_rho_c"] = K.Omega_m + 2 * K.Omega_r - 2 * K.Omega_L
# extra pressureless matter needed to make acceleration zero today: Omega_extra = 2 Omega_L - Omega_m - 2 Omega_r
Ox = 2 * K.Omega_L - K.Omega_m - 2 * K.Omega_r
P["extra_dust_to_cancel_acceleration_today_in_rho_c"] = Ox
P["that_extra_dust_inside_Hubble_sphere_kg"] = Ox * K.rho_c * sphere(K.R_H)
P["that_extra_dust_inside_Hubble_sphere_J"] = Ox * K.rho_c * sphere(K.R_H) * K.c**2
P["ratio_to_brain_energy"] = P["that_extra_dust_inside_Hubble_sphere_J"] / E_brain
# effect of converting rest mass into radiation: rho + 3p changes from rho to 2 rho for that part
dOm_star = E_star / (K.rho_c * K.c**2 * sphere(K.R_H))
P["starlight_claim_as_fraction_of_critical_energy_in_Hubble_sphere"] = dOm_star
P["change_of_rho_plus_3p_if_that_mass_became_radiation_in_rho_c"] = dOm_star   # +1x of converted part
P["brain_energy_as_fraction_of_critical_energy_in_Hubble_sphere"] = E_brain / (K.rho_c * K.c**2 * sphere(K.R_H))


def evolve(Om, Ok, w0=-1.0, wa=0.0, tmax_Gyr=3e5):
    """Integrate the Friedmann + acceleration equations forward from today. Returns turnaround info."""
    Or = 0.0
    Ode = 1.0 - Om - Ok
    def rho_de(a):
        return Ode * a ** (-3 * (1 + w0 + wa)) * math.exp(-3 * wa * (1 - a))
    def w(a):
        return w0 + wa * (1 - a)
    def rhs(t, y):          # t in units of 1/H0 ; y = (a, adot)
        a, ad = y
        add = -0.5 * a * (Om / a**3 + (1 + 3 * w(a)) * rho_de(a))
        return [ad, add]
    def ev_turn(t, y):
        return y[1]
    ev_turn.terminal = True
    ev_turn.direction = -1
    def ev_big(t, y):
        return y[0] - 1e6
    ev_big.terminal = True
    tH = 1.0 / K.H0 / K.Gyr
    sol = solve_ivp(rhs, [0, tmax_Gyr / tH], [1.0, 1.0], events=[ev_turn, ev_big], rtol=1e-10, atol=1e-12,
                    method="DOP853")
    res = {"Omega_m": Om, "Omega_K": Ok, "w0": w0, "wa": wa}
    if sol.t_events[0].size:
        res["turnaround_in_Gyr_from_now"] = sol.t_events[0][0] * tH
        res["a_at_turnaround"] = sol.y_events[0][0][0]
    elif sol.t_events[1].size:
        res["turnaround_in_Gyr_from_now"] = None
        res["note"] = "a reached 1e6 at t = %.1f Gyr, expansion never stops" % (sol.t_events[1][0] * tH)
    else:
        res["turnaround_in_Gyr_from_now"] = None
        res["note"] = "no turnaround within %.0f Gyr; a_end = %.3g" % (tmax_Gyr, sol.y[0][-1])
    return res


runs = {
    "flat LCDM": evolve(0.315, 0.0),
    "closed LCDM, Omega_K=-0.002, constant Lambda": evolve(0.315, -0.002),
    "closed LCDM, Omega_K=-0.05, constant Lambda": evolve(0.315, -0.05),
    "closed, Omega_K=-0.002, CPL w0=-0.752 wa=-0.86 (repo R3)": evolve(0.319, -0.002, -0.752, -0.86),
    "flat, CPL w0=-0.752 wa=-0.86 (repo R2)": evolve(0.319, 0.0, -0.752, -0.86),
    "closed dust only, Omega_m=1.002 Omega_K=-0.002": evolve(1.002, -0.002),
}
P["forward_integrations"] = runs
P["repo_R3_turnaround_Gyr"] = 81178.12782583038
P["analytic_a_max_dust_plus_curvature_Om_over_absOk"] = 0.319 / 0.002
# CPL extrapolation: equation of state at the repo's turnaround
P["CPL_w_at_a=3"] = -0.752 - 0.86 * (1 - 3)
P["CPL_w_at_a=159.5"] = -0.752 - 0.86 * (1 - 159.5)
# constant Lambda: recollapse criterion for dust + Lambda (Felten and Isaacman 1986, from memory):
#   Omega_m <= 1 : recollapse only if Omega_L < 0
#   Omega_m >  1 : recollapse if Omega_L < 4 Om cos^3( arccos(1/Om - 1)/3 + 4 pi/3 )
def OL_crit(Om):
    if Om <= 1:
        return 0.0
    return 4 * Om * math.cos(math.acos(1 / Om - 1) / 3 + 4 * math.pi / 3) ** 3
def recollapses_numeric(Om, OL):
    Ok = 1 - Om - OL
    a = np.geomspace(1, 1e4, 400001)
    return bool(np.min(Om / a**3 + Ok / a**2 + OL) < 0)
P["constant_Lambda_recollapse_critical_Omega_L"] = {
    "Omega_m=0.315": OL_crit(0.315), "Omega_m=1.5": OL_crit(1.5), "Omega_m=2": OL_crit(2.0), "Omega_m=5": OL_crit(5.0)}
P["numeric_check_of_criterion"] = {
    "Om=0.315, OL=+1e-4": recollapses_numeric(0.315, 1e-4),
    "Om=0.315, OL=-1e-3": recollapses_numeric(0.315, -1e-3),
    "Om=2, OL=0.9*crit": recollapses_numeric(2.0, 0.9 * OL_crit(2.0)),
    "Om=2, OL=1.1*crit": recollapses_numeric(2.0, 1.1 * OL_crit(2.0)),
    "Om=0.315, OL=0.687 (Omega_K=-0.002)": recollapses_numeric(0.315, 0.687)}
# flat universe, Om = 0.315, if the vacuum energy were negative with the same magnitude: H = 0 at a^3 = Om/|OL|
P["flat_negative_Lambda_same_magnitude_turnaround_a"] = (0.315 / 0.685) ** (1 / 3)
P["note_negative_Lambda"] = "a < 1: such a universe would already have turned around; shown only to illustrate the sign that is needed"
# negative cosmological constant alternative: flat, Om = 0.315, but vacuum energy flips sign later: H=0 when Om a^-3 = |OL|
out["physics"] = P
json.dump(out, open("n2_energy.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "inputs"}, indent=1))
