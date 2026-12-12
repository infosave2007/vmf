"""Verifier, A2 + A5.  Independent routes.
A2a: Monte Carlo with discrete comoving objects (not the density formula): the fraction of old objects that is still
     inside a sphere of FIXED physical radius after the scale factor grew by exp(dN) is compared with exp(-3 dN).
A2b: 'entropy in one Hubble volume at fixed H' in a universe whose LOCAL state is periodic: the recurrence is an identity
     (the fixed point is reached at once), and the same identity holds in a closed Tolman universe with gamma = 1/(1+delta).
A2c: memory horizons of the fibre loop (repo grid 0.8825 ... 0.9995) versus gamma = exp(-3 dN).
A5:  particle-horizon radius and volume from my own integration of the comoving distance with the parameters printed
     in arXiv 0909.3983 (h = 0.705, omega_m = 0.136, flat), compared with Eq. (5) there (3.65e80 m^3), and the ratio to a
     Hubble volume.  Census sum from Table 1 as read by me from the fetched PDF text.
"""
import json, math
import numpy as np
from scipy.integrate import quad

out = {}
rng = np.random.default_rng(20261212)

# ---------- A2a ----------
mc = []
Npts = 4_000_000
for dN in (0.25, 0.5, 1.0):
    # comoving points uniform in a ball of radius 1; observer at the centre; physical sphere radius R (fixed).
    # before: a = 1, sphere holds the points with r < R0 ; after: a = e^dN, same physical R0 -> comoving R0 e^-dN
    r = rng.random(Npts) ** (1.0 / 3.0)
    R0 = 0.9
    n_before = int(np.count_nonzero(r < R0))
    n_after = int(np.count_nonzero(r * math.exp(dN) < R0))
    frac = n_after / n_before
    mc.append({"dN": dN, "objects_before": n_before, "objects_still_inside": n_after, "fraction": frac,
               "exp(-3dN)": math.exp(-3 * dN), "rel_diff": frac / math.exp(-3 * dN) - 1,
               "one_sigma_stat": 1 / math.sqrt(n_after)})
out["A2a_discrete_objects_MC"] = mc

# ---------- A2b ----------
# local state periodic: S_obs,n is the same number X each cycle.  Old share = gamma X, new share = (1-gamma) X.
ident = []
for dN in (1, 5, 60, 67.6, 70):
    g = math.exp(-3 * dN)
    ident.append({"dN": dN, "gamma": g, "new_entropy_share_1-gamma": 1 - g,
                  "old_entropy_k_if_X=3.1e104": 3.1e104 * g,
                  "old_diffuse_entropy_k (photons+neutrinos 1.06e90)": 1.056e90 * g,
                  "expected_old_SMBH_count_if_1e11_per_volume (1e11 is from memory)": 1e11 * g})
out["A2b_identity_rows"] = ident
out["A2b_note"] = ("With periodic local state S_obs is constant from the first cycle: the recurrence does not describe an "
                   "approach to S*, it splits a constant into an old and a new part. dS_cycle = (1-gamma) S* is then a "
                   "definition, not a prediction.")
# closed Tolman universe, radiation, entropy grows by (1+delta) per lap: at the same H (same density) in the
# radiation era the comoving-volume scale a^3 ~ S_total, so the old share in a fixed physical volume is 1/(1+delta)
tol = []
for delta in (6e-3, 1.0, 7.8e14):
    tol.append({"delta": delta, "gamma_eff = 1/(1+delta)": 1 / (1 + delta),
                "effective_dN_at_fixed_H = ln(1+delta)/3": math.log1p(delta) / 3})
out["A2b_Tolman_closed_same_bookkeeping"] = tol

# ---------- A2c ----------
mem = {}
for g in (0.8825, 0.9995):
    mem[f"fibre gamma={g}"] = {"1/(1-gamma)": 1 / (1 - g), "-1/ln(gamma)": -1 / math.log(g)}
for dN in (1, 5, 60, 67.6, 70):
    mem[f"cyclic dN={dN}"] = {"gamma": math.exp(-3 * dN), "-1/ln(gamma) = 1/(3 dN) cycles": 1 / (3 * dN),
                             "1/(1-gamma)": 1 / (1 - math.exp(-3 * dN))}
out["A2c_memory_horizons"] = mem

# ---------- A5 ----------
c = 299792458.0
Mpc = 3.0856775814913673e22
h, om_m = 0.705, 0.136
Om = om_m / h ** 2
T0 = 2.725
# radiation: photons + 3 massless neutrino species (standard formula)
om_gamma = 2.469e-5 * (T0 / 2.725) ** 4
om_r = om_gamma * (1 + 0.2271 * 3.04)
Or = om_r / h ** 2
OL = 1 - Om - Or
E = lambda a: math.sqrt(Or / a ** 4 + Om / a ** 3 + OL)
# comoving particle horizon: (c/H0) int_0^1 da / (a^2 E(a))
I, err = quad(lambda a: 1 / (a * a * E(a)), 0, 1, epsabs=1e-13, epsrel=1e-13, limit=400)
DH = c / (100e3 * h / Mpc)
R = DH * I
V = 4 * math.pi / 3 * R ** 3
Gly = 9.4607304725808e24
VH = 4 * math.pi / 3 * DH ** 3
a5 = {"Omega_m": Om, "Omega_r": Or, "Omega_L": OL, "integral": I, "Hubble_radius_m": DH,
      "R_particle_horizon_m": R, "R_particle_horizon_Glyr": R / Gly, "V_obs_m3": V,
      "paper_Eq5_V_obs_m3": 3.65e80, "rel_diff_to_paper": V / 3.65e80 - 1,
      "V_obs_over_V_Hubble": V / VH, "paper_V_obs_over_my_V_Hubble": 3.65e80 / VH}
s_smbh = 8.4e23
a5["S_in_one_Hubble_volume_k (s_SMBH = 8.4e23 k/m^3, h=0.705)"] = s_smbh * VH
DH2 = c / (100e3 * 0.674 / Mpc)
VH2 = 4 * math.pi / 3 * DH2 ** 3
a5["S_in_one_Hubble_volume_k (h=0.674)"] = s_smbh * VH2
a5["ratio_3.1e104_over_Hubble_volume_entropy"] = [3.1e104 / (s_smbh * VH), 3.1e104 / (s_smbh * VH2)]
table1 = {"SMBH": 3.1e104, "stellar_BH_2.5-15": 5.9e97, "photons": 5.40e89, "relic_neutrinos": 5.16e89,
          "WIMP_dark_matter": 2e88, "relic_gravitons": 6.2e87, "ISM_IGM": 7.1e81, "stars": 9.5e80}
tot = math.fsum(table1.values())
a5["Table1_sum_k"] = tot
a5["black_hole_fraction"] = (table1["SMBH"] + table1["stellar_BH_2.5-15"]) / tot
a5["one_minus_SMBH_fraction"] = 1 - table1["SMBH"] / tot
a5["non_black_hole_part_k"] = math.fsum(v for k, v in table1.items() if "BH" not in k)
a5["density_check_s*V (8.4e23 * 3.65e80)"] = 8.4e23 * 3.65e80
out["A5"] = a5
json.dump(out, open("v2_dilution_census.json", "w"), indent=1)
print(json.dumps(out, indent=1))
