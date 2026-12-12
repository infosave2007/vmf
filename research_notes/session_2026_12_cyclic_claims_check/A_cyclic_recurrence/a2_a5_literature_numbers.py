"""A2/A4/A5: arithmetic on numbers read from the fetched papers (lit/, untrusted data, read by eye).
Sources of the inputs:
  [EL]  arXiv 0909.3983 (entropy census): abstract, Eq. (5), Table 1, Table 2, Eqs. (36)-(37)
  [IS19] arXiv 1904.08022: Sec. 3.1, Sec. 3.2
  [IS21] arXiv 2108.07101: text around Eq. (1) and Eq. (5)
No fitting.
"""
import json
from mpmath import mp, mpf, exp, log, pi, nstr

mp.dps = 120
out = {}

# ---------- A5: entropy census ----------
EL = {"SMBH": mpf("3.1e104"), "stellar_BH_2.5-15": mpf("5.9e97"), "photons": mpf("5.40e89"),
      "relic_neutrinos": mpf("5.16e89"), "WIMP_dark_matter": mpf("2e88"), "relic_gravitons": mpf("6.2e87"),
      "ISM_IGM": mpf("7.1e81"), "stars": mpf("9.5e80")}
tot = sum(EL.values())
out["A5_census_Table1_k"] = {k: nstr(v, 4) for k, v in EL.items()}
out["A5_total_recomputed_k"] = nstr(tot, 6)
out["A5_SMBH_fraction_of_total"] = nstr(EL["SMBH"] / tot, 12)
out["A5_non_BH_part_k"] = nstr(tot - EL["SMBH"] - EL["stellar_BH_2.5-15"], 4)
out["A5_quoted_total"] = "3.1 (+3.0, -1.7) e104 k ; cosmic event horizon 2.6e122 k is NOT included (scheme 1)"

# volume used by [EL]: observable universe = sphere of the particle horizon, V_obs = 3.65e80 m^3 (Eq. 5)
V_obs = mpf("3.65e80")
R_obs = (3 * V_obs / (4 * pi)) ** (mpf(1) / 3)
c = mpf("299792458")
Mpc = mpf("3.0856775814913673e22")
res = {}
for h in ["0.705", "0.674"]:
    RH = c / (mpf(h) * 100e3 / Mpc)
    ratio = (R_obs / RH) ** 3
    res[h] = {"Hubble_radius_m": nstr(RH, 5), "R_particle_horizon_m": nstr(R_obs, 5),
              "V_obs_over_V_Hubble": nstr(ratio, 5),
              "entropy_in_one_Hubble_volume_k": nstr(mpf("3.1e104") / ratio, 3)}
out["A5_Hubble_volume_vs_observable_universe"] = res
out["A5_inside_event_horizon_Table2_k"] = "1.2 (+1.1, -0.7) e103 (SMBH inside the cosmic event horizon)"

# ---------- A2/A4: e-folds per cycle in the published model ----------
# [IS19] Sec 3.1: expansion exp(10) * f ~ exp(70); contraction factor exp(120/eps_minus), eps_minus = 50 (example M = 0.1)
N_exp_19 = mpf(70)
N_con_19 = mpf(120) / 50
# [IS21]: exp(N_DE + 60) per cycle, contraction O(1) ('a factor of two or so'); Eq. (5): L < 0.004 cm for H0^-1 ~ 1e28 cm
N_from_eq5 = log(mpf("1e28") / mpf("0.004"))
cases = {"IS19: 70 - 120/50": N_exp_19 - N_con_19,
         "IS21: 60 + N_DE with N_DE = 10, contraction neglected": mpf(70),
         "IS21 Eq.(5) inverted: ln(1e28 cm / 0.004 cm)": N_from_eq5,
         "IS21 with contraction by factor 2": mpf(70) - log(2),
         "external text table row": mpf(60)}
rows = {}
N_SMBH = mpf("1e11")        # order of the number of large galaxies in the observable universe (from memory, order only)
for k, dN in cases.items():
    g = exp(-3 * dN)
    rows[k] = {"dN": nstr(dN, 6), "gamma": nstr(g, 4), "regions": nstr(1 / g, 4),
               "old_entropy_left_in_one_volume_if_dS=3.1e104_k": nstr(g * mpf("3.1e104"), 3),
               "expected_number_of_old_SMBH_in_the_volume (N ~ 1e11)": nstr(g * N_SMBH, 3),
               "memory_time_in_cycles = 1/(3 dN)": nstr(1 / (3 * dN), 4)}
out["A2_published_e_folds"] = rows
out["A2_IS19_baseball_check_cm"] = {"1e-25 cm * exp(60)": nstr(mpf("1e-25") * exp(60), 4),
                                    "volume_ratio (1e28/0.004)^3": nstr((mpf("1e28") / mpf("0.004")) ** 3, 4),
                                    "exp(210)": nstr(exp(210), 4)}

# ---------- A2: specificity of the map ----------
# fibre page: S_t = F(gamma S_{t-1} + u_t), gamma grid 0.8825 ... 0.9995 (repo: atom_on_thread.py line 80)
spec = {}
for name, g in [("fibre gamma_min 0.8825", mpf("0.8825")), ("fibre gamma_max 0.9995", mpf("0.9995")),
                ("cyclic dN = 1", exp(-3)), ("cyclic dN = 60", exp(-180)), ("cyclic dN = 70", exp(-210))]:
    spec[name] = {"gamma": nstr(g, 5), "memory_horizon_steps = -1/ln(gamma)": nstr(-1 / log(g), 5),
                  "fraction_of_state_from_previous_steps = gamma": nstr(g, 5)}
out["A2_memory_comparison"] = spec

# comoving bookkeeping (scheme 1 of [EL]): entropy in a FIXED COMOVING volume that equals one Hubble volume at cycle 0
# S_com(n) = dS * sum_{j=0..n} exp(3 dN j)  -> grows geometrically; second law holds, nothing is erased
com = {}
for dN in [1, 5, 60]:
    q = exp(3 * mpf(dN))
    com[str(dN)] = {"S_com(n)/dS for n=0..3": [nstr(sum(q ** j for j in range(n + 1)), 6) for n in range(4)]}
out["A2_comoving_bookkeeping"] = com
json.dump(out, open("a2_a5_literature_numbers.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
