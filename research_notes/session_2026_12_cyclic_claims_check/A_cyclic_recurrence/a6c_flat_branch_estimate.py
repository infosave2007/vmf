"""A6 (argument, hypothetical): what a net Delta N would be IF the repo's flat cuscuton bounce
H^2 = rho (1 - rho/rho_c)/(3 M^2)  (RING_OF_UNIVERSES_RU.md line 12) were supplemented by a NEW
ekpyrotic scalar field with eps_minus >> 1 and reheating, as in the published cyclic model.
This sector does not exist in the repo.  The numbers below only show the size of the effect.
Inputs: T_max = 290 ... 310 MeV and 1/H_max = 14.7 microseconds (RING_OF_UNIVERSES_RU.md lines 22, 49),
T_CMB = 2.7255 K, H0 = 67.4 km/s/Mpc (README of the session).  g_s values are standard-model counts (from memory).
"""
import json, math
kB_eV = 8.617333262e-5
T0_eV = 2.7255 * kB_eV
H0 = 67.4e3 / 3.0856775814913673e22
Hmax = 1.0 / 14.7e-6
gs_now = 3.909          # photons + neutrinos after e+e- annihilation (from memory)
gs_300MeV = 61.75       # ideal quark-gluon plasma with u, d, s + leptons + photons (from memory)
out = {"ln(H_max/H0)": math.log(Hmax / H0)}
rows = []
for T in (290e6, 310e6):
    for eps in (50.0, 5000.0):
        N_exp_today = math.log(T / T0_eV) + math.log(gs_300MeV / gs_now) / 3.0   # entropy conservation, bounce to today
        N_contr = math.log(Hmax / H0) / eps                                      # |H| ~ a^(-eps) during slow contraction
        rows.append({"T_max_MeV": T / 1e6, "eps_minus": eps, "N_exp_bounce_to_today": N_exp_today,
                     "N_contr": N_contr, "Delta_N_without_dark_energy_phase": N_exp_today - N_contr,
                     "gamma = exp(-3 Delta_N)": math.exp(-3 * (N_exp_today - N_contr))})
out["rows"] = rows
out["status"] = ("hypothetical: needs a scalar field with a steep negative potential, a reheating channel and a bounce "
                 "that stays stable with that field; none of these is in the repo. With a conserved barotropic fluid only, "
                 "H^2 is a function of a alone and Delta N = 0.")
json.dump(out, open("a6c_flat_branch_estimate.json", "w"), indent=1)
print(json.dumps(out, indent=1))
