#!/usr/bin/env python3
"""Claim 3.2: own short recomputation of the three 'honest exclusions'.
Independent of repo code (only physical constants and the stated inputs)."""
import json, math

G = 6.6743e-11; c = 2.99792458e8; Msun = 1.98847e30; Mpc = 3.0856775814913673e22
mp = 1.67262192e-27; sigT = 6.6524587e-29; Gyr = 3.15576e16
out = {}

# ---------- (a) PBH braking / BHL feedback in a 1e14 Msun halo ----------
H0 = 72.148; h = H0 / 100; ombh2 = 0.0226; omch2 = 0.1341      # f27e c6=2pi point (ombh2/omch2 read from stored JSON below)
try:
    d = json.load(open("../../../verification/nvg_frontier27e_dim6_scale_and_s8_triprobe_audit_results.json"))
    p = d["part_a_dim6_scale"]["fixed_c6_models"]["c6_2pi_one_loop"]
    H0, ombh2, omch2 = p["H0"], p["ombh2"], p["omch2"]; h = H0 / 100
except Exception as e:
    out["warn"] = str(e)
Om = (ombh2 + omch2 + 0.0587 / 93.14) / h**2
fb = ombh2 / h**2 / Om; fc = omch2 / h**2 / Om
H0s = H0 * 1e3 / Mpc
rho_c0 = 3 * H0s**2 / (8 * math.pi * G)
z = 0.5
E2 = Om * (1 + z)**3 + 1 - Om
rho_cz = rho_c0 * E2; Hz = H0s * math.sqrt(E2)
Mh = 1e14 * Msun
rvir = (3 * Mh / (4 * math.pi * 200 * rho_cz))**(1 / 3)
vvir = math.sqrt(G * Mh / rvir)
Ebind = 0.6 * fb * G * Mh**2 / rvir
mpbh = 1.9369 * Msun; fpbh = 0.05; eps = 0.10; lam = 0.1
rho_gas = 200 * fb * rho_cz
mdot = 4 * math.pi * lam * (G * mpbh)**2 * rho_gas / vvir**3
Ledd = 4 * math.pi * G * mpbh * mp * c / sigT
L1 = min(eps * mdot * c**2, Ledd)
N = fpbh * fc * 1e14 / 1.9369
tdyn = 1 / (math.sqrt(200) * Hz)
ratio_tdyn = N * L1 * tdyn / Ebind
ratio_hubble = N * L1 * (1 / Hz) / Ebind                  # generous: whole Hubble time
ratio_edd_hubble = N * Ledd * (1 / Hz) / Ebind             # absurd upper bound: every PBH at Eddington for a Hubble time
# gravitational drag: Chandrasekhar rate at mean density vs H0, as in repo (lnLambda=15, v=200 km/s)
rho_dm0 = omch2 * rho_c0 / h**2
A_grav = 4 * math.pi * G**2 * mpbh * fpbh * rho_dm0 * 15 / (200e3)**3 / H0s
out["a_pbh_braking"] = {
    "inputs": {"H0": H0, "Omega_m": Om, "f_b": fb, "M_halo_Msun": 1e14, "z": z, "f_PBH": fpbh, "eps_fb": eps, "lambda_Bondi": lam},
    "v_vir_km_s": vvir / 1e3, "E_bind_gas_J": Ebind, "L_BHL_one_W": eps * mdot * c**2, "L_Edd_one_W": Ledd,
    "E_inj_over_E_bind_tdyn": ratio_tdyn, "E_inj_over_E_bind_Hubble_time": ratio_hubble,
    "E_inj_over_E_bind_all_at_Eddington_Hubble_time": ratio_edd_hubble,
    "deficit_vs_unity_tdyn": 1 / ratio_tdyn, "deficit_vs_1pct_window": 0.01 / ratio_tdyn, "deficit_vs_30pct_window": 0.30 / ratio_tdyn,
    "A_grav_drag": A_grav, "A_target_F19": 0.0647, "A_target_over_A_grav": 0.0647 / A_grav,
}

# ---------- (b) kinetic axiogenesis at f_a = 1.075e11 GeV ----------
fa = 1.075e11; ma = 52.95e-15; Tws = 131.7
eta = 6.12e-10                       # n_B / n_gamma
YB = eta / 7.04                      # n_B / s
rho_c_over_s0 = 3.6447e-9            # GeV h^2  (rho_c/h^2 = 1.0537e-5 GeV cm^-3, s0 = 2891.2 cm^-3)
rows = {}
for cB in (1.0, 0.25, 0.1):
    Ytheta = YB * fa**2 / (cB * Tws**2)
    om = 2 * ma * Ytheta / rho_c_over_s0
    Ytheta_repo = eta * fa**2 / (cB * Tws**2)          # repo sets n_B/s = 6.12e-10
    om_repo = 2 * ma * Ytheta_repo / rho_c_over_s0
    rows[f"c_B={cB}"] = {"Y_theta_req": Ytheta, "Omega_kin_h2": om, "overproduction_x": om / 0.12,
                         "fa_max_GeV": fa * math.sqrt(0.12 / om),
                         "repo_convention_Y_theta": Ytheta_repo, "repo_convention_Omega_kin_h2": om_repo,
                         "repo_convention_overproduction_x": om_repo / 0.12}
out["b_kinetic_axiogenesis"] = {"Y_B_used": YB, "note": "repo f83 line 233 uses eta_B=6.12e-10 as n_B/s; standard n_B/s = eta/7.04 = 8.7e-11", "rows": rows}

# ---------- (c) Eddington growth of a 1.94 Msun seed to GN-z11 / UHZ1 ----------
def t_of_z(z, H0=67.4, Om=0.315):
    H0s = H0 * 1e3 / Mpc; OL = 1 - Om
    return 2 / (3 * H0s * math.sqrt(OL)) * math.asinh(math.sqrt(OL / Om) * (1 + z)**-1.5) / Gyr * 1e3   # Myr
tEdd = sigT * c / (4 * math.pi * G * mp) / Gyr * 1e3    # Myr, = 450
epsr = 0.1; tS = epsr / (1 - epsr) * tEdd
res = {}
for cosmo, (H0c, Omc) in {"Planck_67.4_0.315": (67.4, 0.315), "NVG_72.15_0.302": (72.148, 0.3022)}.items():
    for name, zobs, M in (("GN-z11", 10.6, 1.6e6), ("UHZ1", 10.1, 4.0e7)):
        for zs in (30.0, 1e6):
            dt = t_of_z(zobs, H0c, Omc) - t_of_z(zs, H0c, Omc)
            for seed in (1.9369, 1.30):
                freq = math.log(M / seed) * tS / dt
                Mreach = seed * math.exp(dt / tS)
                res[f"{cosmo}|{name}|z_start={zs:g}|seed={seed}"] = {"dt_Myr": dt, "required_f_Edd": freq, "M_reached_fEdd1_Msun": Mreach}
out["c_bh_seed_growth"] = {"t_Edd_Myr": tEdd, "t_Salpeter_eps0.1_Myr": tS, "cases": res}
json.dump(out, open("c32_exclusions_own.json", "w"), indent=1)
a = out["a_pbh_braking"]; print("a:", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in a.items() if k != "inputs"})
for k, v in rows.items(): print("b:", k, {kk: f"{vv:.4g}" for kk, vv in v.items()})
for k, v in res.items():
    if "seed=1.9369" in k: print("c:", k, {kk: f"{vv:.4g}" for kk, vv in v.items()})
