#!/usr/bin/env python3
"""Checks 4.7 / 4.8 / 4.9 (niobium Diosi-Penrose free fall).  Own numbers + comparison of the
Paper29 text against reruns of unmodified copies of f74/f79/f111 (reruns/dp)."""
import json, math
import numpy as np

H = 6.62607015e-34; HBAR = H / (2 * math.pi); G = 6.67430e-11; KB = 1.380649e-23
M_NUC = 1.67262192e-27; C = 2.99792458e8
out = {}

# ---- paper inputs (Paper29 tex l.84, l.107, l.124; f79 config "Nb_Meissner_1um_FreeFall_1e-14mbar")
R, rho, dx, t = 1.0e-6, 8570.0, 1.0e-6, 0.10
m = 4 / 3 * math.pi * R ** 3 * rho
u = dx / R
dE = G * m * m / R * (0.5 * u ** 2 - 3 / 16 * u ** 3 + u ** 5 / 160)   # paper eq. (dp), u < 2
gam_dp = dE / HBAR
fringe = H * t / (m * dx)
t_1um = 1e-6 * m * dx / H
out["c47"] = {
    "mass_kg": m, "Gamma_DP_Hz": gam_dp, "tau_DP_ms": 1e3 / gam_dp,
    "fringe_spacing_m_after_0p1s": fringe, "fringe_spacing_fm": fringe * 1e15,
    "proton_charge_radius_fm_for_scale": 0.84,
    "time_for_1um_fringe_s": t_1um, "time_for_1um_fringe_yr": t_1um / 3.15576e7,
    "drop_height_for_that_time_m": 0.5 * 9.80665 * t_1um ** 2,
    # creating dx = 1 um: differential velocity / momentum between the two branches
    "delta_p_to_open_1um_in_tau_DP_kg_m_s": m * dx * gam_dp,
    "delta_p_in_units_of_1064nm_photon": m * dx * gam_dp / (H / 1064e-9),
    "delta_p_to_open_1um_in_0p1s_kg_m_s": m * dx / t,
    "delta_p_0p1s_in_units_of_1064nm_photon": m * dx / t / (H / 1064e-9),
}
# free coherent spreading from a magnetic-trap ground state (illustration: 100 Hz trap)
for f_trap in (10.0, 100.0, 1000.0):
    w = 2 * math.pi * f_trap
    x0 = math.sqrt(HBAR / (2 * m * w))
    out["c47"][f"free_spread_after_0p1s_from_{int(f_trap)}Hz_ground_state_m"] = math.hypot(x0, HBAR * t / (2 * m * x0))

# ---- 4.8 seismic
Sa = HBAR / (m * dx * t ** 1.5)
nlnm = {"0.02Hz_global_min": 4.2169650342858224e-10, "1Hz": 4.7862814126115804e-09, "3Hz": 4.6238102139926125e-09, "10Hz": 3.981071705534969e-09}
nhnm = {"1Hz": 1.4371364880316729e-06, "10Hz": 2.6607250597988085e-05}
out["c48"] = {
    "Sa_limit_m_s2_rtHz_own": Sa,
    "Peterson_NLNM_asd_m_s2_rtHz(obspy get_nlnm)": nlnm,
    "ratio_NLNM_over_limit": {k: v / Sa for k, v in nlnm.items()},
    "Peterson_NHNM_asd": nhnm,
    "ratio_NHNM_over_limit": {k: v / Sa for k, v in nhnm.items()},
    "equivalent_reference_position_jitter_m (Sa*t^1.5)": Sa * t ** 1.5,
    "note": "Sa*t^1.5 = hbar/(m dx): the limit is the statement that the reference must not move by more than ~fringe/2pi = %.3g m during the fall" % (HBAR / (m * dx)),
}

# ---- 4.9a  own CSL rate (independent quadrature of the standard k-space formula)
def csl(mass, R, dx, lam, rc=1e-7):
    N = mass / M_NUC
    a, b = R / rc, dx / rc
    uu = np.linspace(1e-6, 9.0, 2_000_001)
    x = uu * a
    F = 3 * (np.sin(x) - x * np.cos(x)) / x ** 3
    F = np.where(x < 1e-3, 1 - x * x / 10, F)
    y = uu * b
    integrand = 4 / math.sqrt(math.pi) * uu ** 2 * np.exp(-uu ** 2) * F ** 2 * (1 - np.sin(y) / y)
    return lam * N * N * float(np.trapezoid(integrand, uu))
out["c49_csl_own"] = {"Nb_1um_GRW_lam1e-16_Hz": csl(m, R, dx, 1e-16), "Nb_1um_Adler_lam1e-8_Hz": csl(m, R, dx, 1e-8),
                      "ratio_CSL_GRW_over_DP": csl(m, R, dx, 1e-16) / gam_dp}
m_d = 4 / 3 * math.pi * R ** 3 * 3510.0
out["c49_csl_own"]["Diamond_1um_GRW_Hz"] = csl(m_d, R, dx, 1e-16)

# ---- 4.9b  text (Paper29 tex) vs current code (rerun of copies)
r79 = json.load(open("reruns/dp/f79_rerun.json"))["part_a_laserless_meissner_dp_protocol"]
r111 = json.load(open("reruns/dp/nvg_frontier111_quantum_collapse_full_decoherence_budget_map_audit_results.json"))["platforms"]
r74 = {r["scenario"]: r for r in json.load(open("reruns/dp/f74_rerun.json"))["part_a_nanosphere_decoherence_table"]}
nb = next(r for r in r79["freefall_protocols"] if "Nb_Meissner" in r["name"])
d1 = next(r for r in r79["freefall_protocols"] if "Diamond_1um" in r["name"])
p = {r["name"]: r for r in r111}
vi, gd, gn, m5, m1 = (p[k] for k in ("Vienna_Optical_SiO2_200nm_Trap", "Ground_Laserless_Diamond_1um_FreeFall_NbShield",
                                      "Ground_Meissner_Nb_1um_FreeFall_NbShield", "Space_MAQRO_Diamond_500nm_1e16mbar", "Space_MAQRO_Diamond_1um_1e16mbar"))
rt = r74["RoomTemp_200nm_Baseline"]
rows = [  # (quantity, tex location, text value, code value)
    ("Gamma_DP Nb 1um [Hz]", "l.84,107", 259.97, nb["Gamma_DP_Hz"]),
    ("tau_DP Nb [ms]", "l.84", 3.85, nb["tau_DP_s"] * 1e3),
    ("seismic limit Nb [m s^-2 Hz^-1/2]", "l.124,142", 9.29e-14, nb["seismic_PSD_limit_m_s2_rtHz"]),
    ("SNR_DP Nb", "l.84,172", 31.02, nb["SNR_DP"]),
    ("Gamma_bg Nb [Hz]", "l.84", 8.380, nb["Gamma_bg_total_Hz"]),
    ("Gamma_mag Nb, bare Cu wall [Hz]", "l.108", 9.98e6, nb["Gamma_mag_Cu_Hz"]),
    ("Gamma_mag Nb, Nb shield [Hz]", "l.88,108,172", 0.100, nb["Gamma_mag_Nb_shielded_Hz"]),
    ("Gamma_mag diamond, bare Cu [Hz]", "l.108", 4.4e-3, d1["Gamma_mag_Cu_Hz"]),
    ("Gamma_mag diamond, Nb shield [Hz]", "l.171", 4.4e-11, d1["Gamma_mag_Nb_shielded_Hz"]),
    ("Gamma_CSL 'GRW' column, Nb 1um [Hz]", "l.84", 8.46e7, nb["Gamma_CSL_Hz"]),
    ("Gamma_CSL 'GRW' column, diamond 1um dx=1um [Hz]", "l.83", 1.42e7, d1["Gamma_CSL_Hz"]),
    ("Gamma_CSL 'GRW' column, diamond 1um dx=200nm [Hz]", "l.81", 9.00e6, r74["Tabletop_1um_Diamond_1e14_dx200nm"]["gamma_CSL_GRW_Hz"]),
    ("Gamma_CSL 'GRW' column, diamond 500nm [Hz]", "l.80", 7.66e5, r74["Tabletop_500nm_Diamond_1e14"]["gamma_CSL_GRW_Hz"]),
    ("Gamma_CSL 'GRW' column, SiO2 200nm [Hz]", "l.76", 9.87e3, rt["gamma_CSL_GRW_Hz"]),
    ("Gamma_bb Nb [Hz]", "l.172", 3.7e-8, gn["channels_5source"]["blackbody_Hz"]),
    ("Gamma_bb diamond 1um ground [Hz]", "l.171", 2.0e-7, gd["channels_5source"]["blackbody_Hz"]),
    ("Gamma_bb MAQRO 500nm [Hz]", "l.173", 2.0e-22, m5["channels_5source"]["blackbody_Hz"]),
    ("Gamma_bb MAQRO 1um [Hz]", "l.174", 7.1e-20, m1["channels_5source"]["blackbody_Hz"]),
    ("Gamma_bb SiO2 200nm 300K [Hz]", "l.61", 4144.0, rt["gamma_bb_scatt_Hz"] + rt["gamma_bb_emit_Hz"]),
    ("Gamma_bg room-temp SiO2 [Hz]", "l.76", 4526.5, rt["gamma_env_total_Hz"]),
    ("Vienna seismic-trap [Hz]", "l.170,179", 7.62e8, vi["channels_5source"]["seismic_trap_Hz"]),
    ("Vienna blackbody [Hz]", "l.170", 3.22, vi["channels_5source"]["blackbody_Hz"]),
    ("Vienna optical recoil [Hz]", "l.170", 4.02e13, vi["channels_5source"]["optical_recoil_Hz"]),
    ("Gamma_laser 1um diamond [Hz]", "l.28,62", 3.37e17, r79["optical_tweezer_no_go"]["Gamma_laser_trap_1e10Wm2_Hz"]),
    ("P_max Nb [mbar]", "l.172", 1.05e-13, gn["P_max_mbar_for_SNR3"]),
]
tab = []
for q, loc, txt, code in rows:
    ratio = txt / code if code else float("inf")
    tab.append({"quantity": q, "tex": loc, "text": txt, "code_now": code, "text_over_code": ratio,
                "stale": bool(abs(math.log10(ratio)) > math.log10(1.02))})
out["c49_text_vs_code"] = tab
st = [r["text_over_code"] for r in tab if r["stale"]]
out["c49_stale_summary"] = {"n_rows": len(tab), "n_stale_gt2pct": len(st),
                            "min_factor": min(max(x, 1 / x) for x in st), "max_factor": max(max(x, 1 / x) for x in st)}
out["c49_adler_text_l148"] = {"text": "Adler CSL (lambda=1e-8) predicts 8.5e7 - 1.4e9 Hz",
                              "code_GRW_lam1e-16_Nb_Hz": nb["Gamma_CSL_Hz"], "code_Adler_lam1e-8_Nb_Hz": gn["Gamma_CSL_Adler_Hz"],
                              "text_value_over_code_Adler": 8.5e7 / gn["Gamma_CSL_Adler_Hz"]}
# ---- 4.9c  eps_r of niobium: effect on the blackbody channel only
pol_diel = ((2.1 - 1) / (2.1 + 2)) ** 2
out["c49_eps"] = {"f79_Nb_config": "eps_re=2.1, eps_im=1e-5 (f79 copy l.~172-173)", "f74_default_eps_re_for_SiO2": 2.1,
                  "Rayleigh_factor_dielectric_eps2p1": pol_diel,
                  "perfect_conductor_factor_rel_to_|(eps-1)/(eps+2)|^2=1": 1.25,
                  "scattering_underestimate_factor_if_perfect_conductor": 1.25 / pol_diel,
                  "Gamma_bb_Nb_code_Hz": gn["channels_5source"]["blackbody_Hz"], "Gamma_gas_Hz": gn["channels_5source"]["gas_Hz"],
                  "bb_share_of_background": gn["channels_5source"]["blackbody_Hz"] / gn["Gamma_env_total_Hz"]}
json.dump(out, open("c47_c49_dp_niobium.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "c49_text_vs_code"}, indent=1))
for r in tab:
    print(f'{r["quantity"]:52s} {r["tex"]:12s} text {r["text"]:.4g}  code {r["code_now"]:.4g}  ratio {r["text_over_code"]:.4g} {"STALE" if r["stale"] else ""}')
