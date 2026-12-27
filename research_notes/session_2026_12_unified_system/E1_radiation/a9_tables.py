"""Published tables of V4, V6, V7, V8 recomputed at the new benchmark. Usage: a9_tables.py E_b c_r"""
from e1lib import *

E, c = float(sys.argv[1]), float(sys.argv[2])
A1, G = json.load(open(HERE / "a1_charges.json")), json.load(open(HERE / "a2_grid.json"))
C, PHASE = G["charges"], A1["phase"]
KEEP = ("dN_total", "N_kination", "N_radiation", "N_matter", "N_dark_energy", "z_eq_est", "T_reh_GeV", "T_peak_GeV", "phi_bounce_mod_P", "w0", "wa")
out = {"E_b_GeV": E, "c_gam_r": c}
with point(E, c) as put:
    o, ref = solve(E, c, C, put, PHASE)
    out["point"] = o
    put(o["V_DE_without_quanta"], o["f_mat_without_quanta"])
    run = v4.simulate_hbb_cycles(n_cycles=5, extract_w0_wa=True)["cycles"]
    out["V4_five_cycles_without_quanta"] = [{k: r[k] for k in KEEP} for r in run]
    out["V4_other_starts"] = []
    for p0, r0 in ((-10.0, 0.0), (-0.4, 0.0), (10.0, 0.0), (17.5, 0.0), (0.0, 1e-4)):
        r = v4.simulate_hbb_cycles(n_cycles=3, phi0_shift=p0, rho_r0=r0)["cycles"]
        v4.check_return_map(r[-1], run[1])
        out["V4_other_starts"].append({"phi0": p0, "rho_r0": r0, "dN": [x["dN_total"] for x in r]})
    m = v4.local_return_map_test(run[1])
    out["V4_return_map"] = {k: m[k] for k in ("phase_noise_max", "phase_contraction_factor_upper_bound")}
    put(o["V_DE_over_rho_c"], o["f_mat"])
    s, (model, trace, end, pivot) = spectrum(ref, o)
    out["V7"] = s
    out["V7_chi_spectrum"] = [{"k_over_k0": q, "P_chi": v7.chi_power(q * ref["k0"], s["delta"], trace, end, model)[1]} for q in (1e-2, 1.0, 1e2, 1e4, 1e8)]
    sc = {"k0_inv_Mpc": o["h"] / 2997.92458, "h": o["h"], "H0_km_s_Mpc": 100 * o["h"]}
    out["V7_structure"] = v7.section3_structure(ref, trace, model, sc)
    out["V7_low_multipoles"] = v7.low_multipoles(ref, sc)
    # gravitons by the author's V8 routine, control of the charge
    ks = np.arange(-24, 9, 2) / 16
    n = [v8.graviton_number(10.0**e, model, trace, end) for e in ks]
    out["V8_graviton_control"] = {"dNeff_author_routine": 2 * charge(ks, n)[0] * v7.HBAR / o["thermal_charge"] * PER, "dNeff_here": o["dNeff"]["graviton"]}
save("a9_tables.json", out)
rows = []
for cc in (1e-9, 3e-9, 1e-8, 3e-8, 4e-8, 6e-8, 1e-7, 1.6e-7, 2.5e-7, 2.8e-7, 3e-7, 1e-6):
    with point(E, cc) as put:
        q, _ = solve(E, cc, C, put, PHASE)
    q["passes"] = bool(q["V4_ok"] and q["dNeff_total"] < 0.076)
    rows.append({k: q[k] for k in ("c_gam_r", "V_DE_over_rho_c", "f_mat", "N_matter", "N_DE", "T_reh_GeV", "T_peak_GeV", "w0", "wa", "dNeff", "dNeff_total", "V4_ok", "passes")})
    print(rows[-1], flush=True)
out["coupling_scan"] = rows
cde = []
for cd in (0.5, 0.8, 1.0, 1.2, 1.3, 1.4):
    with point(E, c, c_de=cd) as put:
        q, _ = solve(E, c, C, put, PHASE)
    cde.append({k: q[k] for k in ("V_DE_over_rho_c", "f_mat", "N_DE", "w0", "wa")} | {"c_de": cd})
out["c_de_scan"] = cde
save("a9_tables.json", out)
print(json.dumps(out, default=float)[:200])
