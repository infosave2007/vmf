"""Q1. What happens to the phi quanta between the bounce and the next bounce. Usage: a3_survival.py E_b c_r (default: benchmark of V8)."""
from e1lib import *

E_b = float(sys.argv[1]) if len(sys.argv) > 1 else 2.2e16
c_r = float(sys.argv[2]) if len(sys.argv) > 2 else 3e-8
A1 = json.load(open(HERE / "a1_charges.json"))
C = {"phi": A1["phi_cuscuton_250"]["charge"], "chi": A1["chi_w2_300"]["charge"], "graviton": A1["graviton_600"]["charge"]}
ex, n = np.array(A1["log10_k"]), np.array(A1["phi_cuscuton_250"]["n"])
k = 10**ex
lnk = ex * math.log(10)
I = lambda p: float(np.trapezoid(k**p * n, lnk)) / (2 * math.pi**2)  # noqa: E731   integral k^p n dlnk/(2 pi^2)
GEV = E_b**2 / MPL
with point(E_b, c_r) as put:
    o, ref = solve(E_b, c_r, C, put, A1["phase"])
    hb = v7.HBAR
    model = v7.Background(ref)
    trace, end = model.full()
    rows, damp, last = [], 0.0, None
    source_damp = 0.0
    for br, sg, y in trace:
        b = model.background(y, br, sg)
        if sg > 0:
            gate = v4.smooth_hubble_gate(b["H"], v6.H_SW)
            m2 = (v6.POTENTIAL(y[0] + 1e-4)[1] - v6.POTENTIAL(y[0] - 1e-4)[1]) / 2e-4
            r = {"N": y[5], "phi": y[0], "H": b["H"], "v": b["v"], "m2": m2, "rate": 3 * v6.C_GAM_R * (1 + v4.F_MAT_BENCH) * b["v"]**2 * gate,
                 "rho_q": hb * C["phi"] * math.exp(-4 * y[5]), "rho": b["rho"], "W": math.sqrt(b["W2"] + b["H"]**2)}
            if last:
                dt = 2 * (y[5] - last["N"]) / (r["H"] + last["H"]) if r["H"] > 0 else 0.0
                damp += 0.5 * (r["rate"] + last["rate"]) * dt
                # square of the quanta themselves in the source: c <3 (d delta phi/dt)^2> as an extra rate, no gate (upper bound)
                source_damp += 3 * v6.C_GAM_R * r["rho_q"] * dt
            rows.append(r)
            last = r
    N_t = ref["N_today"]
    at = lambda N: min(rows, key=lambda r: abs(r["N"] - N))  # noqa: E731
    k_n, k_e = I(4) / I(3), 2.74     # mean momentum per quantum, largest contribution to the energy
    temps = {"end of kination": o["N_kination"], "BBN 1 MeV": N_t - math.log(1e-3 / 2.348e-13 * (10.75 / 3.91)**(1 / 3)), "z=1100": N_t - math.log(1101), "today": N_t, "turnaround": rows[-1]["N"]}
    epochs = []
    for name, N in temps.items():
        r = at(N)
        epochs.append({"epoch": name, "N": r["N"], "k_mean_over_H": k_n * math.exp(-r["N"]) / abs(r["H"] or 1e-300), "k_mean_eV": k_n * math.exp(-r["N"]) * GEV * 1e9,
                       "sqrt_abs_Vpp_eV": math.sqrt(abs(r["m2"])) * GEV * 1e9, "Vpp_over_H2": r["m2"] / r["H"]**2 if r["H"] else None, "abs_Vpp_over_k2": abs(r["m2"]) / (k_n * math.exp(-r["N"]))**2,
                       "smallest_wave_k0.01_abs_Vpp_over_k2": abs(r["m2"]) / (0.01 * math.exp(-r["N"]))**2})
    # thermalisation, orders of magnitude at the bounce (all rates fall faster than H afterwards)
    E = k_n * GEV
    dens = I(3) * GEV**3
    n_occ = float(n.max())
    V4d = max(abs(v7.potential_derivatives(p)[1]) for p in np.linspace(38, 42, 401))
    grav = dens * E**2 / (8 * math.pi * MPL**4) * (1 + n_occ) * GEV**0
    quart = dens * (hb * V4d)**2 / (16 * math.pi * E**2) * (1 + n_occ)
    Hmax = GEV / math.sqrt(12)
    shift = {}
    for name, q in (("without", 0.0), ("with", 1.0)):
        put(o["V_DE_over_rho_c"] if q else o["V_DE_without_quanta"], o["f_mat"] if q else o["f_mat_without_quanta"])
        run = v4.simulate_hbb_cycles(n_cycles=1, phi0_shift=A1["phase"], rho_r0=q * hb * sum(C.values()), record_trace=False)["cycles"][0]
        m2_ = v7.Background(ref)
        y0 = np.array([ref["phi"], math.sqrt(2 * (1 + 2 * ref["x_s"] - v6.POTENTIAL(ref["phi"])[0] - q * hb * sum(C.values()))), q * hb * sum(C.values()), 0, 0, 0])
        y, _ = m2_.run(y0, "bounce", lambda _s, b: b["rho"] - 0.9, -1)
        y[2:4] = np.log(y[2:4])
        y, _ = m2_.run(y, "density", lambda s, _b: s[5] - 40.0, 1)
        shift[name] = {"phi_frozen": float(y[0]), "z_eq": run["z_eq_est"], "N_kination": run["N_kination"], "phase_next": run["phi_bounce_mod_P"], "v_bounce_next": run["phidot_bounce"], "w0": None}
    # fixed V_DE and f_mat of the run without quanta: what the quanta do if nothing is refitted
    put(o["V_DE_without_quanta"], o["f_mat_without_quanta"])
    run = v4.simulate_hbb_cycles(n_cycles=1, phi0_shift=A1["phase"], rho_r0=hb * sum(C.values()))["cycles"][0]
    shift["with, nothing refitted"] = {"z_eq": run["z_eq_est"], "rho_de_over_target": run["rho_phi_today"] / v4.RHO_DE_TARGET}
    turn = rows[-1]
    out = {"E_b_GeV": E_b, "c_gam_r": c_r, "charges": C, "dNeff": o["dNeff"],
           "damping_by_source": {"integral_of_rate": damp, "energy_factor": math.exp(-damp), "bound_from_quanta_themselves_no_gate": source_damp, "note": "linearised F = c S v^3 gives rate 3 c S v^2 for d(delta phi)/dt"},
           "epochs": epochs, "mean_k_over_bounce_unit": k_n, "k_of_largest_energy": k_e, "k_of_largest_energy_GeV": k_e * GEV, "k_of_largest_energy_over_Mstar": k_e * GEV / MSTAR,
           "thermalisation_at_bounce_over_H": {"gravity": grav / Hmax, "well_quartic": quart / Hmax}, "dNeff_if_thermalised_at_g106.75": 4 / 7 * (10.75 / 106.75)**(4 / 3) * 1.0,
           "mean_square_dphi_at_bounce": hb * I(2), "quartic_correction_V4_dphi2_over_2V2": V4d * hb * I(2) / 2 / max(abs(v7.potential_derivatives(p)[0]) for p in np.linspace(38, 42, 401)),
           "back_reaction": {"rho_quanta_over_rho_at_bounce": hb * sum(C.values()), "rho_quanta_over_thermal_after_reheating": o["quanta_over_thermal"]},
           "shift": shift,
           "previous_cycle": {"dN_total": o["dN_total"], "k_at_next_bounce_of_present_mean_quantum": k_n * math.exp(-o["dN_total"]),
                              "physical_momentum_at_turnaround_of_wave_with_k=1_at_next_bounce_GeV": GEV * math.exp(end[5] - turn["N"]), "same_wave_at_this_bounce_over_MPl": math.exp(end[5]) * GEV / MPL,
                              "rho_quanta_over_rho_kinetic_at_turnaround": hb * sum(C.values()) * math.exp(-4 * turn["N"]) / (turn["v"]**2 / 2),
                              "adiabaticity_at_turnaround_for_k=1_sqrtVpp_over_k": math.sqrt(abs(turn["m2"])) / math.exp(end[5] - turn["N"])}}
save("a3_survival" + ("" if len(sys.argv) < 2 else "_new") + ".json", out)
print(json.dumps(out, indent=1, default=float))
