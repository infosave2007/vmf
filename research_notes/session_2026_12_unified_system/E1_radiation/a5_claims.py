"""Q3. Claims of V4 (return map, slope scan), V6 and V7 at given points. Usage: a5_claims.py out.json E_b:c_r [E_b:c_r ...]; the first point gets the long list."""
from e1lib import *

A1 = json.load(open(HERE / "a1_charges.json"))
G = json.load(open(HERE / "a2_grid.json"))
C, PHASE = G["charges"], A1["phase"]


def claims(E_b, c_r, long):
    with point(E_b, c_r) as put:
        o, ref = solve(E_b, c_r, C, put, PHASE)
        s, (model, trace, end, pivot) = spectrum(ref, o)
        out = {**o, **s, "ref": {k: float(x) for k, x in ref.items()}}
        d = s["delta"]
        # settled cycle and repetition, six cycles, no quanta (they are remade at every bounce, the old ones are diluted by e^-291 in density)
        n = 6 if long else 3
        run = v4.simulate_hbb_cycles(n_cycles=n, phi0_shift=0.0)["cycles"]
        for r in run[2:]:
            v4.check_return_map(r, run[1])
        out["cycles_repeated"] = n - 1
        out["max_bounce_err"] = max(max(r["bounce_exit_H_rel_err"], r["bounce_entry_rho_err"]) for r in run[1:])
        out["max_turnaround_err"] = max(r["turnaround_H_rel_err"] for r in run[1:])
        loops = v7.section1_one_loop(trace, model)["maximum_over_cycle"]
        out["loops"] = loops
        long_mode = [v7.chi_power(m * ref["k0"], d, trace, end, model) for m in (1e-2, 1.0, 1e4)]
        out["chi_through_bounce_change"] = max(abs(b / a - 1) for a, b in long_mode)
        deep = v7.chi_power(pivot, d, trace, end, model, 1000.0)[1]
        out["chi_vacuum_start_change"] = abs(deep / s["P_chi"] - 1)
        lo, hi = v7.tilt_pair(pivot, d, trace, end, model)
        out["running"] = hi - lo
        rad, mat = (v7.efold_response(ref, 0.75, r) for r in (1e-70, 1e-102 * (EB0 / E_b)**4))
        out["reheating_response"] = {"radiation": rad[0], "matter": mat[0], "equal_scaling_matter": v7.efold_response(ref, 1.0, 1e-102 * (EB0 / E_b)**4)[0], "today": v7.efold_response(ref, 0.75, 3 * (ref["k0"] * math.exp(-ref["N_today"]))**2)[0]}
        mass = 30 * ref["k0"] * math.exp(-ref["N_today"])
        out["old_chi_ln_gain_with_damping"] = [v7.reset_gain(m * ref["k0"], trace, model, mass, d) for m in ((0.01, 1.0, 1e3) if long else (1.0,))]
        zeta = []
        for m in ((1e-3, 0.1, 1.0, 10.0, 100.0, 1000.0) if long else (1.0, 100.0)):
            fc = v6.FullCycle(m * ref["k0"], ref["x_s"])
            smp = {"radiation": 30.0, "today": ref["N_today"]}
            _, steps = fc.cycle(fc.start(ref["phi"]), samples=smp)
            turn = next(i for i, r in enumerate(steps) if r["H"] < 0)
            zeta.append({"k_over_k0": m, "today": float(smp["today"]["zeta"][0]), "next_bounce": float(steps[-1]["zeta"][0]), "max": max(abs(float(r["zeta"][0])) for r in steps),
                         "constraints": max(max(r["ham"], r["mom"]) for r in steps), "entropy_over_zeta": abs(float(smp["radiation"]["entropy"][0] / smp["radiation"]["zeta"][0])),
                         "contraction_max_alpha_shear": max(max(abs(float(r["alpha"][0])), abs(float(r["shear"][0]))) for r in steps[turn:])})
        out["zeta"] = zeta
        M = 1 / math.sqrt(v7.HBAR)
        out["V6_quantum"] = {"hbar": v7.HBAR, "scalar_metric_rms": math.sqrt(2 * v7.HBAR) / math.pi, "tensor_rms": math.sqrt(2 * v7.HBAR) / math.sqrt(12) / math.pi,
                             "k0_at_previous_bounce_over_MPl": ref["k0"] * math.exp(ref["dN"]) / M, "k_over_k0_planckian_at_previous_bounce": M / (ref["k0"] * math.exp(ref["dN"])),
                             "k0_at_last_bounce_over_MPl": ref["k0"] / M}
        q = o["quanta_over_thermal"]
        dn = o["dNeff_total"]
        r = 0.22711 * (3.044 + dn)
        out["dark_radiation_isocurvature"] = {"S_quanta_over_zeta_gamma": -3.0, "zeta_over_zeta_gamma": 1 - q / (1 + q), "S_all_free_streaming_over_zeta_late": -3 * dn / (3.044 + dn) / (1 - 0.22711 * dn / (1 + r)), "S_matter": 0.0}
        checks = {"constraints": max(z["constraints"] for z in zeta) < 1e-6, "zeta_growth": max(z["max"] for z in zeta) < 1.01, "loops": max(loops.values()) < 1e-2, "long_chi": out["chi_through_bounce_change"] < 1e-6,
                  "vacuum_start": out["chi_vacuum_start_change"] < 1e-3, "response": abs(rad[0] - 0.25) < 1e-3 and abs(mat[0] - 0.25) < 1e-3, "old_chi": max(out["old_chi_ln_gain_with_damping"]) < -50, "second_order": s["second_over_first_order"] < 0.1,
                  "g": s["g"] <= 1, "V4": o["V4_ok"], "dNeff": dn < 0.076}
        out["checks"] = {k: bool(x) for k, x in checks.items()}
        if long:
            sc = {"k0_inv_Mpc": o["h"] / 2997.92458, "h": o["h"], "H0_km_s_Mpc": 100 * o["h"]}
            s3 = v7.section3_structure(ref, trace, model, sc)
            out["structure"] = {k: s3[k] for k in ("omega_m", "sigma8_with_baryon_suppression", "z_collapse_1e12_2sigma", "nonlinear_scale_inv_Mpc")}
            s4 = v7.low_multipoles(ref, sc)
            out["low_multipoles"] = {"ratio_2_3_10": [s4["multipoles"][i]["ratio"] for i in (0, 1, 8)], "delta_chi2": s4["delta_chi2_modulated_minus_adiabatic"], "D2": [s4["multipoles"][0]["D_adiabatic_muK2"], s4["multipoles"][0]["D_modulated_muK2"]]}
    return out


if __name__ == "__main__":
    res = []
    for i, a in enumerate(sys.argv[2:]):
        E, c = map(float, a.split(":"))
        r = claims(E, c, i == 0)
        res.append(r)
        print(E, c, r["checks"], json.dumps({k: v for k, v in r.items() if k in ("g", "delta", "loops", "reheating_response", "zeta", "low_multipoles", "running", "chi_through_bounce_change")}, default=float), flush=True)
        save(sys.argv[1], res)
