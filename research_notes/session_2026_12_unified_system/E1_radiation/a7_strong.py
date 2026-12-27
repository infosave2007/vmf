"""Strong screening cycles of V8 at the new point with the refitted c_de, x_s of c1_fits: phase, w(z), growth, zeta, low multipoles, g.
Usage: a7_strong.py E_b c_r"""
from e1lib import *

E, c = float(sys.argv[1]), float(sys.argv[2])
fits = json.load(open(HERE / "c1_fits.json"))
strong = {r["data"]: {"omega_m": r["omega_m"][1], "h": r["h"][1], "c_de": r["c_de"][1], "x_s_over_x0": r["x_s_over_x0"][1]} for r in fits["rows"] if r["delta0"] == 1.0}
base = json.load(open(HERE / "a5_claims.json"))[0]
old = v8.PHI_FREEZE
out = {"E_b_GeV": E, "c_gam_r": c, "phi_frozen": fits["phi_frozen_new"]}
try:
    v8.PHI_FREEZE = fits["phi_frozen_new"]
    with point(E, c) as put:
        put(base["V_DE_without_quanta"], base["f_mat_without_quanta"])
        s1 = v8.section1_dark_energy({"benchmark": v8.BENCHMARK, **strong})
        out["dark_energy"] = [{k: r[k] for k in ("case", "c_de", "x_s_over_x0", "w", "z_crossing", "response_d3H2_drho_today", "dN_total", "Gyr_from_today_to_turnaround")} for r in s1["rows"]]
        print(json.dumps(out["dark_energy"]), flush=True)
        names = [n for n in ("planck_desi", "planck_desi_dovekie") if n in strong]
        s2 = v8.section2_perturbations({n: strong[n] for n in names})
        out["perturbations"] = s2["rows"]
        g = []
        for n, p in strong.items():
            with v8.variant(p) as case:
                tr, end = case["model"].full()
                piv = v7.K_PIVOT / (p["h"] / 2997.92458) * case["ref"]["k0"]
                P = v7.chi_power(piv, base["delta"], tr, end, case["model"])[1]
                g.append({"case": n, "g": 4 * (1 + base["quanta_over_thermal"]) * math.sqrt(v7.A_S / P), "thermal_charge": v8.radiation_charge(case["ref"], 0.0), "thermal_charge_weak_screening": base["thermal_charge"]})
        out["g_strong_screening"] = g
finally:
    v8.PHI_FREEZE = old
save("a7_strong.json", out)
print(json.dumps({k: out[k] for k in ("perturbations", "g_strong_screening")}, indent=0)[:4000])
