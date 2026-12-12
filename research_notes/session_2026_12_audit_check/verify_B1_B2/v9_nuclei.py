# Repo nuclear solver: (a) NL3 in Pb208/O16/Ca40 vs published NL3 values (external anchor), (b) winner in O16/Zr90: two-formula energy and particle number.
import sys, json, time
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/user/vmf/verification")
import nvg_unified_nuclear_benchmarks_bridge as b9b
import nvg_unified_dirac_hartree_probe as dh
out = {}
t = time.time()
for (nm, Z, N) in (("O16", 8, 8), ("Ca40", 20, 20), ("Pb208", 82, 126)):
    r = b9b._solve_rmf_nucleus(Z, N, b9b.RMF_COMPARATORS["NL3"])
    out["NL3_" + nm] = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
    print(nm, out["NL3_" + nm], time.time() - t, flush=True)
FP = json.load(open("/home/user/vmf/verification/nvg_unified_primary_gate_pairing_results.json"))
def find(o, key):
    if isinstance(o, dict):
        if key in o: return o[key]
        for v in o.values():
            r = find(v, key)
            if r is not None: return r
    return None
fp = find(FP, "winner_frozen_params")
for (nm, Z, N) in (("O16", 8, 8), ("Zr90", 40, 50), ("Sn132", 50, 82)):
    res = dh.solve_nucleus_dirac_hartree(Z, N, fp, M_field=64, n_basis=36, n_quad=96, tol=1e-8)
    e = res["energies"]; pn = res["particle_numbers"]
    out["NVG_" + nm] = dict(BA=e["B_over_A_eig_MeV"], Ediff_total=e["energy_formula_diff_MeV"], Ediff_per_A=e["energy_formula_diff_per_A_MeV"], Zerr=pn["Z_rel_err"], Nerr=pn["N_rel_err"], Rch=res["radii"]["R_ch_fm"], Wc=res["central_fields"]["W_center_over_W0"])
    print(nm, out["NVG_" + nm], time.time() - t, flush=True)
json.dump(out, open("v9_nuclei.json", "w"), indent=1, default=float)
