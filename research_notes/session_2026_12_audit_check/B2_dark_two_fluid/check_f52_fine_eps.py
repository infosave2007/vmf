#!/usr/bin/env python3
"""Fine epsilon scan with the repo's own f52 transport function (the repo uses 11 grid points only)."""
import sys, json
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/user/vmf/verification")
import numpy as np
import nvg_frontier52_sn1987a_wd_emission_bns_flash_511kev_audit as f52
out = {}
eps = np.geomspace(5e-11, 5e-8, 121)
for T in (30.0, 35.0, 40.0, 45.0):
    L = np.array([f52._evaluate_wd_transport(350.0, float(e), T_c=T)["L_cool_erg_s"] for e in eps])
    Lb = np.array([f52._evaluate_wd_transport(350.0, float(e), T_c=T)["L_out_BNS50km_erg_s"] for e in eps])
    ex = eps[L > 3e52]
    out["T%g" % T] = dict(max_L_cool=float(L.max()), eps_at_max=float(eps[L.argmax()]),
                          excluded_band=[float(ex.min()), float(ex.max())] if len(ex) else None,
                          max_L_BNS=float(Lb.max()), eps_at_max_BNS=float(eps[Lb.argmax()]),
                          L_cool_at_8em9=float(f52._evaluate_wd_transport(350.0, 8e-9, T_c=T)["L_cool_erg_s"]))
    print(T, out["T%g" % T])
# integrated energy deposited outside the neutrinosphere (decays between R_nu and envelope) over ~10 s, for the 'open corridor'
for e in (8e-9, 1e-8, 2e-8, 2.84e-8):
    for T in (35.0, 45.0):
        r = f52._evaluate_wd_transport(350.0, e, T_c=T)
        print("eps=%.2e T=%g L_cool=%.2e erg/s -> E(10 s)=%.2e erg ; ctau=%.2f km" % (e, T, r["L_cool_erg_s"], 10 * r["L_cool_erg_s"], r["ctau_km"]))
        out["Edep_eps%g_T%g" % (e, T)] = 10 * r["L_cool_erg_s"]
json.dump(out, open("check_f52_fine_eps_results.json", "w"), indent=1)
