#!/usr/bin/env python3
"""Claim 1.1 (conclusion part): remove W dynamics (lam_W -> 1e6, W pinned to W0), RECALIBRATE with the repo's own
calibration to the same saturation targets, and compare couplings, neutron stars and finite nuclei."""
import json, math, os, sys
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "verification")))
sys.path.insert(0, HERE)
import numpy as np
import nvg_two_condensate_unified_audit as law2
import nvg_unified_calibration_envelope_probe as b6
import nvg_unified_dirac_hartree_probe as dh
import own_rmf as o

OUT = {}
p_dyn = b6.calibrate_envelope_point(0.16, 0.62, 60.0, zeta_rmf=0.0165)
fp_dyn = p_dyn.to_frozen_dict()
old = law2.LAM_W
law2.LAM_W = 1.0e6                      # in-process only
p_frz = b6.calibrate_envelope_point(0.16, 0.62, 60.0, zeta_rmf=0.0165)
law2.LAM_W = old
fp_frz = p_frz.to_frozen_dict()
keys = ["g_s_ch", "g_omega", "g_rho", "c2_MeV2", "b3", "b4", "b6_MeV_minus2", "Lambda_v", "zeta_g"]
OUT["couplings"] = {k: {"dynamic_W": fp_dyn[k], "pinned_W_recal": fp_frz[k], "rel_change": fp_frz[k] / fp_dyn[k] - 1} for k in keys}
OUT["W_star_n0_over_W0"] = {"dynamic": p_dyn.W_star_n0 / 859.0, "pinned": p_frz.W_star_n0 / 859.0}
# neutron stars with own TOV
s_dyn = o.star_summary(o.nvg_state_factory(fp_dyn), n_start=0.0785, n_max=1.6)
s_frz = o.star_summary(o.nvg_state_factory(fp_frz, freezeW=True), n_start=0.0785, n_max=1.6)
OUT["pinned_recal_saturation_own"] = o.saturation(o.nvg_state_factory(fp_frz, freezeW=True))
OUT["stars"] = {"dynamic_W": s_dyn, "pinned_W_recal": s_frz}
# finite nuclei with repo solver
nuc = {}
for name, Z, N in (("O16", 8, 8), ("Ca48", 20, 28), ("Pb208", 82, 126)):
    a = dh.solve_nucleus_dirac_hartree(Z, N, fp_dyn, M_field=64, n_basis=36, n_quad=96, tol=1e-8)
    b = dh.solve_nucleus_dirac_hartree(Z, N, fp_frz, M_field=64, n_basis=36, n_quad=96, tol=1e-8)
    nuc[name] = {"BA_dyn": a["energies"]["B_over_A_eig_MeV"], "BA_pinned": b["energies"]["B_over_A_eig_MeV"],
                 "Rch_dyn": a["radii"]["R_ch_fm"], "Rch_pinned": b["radii"]["R_ch_fm"],
                 "skin_dyn": a["radii"]["Delta_R_np_fm"], "skin_pinned": b["radii"]["Delta_R_np_fm"],
                 "W_center_over_W0_dyn": a["central_fields"]["W_center_over_W0"],
                 "SO_dyn": a["spin_orbit_splittings_MeV"], "SO_pinned": b["spin_orbit_splittings_MeV"]}
OUT["nuclei"] = nuc
json.dump(OUT, open(os.path.join(HERE, "c11b_frozenW_recal.json"), "w"), indent=1, default=float)
print(json.dumps(OUT["couplings"], indent=0, default=float))
for k in ("dynamic_W", "pinned_W_recal"):
    s = OUT["stars"][k]; print(k, s["M_max"], s["M1.4"]["R"], s["M1.4"]["Lam"], s.get("M_durca"))
for n, v in nuc.items(): print(n, {k: v[k] for k in v if not k.startswith("SO")}, v["SO_dyn"].get("1p"), v["SO_pinned"].get("1p"))
