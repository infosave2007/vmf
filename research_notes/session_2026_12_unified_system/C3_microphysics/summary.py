"""Collects the region of item (4) of BRIEF_C.md and the verdict by the declared rule."""
from common import *
L = lambda n: json.load(open(os.path.join(HERE, n)))
r7 = L("c7_region.json"); t = [dict(m_GeV=r["m_GeV"], alpha_min=r["alpha_min_5p96MeV"], alpha_max_singlet_fermion=r["alpha_max"]["Y_singlet_fermion"], alpha_max_higgs_portal=r["alpha_max"]["H_portal"],
     alpha_max_axial_photon_if_plasma_quenches=min(r["alpha_max"]["P_photon_plasma_sigma60T"], r["alpha_max"]["P_photon_EFT_f2_above_m_chi0"]), alpha_max_T_lt_m=r["alpha_max_T_lt_m"]) for r in r7["regions"] if r["m_GeV"] <= 1.2e4]
for x in t: print({k: float("%.2g" % v) for k, v in x.items()})
save("summary.json", {"verdict": "PARTIAL", "region": t, "m_cap_GeV_from_adiabatic_shift": r7["m_cap_from_r_shift_0.415_GeV"], "P_plasma_mmin_GeV": r7["P_plasma60_mmin_open_and_one_decade_GeV"], "P_vacuum_mmin_GeV": r7["P_vacuum_mmin_GeV"],
     "must_be_assumed": ["decay operator couples to sqrt(F)(chi-A), not to chi", "loop vacuum energy cancelled to the listed slope", "baryon source", "neutral fermion with fast decay to the Standard Model, or a Higgs portal", "branching B", "chi_0 by A(phi), or eps by symmetry M2"]})
