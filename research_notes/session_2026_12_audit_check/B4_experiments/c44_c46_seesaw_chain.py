#!/usr/bin/env python3
"""Checks 4.4 / 4.6: where 12.82 GHz comes from.  Own arithmetic with the inputs written in
verification/nvg_neutrino_seesaw.py (l.57-69, 84, 106, 176) and Paper9 tex l.78, l.90."""
import json, math
H_EV_S = 4.135667696e-15
a_s, v, m_ref = 0.1184, 246.22, 5.691e-6
C = (a_s / (4 * math.pi)) ** 2
def chain(m3_eV, c_nu=1.0):
    fa = c_nu * C * v * v / (m3_eV * 1e-9)
    mth = m_ref * 1e12 / fa
    return {"m3_meV": m3_eV * 1e3, "c_nu": c_nu, "f_a_GeV": fa, "m_theta_ueV": mth * 1e6, "f_theta_GHz": mth / H_EV_S / 1e9}
out = {"loop_factor_(alpha_s/4pi)^2": C,
       "script_m3=sqrt(dm21+dm32)": chain(math.sqrt(7.53e-5 + 2.453e-3)),
       "paper9_m3=50.070meV": chain(50.070e-3),
       "haloscope_papers_anchor": {"m_theta_ueV": 53.0, "f_theta_GHz": 53.0e-6 / H_EV_S / 1e9,
                                   "implied_f_a_GeV": m_ref * 1e12 / 53.0e-6, "implied_m3_meV_at_c_nu_1": C * v * v / (m_ref * 1e12 / 53.0e-6) * 1e12},
       "c_nu_scan_article_range": [chain(50.28e-3, c) for c in (1 / 3, 1.0, 3.0)],
       "alpha_s_scale_dependence": {}}
# the coefficient uses alpha_s at M_Z; nothing in the mechanism fixes the scale.  Illustration:
for label, a in (("alpha_s(M_Z)=0.1184", 0.1184), ("alpha_s(m_tau)~0.33", 0.33), ("alpha_s(1 GeV)~0.5", 0.5)):
    Cc = (a / (4 * math.pi)) ** 2
    fa = Cc * v * v / (50.28e-12)
    out["alpha_s_scale_dependence"][label] = {"f_a_GeV": fa, "f_theta_GHz": m_ref * 1e12 / fa / H_EV_S / 1e9}
json.dump(out, open("c44_c46_seesaw_chain.json", "w"), indent=1)
print(json.dumps(out, indent=1))
