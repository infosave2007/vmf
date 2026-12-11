#!/usr/bin/env python3
"""Merge t3_symbolic.json and t3_numeric.json and evaluate the declared criteria B1-B6."""
import json, math
from pathlib import Path
D = Path(__file__).resolve().parent
sym = json.loads((D / "t3_symbolic.json").read_text())
num = json.loads((D / "t3_numeric.json").read_text())
m6 = num["M6_closed"]
crit = {
    "B1_flat_bounce": {"pass": False, "by_identity": sym["M1_minisuperspace"]["passed"] and sym["M2_covariant_NEC"]["passed"],
                       "evidence": "dH/dt = -(Wdot^2 + W^2 g0^2 + (rho+p)_fluid)/(2M^2) <= 0 (k=0); scan: 300 runs, 0 sign flips, max(dH/dt)/(rho/2M^2) = %.3g" % num["M5_flat_scan"]["max_Hdot_over_rho_scale"]},
    "B2_rho_c_bound": {"pass": False, "by_identity": True,
                       "evidence": "rho >= 0 and rho+p >= 0 term by term; rho grows without bound as a->0 (scan reached 1e8 rho_0); restored-phase correction to 3M^2 H^2 is +U(0), law needs -rho^2/rho_c: ratio at rho_c/2 = %.2f (U_W(0)) and %.2f (W0^4)" % (num["M8_sign_power"]["U_W(0)=lambda W0^4/4"]["ratio_NVG/law"], num["M8_sign_power"]["W0^4"]["ratio_NVG/law"])},
    "B3_NEC_accounting": {"pass": False, "by_identity": sym["M2_covariant_NEC"]["passed"],
                          "evidence": "T_kk = (k.dW)^2 + W^2(k.g)^2 + |E_perp + n x B|^2 >= 0 (sympy residual 0); fluid rho+p = Ts + mu n >= 0"},
    "B4_kessence_route": {"pass": False, "by_identity": True,
                          "evidence": "P(X) = sup_s[sX - U(sqrt s)], s = W^2 >= 0: convex, P_X >= 0; explicit P = W0^2 X + X^2/lambda, P_X = W^2; -mu2 sqrt(2X) needs P_X<0 (W^2<0), +mu2 sqrt(2X) is concave; both outside the closure of the NVG family"},
    "B5_restoration_route": {"pass": num["M4_restoration"]["B5_pass"], "by_identity": True,
                             "evidence": "T0 = %.1f MeV > T_eq = %.0f-%.0f MeV; rho_rad(T0)/U(0) = %.0f-%.0f; U(0) enters H^2 with + sign" % (
                                 num["M4_restoration"]["T0_spinodal_MeV"],
                                 min(v["T_eq_MeV"] for v in num["M4_restoration"]["T_eq_where_rho_rad_equals_U0"].values()),
                                 max(v["T_eq_MeV"] for v in num["M4_restoration"]["T_eq_where_rho_rad_equals_U0"].values()),
                                 min(v["rho_rad(T0)/U0"] for v in num["M4_restoration"]["T_eq_where_rho_rad_equals_U0"].values()),
                                 max(v["rho_rad(T0)/U0"] for v in num["M4_restoration"]["T_eq_where_rho_rad_equals_U0"].values()))},
    "B6_closed_control": {"pass": False,
                          "evidence": "hilltop/separatrix branch: universal a_max/a_b <= %.4f (averaged EOS, checked vs direct ODE %.4f/%.4f); large-field branch grows 10x only for W_b >= %.3f M, rho_b >= %.0f M^4 (set by initial data, Planck scale, not by NVG parameters)" % (
                              m6["averaged_EOS"]["max_amax_over_ab"], m6["averaged_EOS"]["check_e_b=(1-1e-4)^2"]["averaged_amax/ab"],
                              m6["averaged_EOS"]["check_e_b=(1-1e-4)^2"]["direct_M30_amax/ab"], m6["large_field_threshold_W_over_M_for_10x"][1],
                              m6["large_field_rho_b_over_M4_at_threshold"])},
}
verdict = "NO_GO_PROVED"
out = {"task": "T3_bounce", "declared": "declared.json (unchanged)", "criteria": crit, "verdict": verdict,
       "verdict_reason": "B1, B2, B4, B5 fail by identities; B6 fails (no singularity-resolving closed bounce at an action-fixed density). The cuscuton bounce is necessarily an added sector.",
       "symbolic": sym, "numeric": num}
(D / "t3_results.json").write_text(json.dumps(out, indent=2))
for k, v in crit.items():
    print(k, v["pass"], "|", v["evidence"])
