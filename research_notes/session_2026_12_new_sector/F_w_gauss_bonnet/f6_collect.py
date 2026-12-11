#!/usr/bin/env python3
"""F_w_gauss_bonnet: collect the step results into summary.json with the verdicts against declared.json."""
import json
import math
from pathlib import Path

D = Path(__file__).parent
J = lambda n: json.loads((D / n).read_text())  # noqa: E731
f1, f2, f3, f3c, f4, f5, f5b = J("f1_symbolic.json"), J("f2_kinetic_mixing.json"), J("f3_static.json"), J("f3c_series.json"), J("f4_matter.json"), J("f5_cosmo.json"), J("f5b_cs2_checks.json")

Zt = f2["Z_table"]
toy = f2["BianchiI_toy"]
dec = f3["decoupling_limit"]
interior = f3["interior_runs"]
n_melt = sum(1 for v in interior.values() for r in v if r.get("stop") == "melt q=0")
n_runs = sum(len(v) for v in interior.values())
q_stops = [r["q_stop"] for v in interior.values() for r in v if "q_stop" in r]
u_stops = [r["u_stop"] for v in interior.values() for r in v if "u_stop" in r and r["u_stop"] < 1e3]
kick = J("f3d_kick.json")
kick_rows = [r for v in kick.values() for r in v]
kick_stats = {"runs": len(kick_rows), "reach_melt": sum(1 for r in kick_rows if r["stop"] == "melt q=0"),
              "end_at_D=0 (deviation below tracking)": sum(1 for r in kick_rows if r["stop"] == "D=0 singular point"),
              "q_at_D=0_range": [min(r["q_stop"] for r in kick_rows if r["stop"] == "D=0 singular point"), max(r["q_stop"] for r in kick_rows if r["stop"] == "D=0 singular point")],
              "end_at_B->0_or_r->0 (deviation above tracking)": sum(1 for r in kick_rows if r["stop"] != "D=0 singular point")}

c8 = {}
for host in ("TW99", "Bridge8"):
    h = f4[host]
    d1 = h["dip_local_centre_formula"]["s=1.0"]
    c8[host] = {
        "D_percent_s=1 at 2/2.8/4 n0": [d1[k]["D_percent"] for k in ("2.0", "2.8", "4.0")],
        "needed_percent": [d1[k]["needed_percent"] for k in ("2.0", "2.8", "4.0")],
        "shortfall_factor_vs_lower_edge": [d1[k]["shortfall_factor_vs_lower_edge"] for k in ("2.0", "2.8", "4.0")],
        "D_percent_s=4": [h["dip_local_centre_formula"]["s=4.0"][k]["D_percent"] for k in ("2.0", "2.8", "4.0")],
        "R2_plus_gate_percent_s=1": [d1[k]["D_percent_added_to_T4_R2"] for k in ("2.0", "2.8", "4.0")],
        "any_inside_corridor_s=1": any(d1[k]["inside_corridor"] for k in d1),
        "GR": {k: h["GR"][k] for k in ("M_max_refined", "R_1p4_km")},
        "modified_TOV": {k: {kk: v[kk] for kk in ("delta_M_max_Msun", "M_max_mod", "delta_R_1p4_fixed_M_km")} for k, v in h["modified_TOV"].items()},
    }

rad = f5["fate_of_tracking_branch"]
s1_rad = [v for k, v in rad.items() if k.startswith("radiation") and k.endswith("s=1.0")][0][0]
s1_dust = [v for k, v in rad.items() if k.startswith("dust") and k.endswith("s=1.0")][0][0]

criteria = {
    "C1": {"result": "FAIL",
           "detail": "exact: the Friedmann constraint is 3H^2/kappa = rho_m + Wdot^2/2 + U - 24 H^3 fdot, so at H = 0 it demands rho_m + Wdot^2/2 + U = 0; no flat-FLRW bounce for any f(W) GB and any s. "
                     f"Tracking branch (radiation, s = 1): W grows (GB < 0), H^2/H_GR^2 = {[x for x in s1_rad['samples'] if abs(x['x']-1) < 0.05][0]['H^2/x']:.3f} at rho = rho_c, "
                     f"expansion never stops up to rho = {s1_rad['x_end']:.0f} rho_c; no T_max."},
    "C2": {"result": "FAIL",
           "detail": "matter side: GB = -(4/3) kappa^2 rho (rho + 3p) < 0 inside matter, W grows, the collapsing matter never melts; homogeneous dust on the tracking branch keeps collapsing "
                     f"(H^2/H_GR^2 = {[x for x in s1_dust['samples'] if abs(x['x']-1) < 0.05][0]['H^2/x']:.3f} at rho_c, no turnaround up to {s1_dust['x_end']:.0f} rho_c). "
                     "Vacuum side: decoupling melt at u = sqrt(2/s) (r = "
                     + ", ".join(f"{dec[m]['s=1.0']['r_melt_km']:.2f} km for {m}" for m in ("3 Msun", "10 Msun", "1e6 Msun"))
                     + f"; s = 1), naive residual mass M' = M(1 - sqrt(s/2)) = {1 - math.sqrt(0.5):.3f} M -> singular Schwarzschild-de Sitter centre. With backreaction the tracking branch exists only as an "
                       "asymptotic series for s^2 u^3 <~ 1e-3; inside the horizon the homogeneous mode is tachyonic (proper rate 1/(s u ell)); "
                     f"{n_runs} direct integrations (3 masses x 4 values of s x 3 starts): {n_melt} reach the melt, W grows instead (q_stop = {min(q_stops):.2f}..{max(q_stops):.2f}) and the "
                     f"solutions end at a singular point at u = {min(u_stops):.3f}..{max(u_stops):.2f} that depends on the starting radius. "
                     f"With deviations of both signs from the O(z)-improved tracking value ({kick_stats['runs']} runs): {kick_stats['reach_melt']} reach the melt; "
                     f"deviation below tracking -> partial melting only (w^2 = {kick_stats['q_at_D=0_range'][0]:.2f}..{kick_stats['q_at_D=0_range'][1]:.2f}) and the singular surface D = 0."},
    "C3": {"result": "FAIL",
           "detail": "static corrections are negligible and flat space is exact at M = 0: delta A/A = (4/3) s^2 u^3, delta B = 6 s^2 u^3 "
                     f"(Earth surface {f3['exterior_corrections']['Earth surface']['dA/A (s=1)']:.1e}, 10 Msun light ring {f3['exterior_corrections']['10 Msun light ring']['dA/A (s=1)']:.1e}); "
                     "but by the declared rule C3 fails because the W = W0 exterior is unstable (C4-c): "
                     f"growth time {Zt['Earth surface']['s=1.0']['growth_time_s']:.1e} s at the Earth surface."},
    "C4": {"result": "FAIL",
           "detail": "a (tensor, FLRW): PASS, G_T = 1/kappa + 8 H fdot, F_T = 1/kappa + 8 fddot verified directly, corrections ~ s^2 x^3. "
                     f"b (scalar, FLRW with matter): G_S > 0 but c_s^2 = 1 + (4/3) Hdot/H^2 = {f5b['radiation h=-2']} (radiation), {f5b['dust h=-3/2']} (dust): gradient instability "
                     "(pipeline reproduces the vacuum f(G) value 1 + 2 Hdot/H^2 exactly). "
                     f"c (kinetic matrix on Weyl backgrounds): V_eff = 1 - Z, Z = 8 kappa f'^2 GB = 8 s^2 u^2/eps_kin, eps_kin = {f2['constants']['eps_kin']:.2e}; "
                     f"Z = {Zt['Earth surface']['s=1.0']['Z']:.1e} (Earth surface), {Zt['Sun surface']['s=1.0']['Z']:.1e} (Sun surface), {Zt['horizon 10 Msun']['s=1.0']['Z']:.1e} (10 Msun horizon); "
                     f"healthy only for u < {f2['constants']['u_threshold_Z=1_for_s=1']:.1e}; three derivations agree (Bianchi-I Hessian, graviton exchange, static ODE linearisation) and the exact "
                     f"Bianchi-I dynamics shows the runaway (fitted rate {toy['unhealthy_Z=3']['fitted_growth_rate']:.0f} vs predicted {toy['unhealthy_Z=3']['predicted_growth_rate_m/sqrt(Z-1)']:.0f}). "
                     f"d (microscopic): 4 ell^2 dd(w^2) = {f2['microscopic']['4 ell^2 delta(w^2)/L^2 for L = 1 fm']:.1e} in a nucleus."},
    "C5": {"result": "PASS", "detail": f"|c_T^2 - 1| ~ {f5['today']['|c_T^2-1| ~ |8 kappa (fddot - H fdot)| ~ 2 s^2 (H0 ell)^6 O(1)']:.0e} today (W pinned, g_today = {f5['today']['g_today_s=1']:.1e})."},
    "C6": {"result": "PASS", "detail": f"delta H/H = -7.5 s^2 x^3 = {f5['BBN_delta_H_over_H_s=1']:.2e} at T = 1 MeV (background only; the perturbative instability of C4-b is counted under C4)."},
    "C7": {"result": "PASS",
           "detail": "no number fitted to data; s >= 1 is derived (existence and stability of the de Sitter core), s = 1 is a convention (threshold of existence); "
                     "the invariant (GB) and f ~ W^2 are structural choices. No value of s in the scan {0.5, 1, 2, 4} rescues C1-C4, C8."},
    "C8": {"result": "FAIL",
           "detail": "sign right (W and m_omega grow with density), size far too small: D = "
                     + "/".join(f"{x:.4f}" for x in c8["TW99"]["D_percent_s=1 at 2/2.8/4 n0"]) + " percent (TW99, s = 1) vs needed 0.38-1.13/0.58-1.74/0.36-1.09; with the NVG mixing (T4 R2) added: "
                     + "/".join(f"{x:.3f}" for x in c8["TW99"]["R2_plus_gate_percent_s=1"]) + f". M_max shift {c8['TW99']['modified_TOV']['gate_only, s=1.0']['delta_M_max_Msun']:+.4f} Msun (TW99), "
                     f"{c8['Bridge8']['modified_TOV']['gate_only, s=1.0']['delta_M_max_Msun']:+.4f} (Bridge8); R(1.4) shift {1e3*c8['TW99']['modified_TOV']['gate_only, s=1.0']['delta_R_1p4_fixed_M_km']:+.2f} m, "
                     f"{1e3*c8['Bridge8']['modified_TOV']['gate_only, s=1.0']['delta_R_1p4_fixed_M_km']:+.2f} m: harmless, repairs nothing."},
    "C9": {"result": "FAIL",
           "detail": "vacuum core W = 0: m_eff^2 = lambda W0^2 (g - 1) >= 0 for s >= 1 and f'(0) = 0 (no kinetic mixing): the 880 MeV tachyon is removed (massless at s = 1 in exact de Sitter). "
                     "But (i) with baryons W = 0 is still impossible (vector energy ~ W^-2), (ii) any state with W != 0 in a Weyl field has Z >> 1: the W = W0 exterior is unstable "
                     f"(growth time {Zt['Earth surface']['s=1.0']['growth_time_s']:.1e} s at the Earth surface, {Zt['horizon 10 Msun']['s=1.0']['growth_time_s']:.1e} s at a 10 Msun horizon)."},
}
summary = {
    "candidate": "F: -(xi/2) W^2 GB coupling (eta = 2 xi), xi = s lambda W0^2 ell^4/24, primary s = 1",
    "verdict": "FAIL (C1, C2, C3, C4, C8, C9 fail; C5, C6, C7 pass)",
    "criteria": criteria,
    "C8_numbers": c8,
    "interior_runs_with_kicks_of_both_signs": kick_stats,
    "bridge_variable": "on Schwarzschild GB ell^4/12 = u^2 exactly, tracking w^2 = 1 - s u^2/2: the anchor-map variable u appears by itself; in matter g = -(s/2) x (x + 3p/rho_c)",
    "general_no_go": {
        "bounce": "any canonical scalar with U >= 0 coupled as f(W) GB: no H = 0 at positive density in flat FLRW",
        "kinetic_mixing": "a gate that melts W at ell^4 GB ~ 1 over a field range W0 needs f' ~ rho_c ell^4/W0, hence Z = 8 kappa f'^2 GB ~ (lambda W0^2 ell^2) x ell^4 GB ~ 1e38 x ell^4 GB",
        "sign": "V_eff = 1 + 64 kappa f'^2 [(kappa rho)^2/6 - E_ij E^ij]: mixing is healthy in homogeneous matter and ghost-like in vacuum tidal fields; F'' > 0 cannot be stable in both",
    },
    "unverified": ["arXiv/INSPIRE blocked (HTTP 403): literature quoted from memory",
                   "Horndeski formula for F_S with matter (De Felice-Tsujikawa 2012) from memory; cross-checked: quintessence limit, vacuum f(G) value 1 + 2 Hdot/H^2, minisuperspace Hessian",
                   "no independent verifier has recomputed these numbers",
                   "EOS feedback of the heavier omega not propagated through TOV (bounded)"],
}
(D / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print(json.dumps(summary, indent=1, default=float))
