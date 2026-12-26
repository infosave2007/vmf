#!/usr/bin/env python3
"""N1. Can chi (kinetic factor F=exp(2b(phi)) of V7) be the phase of a condensate W exp(i theta)?

Uses the V7 background and vacuum spectrum of cuscuton-cycles (read only).
Units: M_Pl=1, densities in E_b^4, times in M_Pl/E_b^2 unless said otherwise.
"""
import json, math, os, sys
sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/home/user/infosave2007/cuscuton-cycles/verification")
import research_lqc_cuscuton_v7_origin_structure as v7
import research_lqc_cuscuton_v6_full_cycle as v6

MPL, EB, W0, LAM, QPHI = 2.435e18, 2.2e16, 0.859, 1.05, 0.911059371
out = {}
ref = v6.reference_cycle(); scales = v7.physical_scales(ref)
model = v7.Background(ref); trace, end = model.full()
HB = v7.HBAR                       # (E_b/M_Pl)^4
delta = json.load(open("/home/user/infosave2007/cuscuton-cycles/verification/research_lqc_cuscuton_v7_origin_structure.json"))["section2_spectrum"]["kinetic_exponent_shift_delta"]

# 1. range of W/f=exp(b)
phis = np.linspace(0, 40, 400001)
bb = np.array([v7.kinetic_factor(p, delta) for p in phis[::20]])
out["W_over_f"] = {"b_min": float(bb[:, 0].min()), "decades_of_W": float(-bb[:, 0].min()/math.log(10)),
                   "b_at_freeze_23.646": v7.kinetic_factor(23.646, delta)[0], "b_at_freeze_V4": v7.kinetic_factor(21.4871, delta)[0]}

# 2. target-space embedding: dphi^2+f^2 e^{2b} dtheta^2 as valley W=f e^b(phi) of a flat plane times a line
slope = np.abs(bb[:, 1])*np.exp(bb[:, 0]); i = slope.argmax()
q = v7.WELL*(math.pi/v7.PERIOD)**2*(1+delta)
out["embedding"] = {"max_dW_dphi_over_f": float(slope[i]), "at_phi": float(phis[::20][i]),
   "gaussian_estimate_sqrt(2q/e)": math.sqrt(2*q/math.e),
   "f_max_exact_embedding_MPl": float(1/slope[i]),
   "f_max_kinetic_term_changed_below_10pct_MPl": float(math.sqrt(0.1)/slope[i]),
   "note": "valley kinetic term (W_phi)^2 phidot^2/2 must be absorbed in dphi^2; a surface of revolution exists only if |dW/dphi|<=1"}

# 3. along the contraction: radial mass over H, and b'^2 v^2 (rate of W) over radial mass
rows = []
for br, sg, y in trace:
    if sg > 0: continue
    b = model.background(y, br, sg); be, bp, _ = v7.kinetic_factor(y[0], delta)
    rows.append((y[0] % 40, y[5], abs(b["H"]), be, abs(bp*b["v"]), b["rho"], b["x"] if "x" in b else np.nan))
R = np.array(rows)
u = MPL/EB**2                      # GeV^-1 per time unit
def lock(f_GeV, lam=LAM):
    m = math.sqrt(2*lam)*f_GeV*np.exp(R[:, 3])*u        # radial mass in units E_b^2/M_Pl
    ok = R[:, 2] > 0
    rate = np.maximum(R[:, 2], R[:, 4])
    # range of phi where chi modes of the thermal spectrum leave the vacuum: use |V| scaling part, all contraction points
    r = m/rate
    frac = float((r > 1).mean())
    j = r.argmin()
    # last contraction efold region: where well is active (phi>36)
    w = R[:, 0] > 37
    return {"min_m_over_rate": float(r.min()), "at_phi": float(R[j, 0]), "at_b": float(R[j, 3]),
            "m_over_rate_at_phi>37_min": float(r[w].min()), "value_at_b=-1": float(np.interp(1, -R[::-1][:, 3][R[::-1][:,0]>30], r[::-1][R[::-1][:,0]>30]))}
out["radial_mode"] = {name: lock(f) for name, f in (("W0", W0), ("1e15_GeV", 1e15), ("0.1_MPl", 0.1*MPL))}

# 4. amplitude: pivot and total variance k0 .. thermal cut
k0 = ref["k0"]; piv = v7.K_PIVOT/scales["k0_inv_Mpc"]*k0
Ppiv = v7.chi_power(piv, delta, trace, end, model)[1]
# shortest mode that left the vacuum: grid up to k/a ~ H at bounce
ms = np.geomspace(1, 1e24, 13); Pg = []
for m in ms:
    try: Pg.append(v7.chi_power(m*k0, delta, trace, end, model)[1])
    except Exception as e: Pg.append(np.nan)
Pg = np.array(Pg)
kmax = math.log(1/ (k0))           # ln(k/k0) at k/a = 1 (E_b^2/M_Pl) on the bounce slice
good = np.isfinite(Pg)
grid = np.linspace(0, math.log(1e24), 2000)
logP = np.interp(grid, np.log(ms[good]), np.log(Pg[good]))
tot = np.trapezoid(np.exp(logP), grid)
ns_ = (math.log(Pg[4]/Pg[3])/math.log(ms[4]/ms[3])) if good[3] and good[4] else -0.035
extra = 0.0
dpiv, dtot = math.sqrt(Ppiv), math.sqrt(tot)
out["amplitude"] = {"P_chi_pivot": Ppiv, "delta_chi_pivot_MPl": dpiv, "delta_chi_pivot_GeV": dpiv*MPL,
   "k_over_k0": ms.tolist(), "P_grid": [None if not np.isfinite(p) else float(p) for p in Pg],
   "ln_kmax_over_k0_at_k/a=E_b^2/MPl": kmax, "rms_total_k0_to_1e24k0_MPl": dtot, "rms_total_GeV": dtot*MPL,
   "H_max_GeV": EB**2/MPL/math.sqrt(12), "delta_chi_pivot_over_Hmax": dpiv*MPL/(EB**2/MPL/math.sqrt(12))}

# 5. phase with f=W0 and smallest f; P ~ hbar_eff = (E_b/M_Pl)^4 at fixed shape, so delta chi ~ E_b^2
dG, tG = dpiv*MPL, dtot*MPL
AS = 2.1e-9
need_theta = 4*math.sqrt(AS)       # zeta = (1/4) dln c_r/dtheta * dtheta, with O(1) coupling
out["phase"] = {"theta_rms_pivot_f=W0": dG/W0, "windings_pivot_f=W0": dG/W0/(2*math.pi), "theta_rms_total_f=W0": tG/W0,
   "correlator_exponent_theta^2_f=W0": (dG/W0)**2,
   "f_min_no_wrap_GeV_at_Eb=2.2e16": tG/math.pi, "f_min_formula": "f_min[GeV] = %.3e*(E_b/2.2e16)^2 (rms total = pi)" % (tG/math.pi),
   "f_min_pivot_only_GeV": dG/math.pi,
   "f_max_from_A_s_with_unit_coupling_GeV": dG/need_theta, "f_max_from_A_s_MPl": dG/need_theta/MPL,
   "coupling_kappa_needed_at_f_min": need_theta/(dG/(tG/math.pi)),
   "E_b_max_for_f=W0_GeV": EB*math.sqrt(math.pi*W0/tG),
   "E_b_min_for_f=W0_unit_coupling_GeV": EB*math.sqrt(need_theta*W0/dG),
   "f_over_fmin_for_W0": W0/(tG/math.pi)}
# 6. condensate must exist when it modulates reheating; NVG phase is not light
Tpk, Treh = 1.20153913520905e14, 4.145372144083619e10
HGeV = EB**2/MPL
out["other_exclusions"] = {"T_peak_over_W0": Tpk/W0, "T_reh_over_W0": Treh/W0, "f_min_unmelted_GeV_T_peak": Tpk,
   "m_theta_gauged_GeV": QPHI*W0, "m_theta_SevenTheorems_GeV": 0.967,
   "H_today_GeV": 1.44e-42, "m_theta/H_today": QPHI*W0/1.44e-42}
rm = out["radial_mode"]["1e15_GeV"]["min_m_over_rate"]
f_heavy1, f_heavy10 = 1e15/rm, 1e16/rm
# condensate with constant modulus (the literal NVG potential): conformal-vacuum estimate P=hbar (k/a_b)^2/(4 pi^2)
Pconst = HB*(piv)**2/(4*math.pi**2)
out["constant_modulus_control"] = {"P_chi_pivot_estimate": Pconst, "ratio_to_V7": Pconst/Ppiv, "n_s": 3.0,
   "note": "k/a measured at the bounce that starts the current cycle; without W(phi) the phase has a blue spectrum"}
out["radial_lower_bounds_f_GeV"] = {"m_radial>rate": f_heavy1, "m_radial>10_rate": f_heavy10, "lambda_L": LAM, "scaling": "f ~ lambda_L^(-1/2)"}
fmin = max(tG/math.pi, Tpk, f_heavy1); fmax = out["embedding"]["f_max_kinetic_term_changed_below_10pct_MPl"]*MPL
out["window_f"] = {"lower_GeV": fmin, "upper_GeV": fmax, "upper_exact_embedding_GeV": out["embedding"]["f_max_exact_embedding_MPl"]*MPL,
                   "decades": math.log10(fmax/fmin), "ratio_lower_to_W0": fmin/W0}
# 7. is there any E_b for which f=W0 works? wrap: E_b<Eb1; A_s with unit coupling: E_b>Eb2; condensate unmelted at the radiation peak: T_peak=c E_b<W0
Eb1, Eb2, Eb3 = out["phase"]["E_b_max_for_f=W0_GeV"], out["phase"]["E_b_min_for_f=W0_unit_coupling_GeV"], W0*EB/Tpk
out["any_E_b_for_f=W0"] = {"no_wrap_needs_below_GeV": Eb1, "A_s_needs_above_GeV": Eb2, "unmelted_needs_below_GeV": Eb3, "gap_factor": Eb2/Eb3,
   "H_max_at_those_E_b_GeV": [e*e/MPL/math.sqrt(12) for e in (Eb2, Eb1)], "phase_mass_in_NVG_GeV": [0.7826, 0.967], "conclusion": "empty: needs above 7.8e6 and below 1.6e2 GeV; and the NVG phase mass exceeds H_max there, so it is not light"}
json.dump(out, open(HERE/"n1_condensate_phase.json", "w"), indent=1); print(json.dumps(out, indent=1))
