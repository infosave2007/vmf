#!/usr/bin/env python3
"""Adversarial re-check of inventory C1 / C2 (Bridge8 held-out verdict, I(J0737A)). Writes only refute_check.json here.
Run: cd /home/user/vmf && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=verification .venv-research/bin/python -B <this file>"""
import json, math, time
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import chi2 as CHI2
import nvg_heldout_joint_likelihood_audit as HL
import nvg_forward_band_propagation_audit as FB
import nvg_two_condensate_unified_audit as law2
import nvg_unified_calibration_envelope_probe as b6

OUT = Path(__file__).resolve().parent / "refute_check.json"
T0 = time.time(); R = {}
def save(): OUT.write_text(json.dumps(R, indent=1, default=float))
HC3 = law2.HBAR_C ** 3

# 1. Bridge8 from the author's module vs frozen record
p = b6.calibrate_envelope_point(0.16, 0.62, 60.0, zeta_rmf=0.0165)
ref = json.loads(Path("verification/nvg_unified_primary_gate_pairing_results.json").read_text())
wf = ref["stage_a_widened_primary_gate"]["winner_frozen_params"]; fz = p.to_frozen_dict()
R["frozen_max_rel_dev"] = max(abs(fz[k] - wf[k]) / max(abs(wf[k]), 1e-30) for k in wf)
R["author_gate_winner"] = {k: ref["stage_a_widened_primary_gate"]["winner"][k] for k in ("M_max_Msun", "R_1_4_km", "Lambda_1_4")}

# 2. own beta table on a DIFFERENT grid (x 0.1..9, 180/decade), continuation upward/downward from n0
xs = np.logspace(-1, math.log10(9.0), int(180 * math.log10(90)) + 1)
i0 = int(np.argmin(abs(xs - 1))); res = {}; g = None
for i in range(i0, len(xs)):
    b = law2.solve_beta_point(p, float(xs[i] * p.n0_fm3), g); g = (b["W_MeV"], b["Phi_s_MeV"], b["A0_MeV"]); res[i] = b
g = (res[i0]["W_MeV"], res[i0]["Phi_s_MeV"], res[i0]["A0_MeV"])
for i in range(i0 - 1, -1, -1):
    b = law2.solve_beta_point(p, float(xs[i] * p.n0_fm3), g); g = (b["W_MeV"], b["Phi_s_MeV"], b["A0_MeV"]); res[i] = b
rows = [res[i] for i in range(len(xs))]
n = np.array([r["n_fm3"] for r in rows]); e = np.array([r["eps_MeV_fm3"] for r in rows]); P = np.array([r["P_MeV_fm3"] for r in rows])

# 3. S_2(0.10) by the prereg definition, Richardson (as HL.RMF.esym), plus closed form
def EA(d, nf=0.10):
    nn = nf * HC3
    return law2.solve_zero_t_state(p, 0.5 * (1 - d) * nn, 0.5 * (1 + d) * nn)["eps"] / nn - p.M_N
D = lambda h: (EA(h) - 2 * EA(0) + EA(-h)) / h ** 2
S2_rich = 0.5 * (4 * D(0.02) - D(0.04)) / 3
S2_cf = law2.symmetry_energy_at_density(p, 0.10)["S_total_MeV"]
EPNM = law2.solve_zero_t_state(p, 0.0, 0.10 * HC3)["eps"] / (0.10 * HC3) - p.M_N
R["nuclear"] = {"S2_rich": S2_rich, "S2_closed": S2_cf, "EPNM_0p10": EPNM}
save()

# 4. evaluate_table (same producer, defaults = TW99's)
ev = HL.evaluate_table(n, e, P, S2_0p10=S2_rich, EPNM_0p10=EPNM, fields=None, n0_fm3=p.n0_fm3, rotation=True, label="B8_refute")
lk = ev["likelihood"]["primary_rotation"]
ct = lk["chi2_terms"]
R["bridge8"] = {"M_max": ev["stars"]["M_max"], "R14": ev["stars"]["R_of_M"]["1.4"], "R144_static": ev["stars"]["R_of_M"]["1.44"],
                "predictions": lk["predictions"], "chi2_terms": ct, "chi2": lk["chi2"], "p": lk["p_chi2_nu"], "z_PIT": lk["z_PIT"],
                "z_simple": lk["z_simple"], "crust_match": ev["crust_match"],
                "no_J0614": {"chi2": ev["likelihood"]["sensitivity_no_J0614"]["chi2"], "p": ev["likelihood"]["sensitivity_no_J0614"]["p_chi2_nu"]}}
c6 = lk["chi2"] - ct["Mmax"] - ct["Lt"]
R["bridge8"]["no_gate_terms"] = {"chi2": c6, "nu": 6, "p": float(CHI2.sf(c6, 6))}
c5 = c6 - ct["R144"]
R["bridge8"]["no_gate_terms_no_J0614"] = {"chi2": c5, "nu": 5, "p": float(CHI2.sf(c5, 5))}
c_star = sum(ct[k] for k in ("R207", "R134", "R1418", "R144"))
R["bridge8"]["radii_only_4"] = {"chi2": c_star, "p": float(CHI2.sf(c_star, 4))}
c_nuc = ct["S2"] + ct["EPNM"]
R["bridge8"]["nuclear_only_2"] = {"chi2": c_nuc, "p": float(CHI2.sf(c_nuc, 2))}
save(); print("B8 done", time.time() - T0, flush=True)

# 5. TW99 through the same producer (defaults); same crust/rotation flags
tw = HL.evaluate_model("TW99")
tl = tw["likelihood"]["primary_rotation"]
R["TW99"] = {"chi2": tl["chi2"], "p": tl["p_chi2_nu"], "z_PIT": tl["z_PIT"], "crust": tw["crust"], "S2": tw["nuclear"]["S2_0p10"],
             "R144_static": tw["stars"]["R_of_M"]["1.44"], "pred_R144_rot": tl["predictions"]["R144"]}
save(); print("TW99 done", time.time() - T0, flush=True)

# 6. crust sensitivity: author polytropic crust (p_match 1.5, Gamma 1.35) static R(1.44) and R(1.4) for Bridge8 and TW99
def static_R(eos, M_t, p_surf):
    f = lambda lp: FB.solve_tov_tidal(eos, math.exp(lp), p_surf=p_surf, const="codata", max_step=0.05)[0] - M_t
    lp = brentq(f, math.log(10.0), math.log(200.0), xtol=1e-10)
    return FB.solve_tov_tidal(eos, math.exp(lp), p_surf=p_surf, const="codata", max_step=0.05)
tabB = {"n_fm3": n, "eps": e, "P_cons": P, "P_author": P, "x": n / p.n0_fm3}
m = HL.build_rmf("TW99"); sat = m.saturation(); tt = m.build_table(0.1, 12.0, 250)
tabT = {"n_fm3": tt["n_fm3"], "eps": tt["eps"], "P_cons": tt["P_cons"], "P_author": tt["P_cons"], "x": tt["n_fm3"] / sat["n0"]}
cr = {}
for lab, tab in (("Bridge8", tabB), ("TW99", tabT)):
    for crust, ps in (("sly", 1e-9), ("author", 1e-4)):
        eos, _ = FB.build_eos(tab, crust=crust, match="eps", pressure="consistent")
        cr[f"{lab}|{crust}"] = {"R144": static_R(eos, 1.44, ps)[1], "R14": static_R(eos, 1.4, ps)[1]}
R["crust_sensitivity_static"] = cr
save(); print("crust done", time.time() - T0, flush=True)

# 7. own Hartle slow-rotation I for J0737A (M = 1.338185) + Breu-Rezzolla 2016 universal relation
KC, MS = 1.32383e-6, 1.4766250  # MeV/fm^3 -> km^-2 ; Msun in km
def star_I(eos, Pc, p_surf=1e-9):
    def rhs(r, v):
        mm, Pp, w, K = v
        if Pp <= p_surf: return [0, 0, 0, 0]
        eps = eos.eps_dedp(Pp)[0] * KC; pk = Pp * KC
        el = 1.0 / (1 - 2 * mm / r)
        dP = -(eps + pk) * (mm + 4 * math.pi * r ** 3 * pk) * el / r ** 2
        dnu = 2 * (mm + 4 * math.pi * r ** 3 * pk) * el / r ** 2
        # j = exp(-nu/2) sqrt(1-2m/r): use j_raw with nu_raw(0)=0 -> scale-free in (w, phi); carry ln j via K/(r^4 j)
        return [4 * math.pi * r * r * eps, dP / KC, None, None]
    # integrate with explicit nu
    def rhs2(r, v):
        mm, Pp, nu, w, K = v
        if Pp <= p_surf: return [0] * 5
        eps = eos.eps_dedp(Pp)[0] * KC; pk = Pp * KC
        el = 1.0 / (1 - 2 * mm / r)
        dnu = 2 * (mm + 4 * math.pi * r ** 3 * pk) * el / r ** 2
        dP = -(eps + pk) * 0.5 * dnu
        j = math.exp(-nu / 2) * math.sqrt(1 - 2 * mm / r)
        phi = K / (r ** 4 * j)
        dK = 16 * math.pi * r ** 4 * (eps + pk) * el * j * w
        return [4 * math.pi * r * r * eps, dP / KC, dnu, phi, dK]
    ev_ = lambda r, v: v[1] - p_surf; ev_.terminal = True; ev_.direction = -1
    r0 = 1e-5
    s = solve_ivp(rhs2, (r0, 60.0), [0, Pc, 0, 1.0, 0.0], method="DOP853", rtol=1e-10, atol=1e-14, max_step=0.02, events=[ev_])
    mm, _, nu, w, K = s.y[:, -1]; Rr = s.t[-1]
    j = math.exp(-nu / 2) * math.sqrt(1 - 2 * mm / Rr)
    phi = K / (Rr ** 4 * j)
    # physical normalisation: j(R)=1 -> J = R^4 phi /6 (phi invariant under j rescaling)
    J = Rr ** 4 * phi / 6.0; Om = w + 2 * J / Rr ** 3; I_km3 = J / Om
    return mm / MS, Rr, I_km3
def I_block(tab, lab):
    eos, _ = FB.build_eos(tab, crust="sly", match="eps", pressure="consistent")
    f = lambda lp: star_I(eos, math.exp(lp))[0] - 1.338185
    lp = brentq(f, math.log(10.0), math.log(150.0), xtol=1e-9)
    M, Rk, Ik = star_I(eos, math.exp(lp))
    Icgs = Ik * 1e15 * (2.99792458e10 ** 2) / 6.67430e-8
    C = M * MS / Rk; Mg = M * MS
    Ibar_BR = 0.8134 / C + 0.2101 / C ** 2 + 0.003175 / C ** 3 - 0.0002717 / C ** 4  # Breu & Rezzolla 2016 (from memory)
    I_BR = Ibar_BR * Mg ** 3 * 1e15 * (2.99792458e10 ** 2) / 6.67430e-8
    I_LS = 0.237 * (M * 1.98841e33) * (Rk * 1e5) ** 2 * (1 + 4.2 * M / Rk + 90 * (M / Rk) ** 4)
    return {"M": M, "R_km": Rk, "C": C, "I_own_1e45": Icgs / 1e45, "I_BreuRezzolla_1e45": I_BR / 1e45, "I_LattimerSchutz_1e45": I_LS / 1e45,
            "rel_own_vs_BR": Icgs / I_BR - 1, "rel_own_vs_LS": Icgs / I_LS - 1}
R["I_J0737A"] = {"Bridge8": I_block(tabB, "B8")}
save()
R["I_J0737A"]["TW99"] = I_block(tabT, "TW99")
m = HL.build_rmf("NL3"); sat = m.saturation(); tt = m.build_table(0.1, 12.0, 250)
R["I_J0737A"]["NL3"] = I_block({"n_fm3": tt["n_fm3"], "eps": tt["eps"], "P_cons": tt["P_cons"], "P_author": tt["P_cons"], "x": tt["n_fm3"] / sat["n0"]}, "NL3")
R["wall_s"] = time.time() - T0
save(); print("all done", R["wall_s"], flush=True)
