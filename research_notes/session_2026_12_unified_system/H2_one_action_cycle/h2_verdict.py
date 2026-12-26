#!/usr/bin/env python3
"""Literal application of the PASS/PARTIAL/FAIL rule of BRIEF.md to the variants, from the saved results."""
import json

from common import HERE, save

L = lambda n: json.loads((HERE / n).read_text())  # noqa: E731
f2, f3b, f4, f5, f6b, f3 = (L(n) for n in ("f2_background.json", "f3b_benchmarks.json", "f4_deltaN.json", "f5_low_multipoles.json", "f6b_delta_neff.json", "f3_spectrum.json"))


def background(var):
    rows = [v for k, v in f2["sets"].items() if k.startswith(var + ":")]
    a = all(len(r["six_cycles"]) >= 5 and abs(r["z_eq"] / r["z_eq_target"] - 1) < 1e-3 for r in rows)
    return a, max(r["max_phase_error"] for r in rows)


def penalties(label):
    P = "P=50.82" if label.startswith("C") else "P=40.00"
    return {k: v["sources"][label]["delta_chi2"] for k, v in f5["cases"].items() if k.endswith(P) and "v4_weak" not in k}


B = next(r for r in f4["B_scan"] if r["f"] == 0.2 and r["theta0"] == 3.0)
neff = lambda var, **kw: next(r for r in f6b if r["variant"] == var and all(r.get(k) == v for k, v in kw.items()))["with_phi_quanta"]  # noqa: E731
C = f3["sets"]["C:pd_dovekie_d1"]
rows = {
    "A chi0=0.5 (declared)": dict(bg="A", chi0=0.5, fNL=f4["A:pd_dovekie_d1"]["radiation"]["fNL"], amp=f3b["A chi0=0.5"]["A_s"], how="E_b=%.3g GeV at C=1" % f3b["A chi0=0.5"]["E_b_GeV_at_C1"], neff=neff("A")),
    "B f=0.2 theta0=3.0": dict(bg="B", chi0=0.6, fNL=B["fNL_radiation"], amp=f3b["B f=0.2 theta0=3.0"]["A_s"], how="E_b=%.3g GeV at C=1" % f3b["B f=0.2 theta0=3.0"]["E_b_GeV_at_C1"], neff=neff("B", chi0=0.6)),
    "C m=1e-17": dict(bg="C", chi0=0.5, fNL=f4["C:pd_dovekie_d1"]["radiation"]["fNL"], amp=2.1e-9, how="C=%.0f at E_b=2.2e16 GeV (lower E_b: plateau trap)" % C["C_required_chi0_0.5_fitted"], neff=neff("C")),
}
out = {}
for lab, r in rows.items():
    a, ph = background(r["bg"])
    pen = penalties(lab)
    crit = {"a_cycles_and_z_eq": a, "b_phase": ph < 1e-5, "c_A_s_n_s_at_chi0_below_1": r["chi0"] <= 1 and abs(r["amp"] / 2.1e-9 - 1) < 0.01,
            "d_f_NL": abs(r["fNL"] + 0.9) < 10.2, "e_low_l_penalty_all_sets": max(pen.values()) < 2, "f_delta_N_eff": r["neff"] < 0.17}
    word = "PASS" if all(crit.values()) else ("PARTIAL" if crit["a_cycles_and_z_eq"] and crit["b_phase"] and sum(list(crit.values())[2:]) >= 2 else "FAIL")
    out[lab] = {"criteria": crit, "verdict": word, "phase_error": ph, "f_NL": r["fNL"], "amplitude_closed_by": r["how"], "delta_N_eff": r["neff"],
                "penalties": pen, "max_penalty": max(pen.values())}
    print(lab, word, crit, max(pen.values()), {k: round(v, 2) for k, v in pen.items()})
save("h2_verdict.json", out)
