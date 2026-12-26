"""chi_0=0.1 and 1.0 with own quanta at the solved C; the weakest smooth shape (ln F step of 8 units) and the 6-unit step over m; derivative step for B; numbers of the builder's files against the claims."""
from joint import *
from v3_pen import pen
out = {}; sv = lambda: json.dump(out, open("v8_extra.json", "w"), indent=1, default=float)
for c0, C, P in ((.1, 4200., 43.7), (1., 66., 46.7)):
    T = Track(48.5); g = [C*.93, C, C*1.07]; q = [charge(modes(T, T.lnF(C=x, dl=.0095), KS), KS) for x in g]; qf = lambda x: float(np.interp(x, g, q))
    U, I, r = joint("pd_dovekie_d1", 1e-13, 1e-20, qf, C, P, c0); r["cycles"] = len([x for x in chain(U, I) if x != "trap"]); out[f"chi0={c0}"] = r; print(c0, r, flush=True); sv()
for lab, x in (("lnF8", .0202+2*Q1), ("w6", .0262+2*Q1)):
    for m in (1e-16, 1e-15, 3e-15, 1e-14, 3e-14, 1e-13):
        P, U, I, _ = background(FITS["pd_dovekie_d1"], m, 1e-20, x*HB, 49.); d = dn(U, I); row = {"P": P, "r_shift": d["r_shift"], "pen_pd_d1_fsky0.86": pen("pd_d1", d["r_shift"], .86), "pen_pd_d1_fsky1": pen("pd_d1", d["r_shift"], 1.)}
        for f in ("pd_pantheonplus_d03", "pd_dovekie_d03"):
            try: P, U, I, _ = background(FITS[f], m, 1e-20, x*HB, 49.); row["closes_"+f] = "trap" not in chain(U, I, 3)
            except ValueError: row["closes_"+f] = False
        out[f"{lab}:{m:.0e}"] = row; print(lab, m, row, flush=True); sv()
U, I = tune(FITS["pd_dovekie_d1"], Eb=2.637e15, al=1e-20, R0=1.375*(2.637e15/MPL)**4, chi0=.6, f=.2, m=2.714e-11)
out["B_step"] = {str(e): dn(U, I, e) for e in (.02, .01, .005, .0025)}; print({k: (v["r_shift"], v["N1"]) for k, v in out["B_step"].items()}); sv()
out["pen"] = {"A .4910": pen("pd_d1", .4910, .86), "B .1807": pen("pd_d1", .1807, .86), "B .1807 fsky1": pen("pd_d1", .1807, 1.), "C m=1e-12 .4289": pen("pd_d1", .4289, .86), "C m=1e-10 .488": pen("pd_d1", .488, .86)}; print(out["pen"])
B = "../C1_background_quanta/"; mx = 0; om = 0; bad = []
for fn in ("c7_chain.json", "c17_pass_chain.json"):
    for k, r in json.load(open(B+fn)).items():
        if r.get("cycles") != 5: bad.append(k)
        else: mx = max(mx, *r["phase_change"]); om = max(om, abs(r["late"]["Omega_m_ratio"]-1), abs(r["late"]["z_eq_ratio"]-1))
M = json.load(open(B+"c6_map.json")); out["files"] = dict(max_phase_change=mx, max_om_zeq=om, not_five=bad, failed_map=[k for k, r in M.items() if "fail" in r], n_map=sum("P" in r for r in M.values()), chi_alone={k: len(v["chi_alone"]["trapped_fits"]) for k, v in json.load(open(B+"c15_shapes_closing.json")).items()}, with_grav={k: v["with_gravitons"]["trapped_fits"] for k, v in json.load(open(B+"c15_shapes_closing.json")).items()}, passing=json.load(open(B+"c11_penalty.json"))["pass"], mmax=json.load(open(B+"c11_penalty.json"))["m_max_alpha_1e-20"], pen15={k: json.load(open(B+"c15_shapes_closing.json"))[k]["m1e-13"]["worst_penalty"] for k in json.load(open(B+"c15_shapes_closing.json"))}); print(json.dumps(out["files"], indent=0)); sv()
