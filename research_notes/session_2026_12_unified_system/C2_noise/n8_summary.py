"""Pass or fail of items (2) and (3) of BRIEF_C for every point, from the result files."""
import json, math, numpy as np
R = lambda f: json.load(open(f)); C = R("n2_class.json"); X = [.2, .3, .5, .8, 1., 1.5, 2., 3., 4., 5., 7., 10.]; sets = sorted(C)
sh = R("n7_sets.json")["sets"]; ref = {(r["m"], r["alpha"], r["set"]): r for r in sh}; base = "pd_dovekie_d1"
def ratios(s, key):   # how r_shift and k/T of a set compare with the main set
    return float(np.mean([ref[p, a, s][key]/ref[p, a, base][key] for p, a in ((1e-14, 1e-20), (1e-11, 1e-20), (1e-12, 1e-18))]))
fx = {s: ratios(s, "k_l2_over_T") for s in sets}; fr = {s: ratios(s, "r_shift") for s in sets}
def cost(s, x2, r, noise=True):
    """interpolated CLASS penalty; between tabulated shifts a quadratic interpolation in r"""
    q = [0., .0151, .1, .1807, .3, .4, .4913]; row = lambda x: [C[s][x][str(z)]["gauss"] for z in q]; at = lambda v: float(np.interp(r, q, v))
    inf = at(row("inf"))
    if not noise or x2 > 20: return inf
    y = [at(row(str(x)))-inf for x in X]; x2 = min(max(x2, .2), 20.); lx = np.log(X+[20.]); ly = np.log(np.maximum(np.array(y+[1e-6]), 1e-6)); return inf+float(np.exp(np.interp(math.log(x2), lx, ly)))
def worst(x2, r, f=True):
    v = {s: cost(s, x2*fx[s], r*(fr[s] if f else 1.)) for s in sets}; w = max(v, key=v.get); v0 = max(cost(s, 1e9, r*(fr[s] if f else 1.)) for s in sets); return v[w], w, v0
if __name__ == "__main__":
    out = {"set_factors_k_over_T": fx, "set_factors_shift": fr, "C": [], "AB": []}; ALT = ("no_bath", "two_photon", "fermions", "septic", "smooth", "fermions+septic", "fermions+smooth", "two_photon+septic", "two_photon+smooth")
    for lab, rows in (("C", R("n1_grid_C.json")), ("AB", R("n6_AB.json"))):
        for r in rows:
            if "fail" in r: out[lab].append(r); continue
            M = r["main"]; w = worst(M["k_l2_over_T"], r["r_shift"], lab == "C"); g = abs(2*{"C": .5, "A": .5, "B": .6}[r.get("variant", "C")]*r["N1"]*1.2*r["fNL_rad"])
            e = {k: r[k] for k in ("variant", "alpha", "m", "E_b", "m_GeV", "T_dec_GeV", "item4", "R_today", "fNL_rad", "S_over_zeta", "r_shift", "C_fit", "delta_fit", "cosine_strength") if k in r}
            e.update(k_l2_over_T=M["k_l2_over_T"], factors_l2_l3_l10_l100=[M[f"factor_l{l}"] for l in (2, 3, 10, 100)], penalty=w[0], penalty_without_noise=w[2], worst_set=w[1], item2=w[0] < 2, rms_vacuum=M["rms_vacuum"], rms_massless=M["rms_massless_vacuum"], rms_thermal=M["rms_thermal"], rms_total=M["rms_total"], n_long=M["n_long"], item3=M["rms_total"] < .05,
                     dlnAs_spread=g*M["rms_total"], alternatives={k: r[k]["rms_total"] for k in ALT if k in r}); out[lab].append(e)
            print(lab, r.get("variant", ""), "%g %.3g T=%.3g it4=%d R=%.3f r=%.3f x2=%.3g f2=%.3g pen=%.2f (%.2f) %s | vac %.2g th %.2g As %.2g it3=%d |" % (r["m"], r["alpha"], r["T_dec_GeV"], r["item4"], r["R_today"], r["r_shift"], M["k_l2_over_T"], M["factor_l2"], w[0], w[2], w[1], M["rms_vacuum"], M["rms_thermal"], g*M["rms_total"], e["item3"]), " ".join("%s %.2g" % (k, r[k]["rms_total"]) for k in ALT if k in r))
    json.dump(out, open("n8_summary.json", "w"), indent=0)
