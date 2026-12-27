"""Late energy release with the fastest rate allowed by the exclusion principle, limits re-read by eye, and the builder's declared rule taken literally.
Rate bound for a sphere, in units of the width: outgoing N fill every state once.  Shell part 4/(g R min(1,g/v)); broad part (g>1) from the flux E^4/(8 pi^2) per area up to E=1.5 g: 11 g^2/R; plus the builder's law with escape 3 times faster.
Limits: 'meson' = hadronic curve (0.03 TeV, uu) only to 50 s and leptonic afterwards, because N lighter than 1.88 GeV gives no nucleons (points of 2 and 7 GeV at M_N=m/4); 'hadronic' = whole curve; 'leptonic' = tau or e pairs, whichever is weaker."""
import os, json, math
import numpy as np
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..", "D3_clumps"); H = json.load(open(os.path.join(D, "d3_halos.json")))["points"]; C = json.load(open(os.path.join(D, "d6_clump_decay.json")))
LT = np.array([.1, .3, 1., 3., 10., 50., 100., 1e3, 1e4, 1e5, 1e6, 1e12]); HAD = np.array([1e-6, 5e-9, 3e-10, 1e-10, 6e-11, 4e-11, 4e-12, 2e-14, 3e-15, 6e-15, 1e-14, 1.2e-14]); LEP = np.array([1., 1e-4, 1e-6, 7e-7, 5e-7, 1e-6, 1e-6, 4e-9, 1e-9, 5e-11, 5e-12, 1e-13]); MES = np.where(LT <= 50, HAD, LEP)
lim = lambda t, c: np.exp(np.interp(np.log(t), np.log(LT), np.log(c)))
def law(g, R, v, kind):
    X = g*R*(min(1., g/v) if v else 1.); b = .32*g*(1+math.log(1+R/math.sqrt(max(g, 1.))))/R if g > .3 else 0.
    if kind == "central": return min(max(1., math.sqrt(g)), 1/(1+X)+b)
    return min(max(1., math.sqrt(g)), 4/(4+X)+3*b+(11*g*g/R if g > 1 else 0.))
def allowed(g, R, v, tG, Trh, c, kind):
    l = np.linspace(0, 14, 3000); M = np.exp(-l); e = np.array([law(g*x*x, R/x, v*x if v else None, kind) for x in M]); t = tG*np.concatenate([[0], np.cumsum((1/e[1:]+1/e[:-1])/2*np.diff(l))]); T = np.geomspace(.3, 1e6, 300); L = lambda q: np.interp(np.log(q), np.log(t+1e-300), M, right=0.); inj = L(T)-L(3*T); a = lim(T, c)/(.75*Trh)/np.maximum(inj, 1e-300); j = int(np.argmin(a)); return float(a[j]), float(T[j]), float(np.interp(-.5, -M, t))
out = []
for h, c in zip(H, C):
    tG, Trh = c["one_over_Gamma_s"], c["T_dec_GeV"]; f = h["generations"][0]; obj = {"cusp": (f["y_delta_over_m"]*.05**-.75, .05*f["R_m"], f["v"]*.05**.25)}
    for q in h["generations"][:14:2]: obj["halo+%d" % q["efold"]] = (q["y_delta_over_m"], q["R_m"], q["v"])
    r = dict(m_GeV=h["m_GeV"], label=h["label"], T_dec_GeV=Trh); hard = h["m_GeV"] > 20
    for n, (g, R, v) in obj.items(): r[n] = {k: dict(zip(("allowed_share", "t_s", "half_life_s"), allowed(g, R, v, tG, Trh, L, kind))) for k, L, kind in (("leptonic", LEP, "bound"), ("meson", MES, "bound"), ("hadronic", HAD, "bound"), ("meson_central", MES, "central"))}
    main = "hadronic" if hard else "meson"; r["limit_used"] = main
    r["excess_published_cusp"] = {k: .004/r["cusp"][k]["allowed_share"] for k in ("leptonic", "meson", "hadronic", "meson_central")}
    r["min_allowed_share_any_halo"] = {k: min(r[n][k]["allowed_share"] for n in obj) for k in ("leptonic", "meson", "hadronic")}
    # isothermal halo at the last epoch, no surviving substructure: mass share denser than generation -j is exp(-1.5 j)
    last = h["generations"][-1]["efold"]; q = [(math.exp(-1.5*(last-g["efold"])), allowed(g["y_delta_over_m"], g["R_m"], g["v"], tG, Trh, HAD if hard else MES, "bound")[0], g["efold"]) for g in h["generations"]]; b = max(q, key=lambda z: z[0]/z[1]); r["isothermal_profile_excess"] = dict(excess=b[0]/b[1], share=b[0], generation=b[2])
    # the declared rule, literally: published share times 0.01, fastest rate of the builder, factor 10
    cu = [x for x in c["clumps"] if "cusp" in x["name"]][0]["fast_and_conservative_share"]; G = c["global"]; r["literal_rule_builder_numbers"] = dict(weak=cu["margin_weak"], strong=cu["margin_strong"], used="strong" if h["m_GeV"] > 5 else "weak", time_shift_over_limit=[G["half_time_change_percent_fast"]/10, G["half_time_change_percent"]/10]); z = r["literal_rule_builder_numbers"]; z["violated"] = bool(z[z["used"]] > 10 or z["time_shift_over_limit"][0] > 10); z["violated_if_hadronic_everywhere"] = bool(z["strong"] > 10)
    out.append(r); p = lambda d: {k: float("%.2g" % v) for k, v in d.items()}
    print("%.3g %s" % (r["m_GeV"], r["label"]), "cusp half-life %.2g s, excess at published share" % r["cusp"][main]["half_life_s"], p(r["excess_published_cusp"]), "min allowed", p(r["min_allowed_share_any_halo"]), "isothermal", p(r["isothermal_profile_excess"]), "literal", z["violated"], z["violated_if_hadronic_everywhere"])
print("violated by the literal rule:", sum(r["literal_rule_builder_numbers"]["violated"] for r in out), "hadronic everywhere:", sum(r["literal_rule_builder_numbers"]["violated_if_hadronic_everywhere"] for r in out)); json.dump(out, open(os.path.join(HERE, "v6_late.json"), "w"), indent=0)
