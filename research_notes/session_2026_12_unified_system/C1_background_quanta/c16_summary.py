"""Edges of the allowed strip in alpha from T_dec, table of passing points, summary."""
from cfit import *
M = json.load(open(HERE/"c6_map.json")); p = json.load(open(HERE/"c11_penalty.json")); c7 = json.load(open(HERE/"c7_chain.json")); out = {"alpha_strip": {}, "passing": {}}
for m in (3e-17, 1e-16, 3e-16, 1e-15, 1e-14, 1e-13, 4e-13):
    f = lambda t: brentq(lambda l: T_dec(m, math.exp(l))-t, math.log(1e-32), math.log(1e-3), xtol=1e-6)
    a, b = math.exp(f(5e-3)), math.exp(f(MASS(m, 2.2e16))); out["alpha_strip"][f"{m:.0e}"] = {"m_GeV": MASS(m, 2.2e16), "alpha_min": a, "alpha_max": b, "decades": math.log10(b/a)}; print(m, out["alpha_strip"][f"{m:.0e}"])
rat = {k: {n: c7[f"{n}:{k}"]["k_l2_next_over_T"]/c7[f"pd_dovekie_d1:{k}"]["k_l2_next_over_T"] for n in FITS} for k in ("1e-15:1e-19", "1e-11:1e-20")}; out["k_over_T_relative_to_main_fit"] = rat; print({k: (min(v.values()), max(v.values())) for k, v in rat.items()})
for k in p["pass"]:
    r = M[k]; out["passing"][k] = {x: r[x] for x in ("m", "alpha", "m_GeV", "T_dec_GeV", "P", "C", "delta", "R0_over_hbar", "N0", "N_cycle", "k_l2_next_over_T", "R_today", "r_shift", "fNL", "S_over_zeta", "dNeff_gravitons_max", "efolds_chi_dominated", "quanta_share_at_decay")}|{"worst_penalty": p["map"][k]["worst"]}
    print(k, " ".join(f"{x}={v:.4g}" for x, v in out["passing"][k].items() if isinstance(v, float)), p["map"][k]["worst"])
json.dump(out, open(HERE/"summary.json", "w"), indent=1, default=float)
