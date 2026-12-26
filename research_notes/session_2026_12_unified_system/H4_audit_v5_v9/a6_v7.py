"""A6. V7 source: spectrum of chi against the exponent p, delta-N response, reset growth; strong screening."""
import json
from modes import *
OUT = {}
m, phi, _ = settled(X_S); tr = Track(m, phi)
H0_inv_Mpc = math.sqrt(X0 / 3) * E_B**2 / M_PL * 1.563738e38
pivot = 0.05 / H0_inv_Mpc * K0
rows = []
def ns(p):
    a, b = (chi_power(tr, pivot * math.exp(q), p) for q in (-1, 1)); return 1 + math.log(b / a) / 2
for p in (0.9, 0.95, 0.99, 1.0, 1.01067240826303, 1.02, 1.05, 1.1):
    rows.append({"p": p, "n_s": ns(p), "P_chi_pivot": chi_power(tr, pivot, p)}); print(rows[-1], flush=True)
s = float(np.polyfit([r["p"] for r in rows], [r["n_s"] for r in rows], 1)[0])
sP = float(np.polyfit([r["p"] for r in rows], [math.log(r["P_chi_pivot"]) for r in rows], 1)[0])
OUT["spectrum"] = {"rows": rows, "author_n_s_p1": 0.986492744885938, "author_P_p1": 6.522501644936114e-08, "author_P_calibrated": 2.6397102341726405e-07,
    "dn_s_dp": s, "dlnP_dp": sP, "window_in_p_for_n_s_0.9649_pm_0.0042": [1 + (0.9649 + 0.0042 - rows[3]["n_s"]) / s, 1 + (0.9649 - 0.0042 - rows[3]["n_s"]) / s],
    "scale_invariance_reached_at_p": 1 + (1 - rows[3]["n_s"]) / s,
    "pivot_k_over_k0": pivot / K0, "k_over_a_at_our_bounce_in_M_Pl": pivot * E_B**2 / M_PL**2, "at_previous_bounce_in_M_Pl": pivot * E_B**2 / M_PL**2 * math.exp(72.677)}
# delta N
def N_at(mm, phi, rho):
    segs, _ = mm.cycle(phi)
    for st, sol in segs:
        if st != "N": continue
        f = lambda N: math.log(mm.point("N", N, sol.sol(N))["rho"] / rho)
        if f(sol.t[0]) > 0 > f(sol.t[-1]): return brentq(f, sol.t[0], sol.t[-1], xtol=1e-12)
def response(base, phi, mpow, rho, xs, h=0.1):
    v = [N_at(Model(xs, log_r=s, log_m=mpow * s, **base), phi, rho) for s in (-h, h)]
    return (v[1] - v[0]) / (2 * h)
def rho_today(mm, phi, x):
    return mm.rho_of_x(x)
OUT["deltaN"] = {"radiation_rho1e-70": response({}, phi, 0.75, 1e-70, X_S), "matter_rho1e-102": response({}, phi, 0.75, 1e-102, X_S),
                 "matter_equal_scaling": response({}, phi, 1.0, 1e-102, X_S), "today": response({}, phi, 0.75, m.rho_of_x(X0), X_S), "author": [0.25, 0.25, 0.2939, 0.7549]}
print(OUT["deltaN"], flush=True)
def freeze(mm, phi):
    segs, _ = mm.cycle(phi, stop_N=45.0); return float(segs[-1][1].sol(45.0)[0])
OUT["freeze"] = {"phi": freeze(m, phi) % PER, "dphi_dlnc": (freeze(Model(X_S, log_r=.05, log_m=.0375), phi) - freeze(Model(X_S, log_r=-.05, log_m=-.0375), phi)) / 0.1}
# linear system with d ln c_r=1 as source
def modulated(mm, phi, k, N_t):
    segs, _ = run(mm, phi, k, source=True, starts=((0.0, 0.0),))
    t = trace(mm, segs, k)
    return {"zeta_N30": at_N(mm, segs, 30.0, k)["zeta"], "u_N45": at_N(mm, segs, 45.0, k)["u"], "zeta_today": at_N(mm, segs, N_t, k)["zeta"], "zeta_next_bounce": t[-1][2]["zeta"], "max_ham": max(q[2]["ham"] for q in t)}
OUT["linear_modulated_k1e-3"] = modulated(m, phi, 1e-3 * K0, N0)
OUT["linear_modulated_k1"] = modulated(m, phi, K0, N0)
print(OUT["freeze"], OUT["linear_modulated_k1e-3"], flush=True)
# strong screening at the author's V8 points
v8 = json.load(open("/home/user/infosave2007/cuscuton-cycles/verification/research_lqc_cuscuton_v8_data_comparison.json"))
st = []
for r in v8["section1_dark_energy"]["rows"]:
    x0 = 3 * (r["h"] / 2997.92458 / 1.563738e38)**2 * M_PL**2 / E_B**4
    xs = r["x_s_over_x0"] * x0
    base = dict(V_DE=r["V_DE_over_rho_c"], f_mat=r["f_mat"], c_de=r["c_de"])
    mm, ph, h = settled(xs, **base)
    N_t = N_at(mm, ph, mm.rho_of_x(x0))
    k = 1e-3 * math.sqrt(x0 / 3) * math.exp(N_t)
    st.append({"case": r["case"], "x_s_over_x0": r["x_s_over_x0"], "dN_cycle": h[-1][1], "phase_spread_between_cycles": abs(h[-1][0] - h[-2][0]), "author_dN": r["dN_total"], "N_today": N_t, "author_N_today": r["N_today"],
               "dN_dlnc_today": response(base, ph, 0.75, mm.rho_of_x(x0), xs), **modulated(mm, ph, k, N_t)})
    st[-1]["late_over_early_zeta"] = st[-1]["zeta_today"] / st[-1]["zeta_N30"]
    print(st[-1], flush=True)
OUT["strong_screening"] = st
# growth of old chi modes when b returns from about -130 to 0 (author's reset shape 24<phi<31) without damping
json.dump(OUT, open("a6_v7.json", "w"), indent=1)
