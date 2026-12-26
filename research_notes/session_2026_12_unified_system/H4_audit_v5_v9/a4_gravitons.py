"""A4. Relic gravitons on the own background, scaling with E_b and T_reh, comparison with group K."""
import json
from modes import *
m, phi, _ = settled(X_S); tr = Track(m, phi)
DN = (8 / 7) * (11 / 4)**(4 / 3) * 53.375 * (3.91 / 106.75)**(4 / 3)
lg = np.arange(-24, 10) / 12
res = [graviton(tr, 10.0**e) for e in lg]
n = np.array([r[0] for r in res])
def charge(mm):
    segs, _ = mm.cycle(phi, stop_N=30.0); y = segs[-1][1].sol(30.0); return math.exp(y[2] + 120)
def T_reh(mm):
    segs, _ = mm.cycle(phi, stop_N=30.0); s = segs[-1][1]
    f = lambda N: (lambda b: b["rr"] / b["rho"] - 0.5)(mm.point("N", N, s.sol(N)))
    lo = s.t[0]; N = brentq(f, lo, 30.0); b = mm.point("N", N, s.sol(N))
    return (30 * b["rr"] / (math.pi**2 * 106.75))**0.25 * 2.2e16
Q = charge(m)
spec = 2 * HBAR * 10.0**(4 * lg) * n / (2 * math.pi**2) / Q
dN = DN * float(np.trapezoid(spec, lg * math.log(10)))
half = DN * float(np.trapezoid(spec[::2], lg[::2] * math.log(10)))
check = {f"k={10.0**e:.3g}": graviton(tr, 10.0**e, 100.0, 200.0)[0] / graviton(tr, 10.0**e)[0] - 1 for e in (-1.5, -0.5, 0.0, 0.3)}
rows = []
for c in (3e-11, 1e-10, 3e-10, 1e-9, 3e-9, 1e-8, 3e-8, 8e-8):
    mm = Model(X_S, log_r=math.log(c / 3e-8)); T = T_reh(mm)
    rows.append({"c_r": c, "T_reh_GeV": T, "dNeff": dN * Q / charge(mm)})
x = np.log([r["dNeff"] for r in rows])[::-1]; T = np.log([r["T_reh_GeV"] for r in rows])[::-1]
lim = lambda cap: float(np.exp(np.interp(math.log(cap), x, T)))
slope = float(np.polyfit(np.log([r["T_reh_GeV"] for r in rows[2:7]]), np.log([r["dNeff"] for r in rows[2:7]]), 1)[0])
f03 = lim(0.3)
out = {"dNeff_benchmark": dN, "dNeff_half_grid": half, "author": 0.0077, "peak_k_over_a_bounce": float(10**lg[spec.argmax()]),
       "last_point_over_peak": float(spec[-1] / spec.max()), "wronskian_error_max": max(r[1] for r in res), "depth_check_relative": check,
       "rows": rows, "T_min_cap_0.3": f03, "author_T_min_0.3": 2.7e9, "ACT_cap": 2.86 + 0.26 - 3.044, "T_min_ACT_2sigma": lim(2.86 + 0.26 - 3.044), "author_ACT": 7.4e9,
       "dlnN_dlnT": slope,
       "scaling": {"law": "dNeff ~ E_b^(16/3) T_reh^(-4/3), so T_min ~ E_b^4 cap^(-3/4) at fixed shape near the bounce",
                   "remark": "declared.json wrote the exponent 8/3 for E_b; that was wrong: hbar_eff=(E_b/M)^4 gives 4 and (rho_c/rho_reh)^(1/3) gives 4/3",
                   "K_bound_at_3.2e16": [1.0e10, 1.5e10], "K_rescaled_to_2.2e16": [1.0e10 * (2.2 / 3.2)**4, 1.5e10 * (2.2 / 3.2)**4],
                   "V8_rescaled_to_3.2e16": f03 * (3.2 / 2.2)**4},
       "k": (10.0**lg).tolist(), "n": n.tolist(), "rho_GW_over_rho_r": spec.tolist()}
json.dump(out, open("a4_gravitons.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("k", "n", "rho_GW_over_rho_r")}, indent=1))
