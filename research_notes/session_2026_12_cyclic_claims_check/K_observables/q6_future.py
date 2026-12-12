#!/usr/bin/env python3
"""Q6: how long does the dark-energy era last on a pure exponential slope, and what does a fixed duration of 19.85 e-folds require?
Same background as q5_thawing.py (8 pi G = 1, H0 = 1, Omega_m = 0.315).
Two definitions of the end of the era:
 (E1) total density falls to x_s = 1e-3 of today's (the quoted screening scale x_s = 1e-3 x_today, where the turnaround is placed);
 (E2) a cliff: the potential is cut to zero/negative at a field distance D from today's value (free function).
The dark-energy era is counted from matter/dark-energy equality, ln(1/a_eq) = 0.26 e-folds before today."""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import q5_thawing as t

out = {}
N_eq_ago = -math.log((t.OM/(1 - t.OM))**(1/3))
out['efolds_since_matter_DE_equality'] = N_eq_ago
target_future = 19.85 - N_eq_ago
out['future_efolds_needed_for_19.85'] = target_future
rows = []
for lam in (0.2, 0.255, 0.3, 0.4, 0.5, 0.594, 0.67, 0.8, 1.0, 1.2, 1.4):
    V0 = t.solve_V0(lam)
    N_max = min(200.0, 1.3*math.log(1e3)/lam**2 + 25.0)
    s, rhs = t.integrate(lam, V0, N_end=N_max)

    def rho_ratio(N):
        ph, x = s.sol(N)
        rm = 3*t.OM*math.exp(-3*N); rr = 3*t.OR*math.exp(-4*N)
        V = V0*math.exp(-lam*ph)
        H2 = (rm + rr + V)/(3 - 0.5*x*x)
        return 3*H2/3.0     # rho/rho_today, rho_today = 3 H0^2 = 3
    f = lambda N: math.log(rho_ratio(N)) - math.log(1e-3)
    try:
        N_end = brentq(f, 0.0, N_max)
    except ValueError:
        N_end = None
    ph_t, x_t = s.sol(target_future); ph0, x0 = s.sol(0.0)
    rows.append(dict(lam=lam, w0=float(t.obs(lam, V0, np.array([0.0]))['w'][0]),
                     E1_future_efolds=N_end, E1_total_DE_efolds=(N_end + N_eq_ago) if N_end else None,
                     E2_field_distance_D=float(ph_t - ph0), rho_ratio_then=float(rho_ratio(target_future))))
    rows[-1]['E1_analytic_ln1000_over_lam2'] = math.log(1e3)/lam**2
    print(rows[-1])
out['rows'] = rows
# slope for which E1 gives exactly 19.85 e-folds
def g(lam):
    V0 = t.solve_V0(lam)
    s, _ = t.integrate(lam, V0, N_end=25.0)
    ph, x = s.sol(target_future)
    rm = 3*t.OM*math.exp(-3*target_future)
    V = V0*math.exp(-lam*ph)
    H2 = (rm + V)/(3 - 0.5*x*x)
    return math.log(H2) - math.log(1e-3)
lam_star = brentq(g, 0.3, 1.2, xtol=1e-6)
out['lam_for_E1_equal_19.85'] = lam_star
# sensitivity: d(DeltaN)/d(lam)
out['E1_DeltaN_sensitivity'] = 'DeltaN ~ ln(1e3)/lam^2: dlnDeltaN/dlnlam = -2; a 1% change of the slope moves DeltaN by 2% (0.4 e-folds)'
out['Hubble_time_Gyr_h0.674'] = 977.8/67.4
json.dump(out, open('q6_future.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
