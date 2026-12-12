#!/usr/bin/env python3
"""Own calculations for group L (literature and concepts).

A. Takens delay embedding of the Lorenz system: does the measured dimension grow with the
   number of delay coordinates, or does it saturate at the dimension of the attractor?
B. Delay-differential equation (Mackey-Glass): Kaplan-Yorke dimension as a function of the delay.
   This is the correct mathematical statement behind "a delay loop carries many dimensions".
C. Ehrenfest: stability of circular orbits in n spatial dimensions (symbolic).
D. Order-of-magnitude numbers: collider length scale, cosmic time at a given temperature,
   friedmon mass and throat, Bekenstein bound for an electron/proton, species bound,
   naive remnant pair-production exponent, event-horizon volume fraction.
"""
import json, math
import numpy as np
import sympy as sp

out = {}

# ---------------------------------------------------------------- A. Takens / Lorenz
def lorenz_series(n, dt=0.01, skip=5000, seed=1):
    rng = np.random.default_rng(seed)
    s = np.array([1.0, 1.0, 20.0]) + 0.1 * rng.standard_normal(3)
    def f(s):
        x, y, z = s
        return np.array([10.0 * (y - x), x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z])
    xs = np.empty(n + skip)
    for i in range(n + skip):
        k1 = f(s); k2 = f(s + 0.5 * dt * k1); k3 = f(s + 0.5 * dt * k2); k4 = f(s + dt * k3)
        s = s + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        xs[i] = s[0]
    return xs[skip:]

def corr_dim(X, theiler=50, nref=1200, seed=2):
    """Grassberger-Procaccia slope of log C(r) vs log r in the scaling range."""
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.choice(n, size=min(nref, n), replace=False)
    d_all = []
    for i in idx:
        d = np.sqrt(((X - X[i]) ** 2).sum(axis=1))
        mask = np.abs(np.arange(n) - i) > theiler
        d_all.append(d[mask])
    d_all = np.concatenate(d_all)
    d_all = d_all[d_all > 0]
    # scaling range: between the 0.05 % and the 3 % quantile of pair distances
    r_lo, r_hi = np.quantile(d_all, [0.0005, 0.03])
    rs = np.exp(np.linspace(np.log(r_lo), np.log(r_hi), 12))
    C = np.array([(d_all < r).mean() for r in rs])
    slope = np.polyfit(np.log(rs), np.log(C), 1)[0]
    return float(slope)

x = lorenz_series(40000)
lag = 10  # 0.1 time units, about a quarter of the mean oscillation period
takens = {}
for m in range(1, 9):
    N = len(x) - (m - 1) * lag
    X = np.stack([x[j * lag: j * lag + N] for j in range(m)], axis=1)[::4]
    takens[m] = round(corr_dim(X), 3)
out["A_takens_lorenz"] = {
    "system": "Lorenz (sigma=10, rho=28, beta=8/3), observable x(t), delay 0.1",
    "known_attractor_correlation_dimension": 2.05,
    "state_space_dimension_d": 3,
    "takens_sufficient_m": "2d+1 = 7",
    "correlation_dimension_vs_number_of_delays_m": takens,
    "reading": "the estimate grows only until m reaches about 3 and then saturates near 2; adding delays does not add dimensions",
}

# ---------------------------------------------------------------- B. Mackey-Glass, Kaplan-Yorke dimension vs delay
def mackey_glass_ky(tau, h=0.1, k=None, n_delays=600, a=0.2, b=0.1, seed=3):
    N = int(round(tau / h))
    if k is None:
        k = int(min(40, max(8, tau / 3)))
    rng = np.random.default_rng(seed)
    hist = 0.9 + 0.2 * rng.random(N + 1)          # x_{n-N} ... x_n
    T = rng.standard_normal((k, N + 1))             # tangent histories
    Q, _ = np.linalg.qr(T.T); T = Q.T.copy()
    lam = np.zeros(k)
    def step_block(hist, T):
        # advance N steps (one delay); new values depend on values one delay earlier and one step earlier
        newh = np.empty(N + 1); newT = np.empty((k, N + 1))
        xprev = hist[-1]; tprev = T[:, -1].copy()
        newh[0] = xprev; newT[:, 0] = tprev
        for j in range(1, N + 1):
            xd = hist[j - 1]                         # x_{n-N}
            fd = a * xd / (1.0 + xd ** 10)
            dfd = a * (1.0 - 9.0 * xd ** 10) / (1.0 + xd ** 10) ** 2
            xn = xprev + h * (-b * xprev + fd)
            tn = (1.0 - h * b) * tprev + h * dfd * T[:, j - 1]
            newh[j] = xn; newT[:, j] = tn
            xprev = xn; tprev = tn
        return newh, newT
    for _ in range(60):                             # transient
        hist, T = step_block(hist, T)
        Q, _ = np.linalg.qr(T.T); T = Q.T.copy()
    for _ in range(n_delays):
        hist, T = step_block(hist, T)
        Q, R = np.linalg.qr(T.T); T = Q.T.copy()
        lam += np.log(np.abs(np.diag(R)))
    lam = lam / (n_delays * tau)
    lam = np.sort(lam)[::-1]
    cs = np.cumsum(lam)
    j = int(np.max(np.where(cs >= 0)[0])) if np.any(cs >= 0) else -1
    if j < 0:
        ky = 0.0
    elif j + 1 >= len(lam):
        ky = float('nan')                           # not enough exponents
    else:
        ky = (j + 1) + cs[j] / abs(lam[j + 1])
    return dict(tau=tau, cells_in_loop=N, n_exponents=k, n_positive=int((lam > 1e-4).sum()),
                largest_exponent=float(lam[0]), kaplan_yorke_dimension=float(ky))

mg = [mackey_glass_ky(t, n_delays=nd) for t, nd in [(17, 1500), (30, 1000), (60, 600), (100, 400)]]
out["B_mackey_glass_delay_loop"] = {
    "system": "Mackey-Glass dx/dt = 0.2 x(t-tau)/(1+x(t-tau)^10) - 0.1 x(t), Euler step 0.1",
    "results": mg,
    "literature_from_memory": "Farmer 1982 (Physica D 4, 366): KY dimension about 2.1 at tau=17, 3.6 at tau=30, about 10 at tau=100; roughly linear in tau",
    "reading": "the dimension of the attractor of a delay loop grows roughly linearly with the delay; this is a dimension of the state space of the loop, not of physical space",
}

# ---------------------------------------------------------------- C. Ehrenfest
r, L, m_, k_, n = sp.symbols('r L m k n', positive=True)
U = L**2 / (2 * m_ * r**2) - k_ / ((n - 2) * r**(n - 2))        # force k/r^(n-1), n != 2
dU = sp.diff(U, r)
L2 = sp.solve(sp.Eq(dU, 0), L**2)[0]
d2U = sp.simplify(sp.diff(U, r, 2).subs(L**2, L2))
ratio = sp.simplify(d2U * r**n / k_)                              # should be (4 - n)
out["C_ehrenfest"] = {
    "potential": "U_eff = L^2/(2 m r^2) - k/((n-2) r^(n-2)) for a force k/r^(n-1) in n spatial dimensions",
    "second_derivative_at_circular_orbit_times_r^n_over_k": str(ratio),
    "stable_circular_orbits": {str(nn): bool(ratio.subs(n, nn) > 0) for nn in [3, 4, 5, 6]},
    "n_equals_2": "logarithmic potential, U'' > 0: orbits are stable (all orbits bound)",
    "reading": "classical orbits are stable for n < 4 and unstable for n >= 4 (n = 4 marginal). The theorem excludes n > 3 only; n < 3 is excluded by separate, weaker arguments.",
}

# ---------------------------------------------------------------- D. numbers
hbar = 1.054571817e-34; c = 2.99792458e8; G = 6.67430e-11; kB = 1.380649e-23
e = 1.602176634e-19; eps0 = 8.8541878128e-12; me = 9.1093837015e-31; mp = 1.67262192369e-27
alpha = e**2 / (4 * math.pi * eps0 * hbar * c)
lP = math.sqrt(hbar * G / c**3); tP = lP / c; mP = math.sqrt(hbar * c / G)
GeV = 1.602176634e-10
hbarc_GeV_m = hbar * c / GeV

def t_of_T(T_GeV, gstar):
    MP_GeV = mP * c**2 / GeV
    t_nat = 0.301 * MP_GeV / (math.sqrt(gstar) * T_GeV**2)      # in GeV^-1
    return t_nat * hbar / GeV

D = {}
D["planck_time_s"] = tP
D["planck_length_m"] = lP
D["length_probed_hbar_c_over_E_m"] = {"13.6 TeV": hbarc_GeV_m / 13600.0, "1 TeV": hbarc_GeV_m / 1000.0,
                                      "40 TeV (contact-interaction scale)": hbarc_GeV_m / 40000.0}
D["cosmic_time_at_temperature_s"] = {"T = 1 MeV (g*=10.75)": t_of_T(1e-3, 10.75), "T = 100 GeV (g*=106.75)": t_of_T(100.0, 106.75),
                                     "T = 10 TeV (g*=106.75)": t_of_T(1e4, 106.75), "T = 1e16 GeV (g*=106.75)": t_of_T(1e16, 106.75)}
D["gravity_inverse_square_tested_down_to_m"] = 52e-6
D["ratio_gravity_test_to_1e-20_m"] = 52e-6 / 1e-20
m_fried = e / math.sqrt(4 * math.pi * eps0 * G)
D["friedmon"] = {
    "mass_e_over_sqrtG_kg": m_fried, "mass_GeV": m_fried * c**2 / GeV, "mass_over_planck_mass": m_fried / mP,
    "sqrt_alpha": math.sqrt(alpha),
    "throat_radius_m": math.sqrt(alpha) * lP,
    "bekenstein_hawking_entropy_of_throat_nats": math.pi * alpha,
    "ratio_friedmon_mass_to_electron_mass": m_fried / me,
    "electron_charge_to_mass_in_geometric_units_Q_over_M": m_fried / me,
    "reading": "the classical friedmon with charge e has mass about 1.9e-9 kg (1e18 GeV), 2e21 electron masses; an electron has Q/M = 2e21 >> 1 and its Reissner-Nordstrom exterior has no throat and no horizon",
}
E_throat = e / (4 * math.pi * eps0 * (math.sqrt(alpha) * lP) ** 2)
E_schwinger = me**2 * c**3 / (e * hbar)
D["friedmon_schwinger_discharge"] = {"field_at_throat_V_per_m": E_throat, "schwinger_critical_field_V_per_m": E_schwinger,
                                     "ratio": E_throat / E_schwinger,
                                     "reading": "the field at the throat of a charge-e friedmon exceeds the pair-creation field by about 44 orders; quantum mechanically it discharges (Gibbons 1975, from memory)"}
D["bekenstein_bound_nats"] = {
    "electron, R = reduced Compton wavelength": 2 * math.pi,
    "proton, R = 0.84 fm": 2 * math.pi * mp * c * 0.84e-15 / hbar,
    "note": "S <= 2 pi E R / (hbar c); derived for weakly gravitating systems in asymptotically flat space",
}
S_needed = 1e104
MP_GeV = mP * c**2 / GeV
N_species_max = (MP_GeV / 0.000511) ** 2
D["species_bound_at_electron_mass"] = {"N_max = (M_P/m_e)^2": N_species_max, "ln N_max": math.log(N_species_max),
                                       "ln N needed": S_needed, "source": "Dvali 0706.2050: M_P^2 >= N Lambda^2"}
D["naive_remnant_production"] = {
    "boltzmann_exponent_m_e_c2_over_kT_at_300K": me * c**2 / (kB * 300.0),
    "boltzmann_exponent_m_e_c2_over_kT_at_2.725K": me * c**2 / (kB * 2.725),
    "log_number_of_internal_states": S_needed,
    "reading": "if all exp(1e104) internal states coupled universally as independent species, the factor exp(1e104) would beat any Boltzmann or Schwinger suppression (exponent 2e7 at 300 K). The conclusion depends entirely on that 'if'.",
}
D["event_horizon_fraction_LCDM"] = {"event_horizon_Gly": 16.68, "particle_horizon_Gly": 46.14,
                                    "volume_fraction_inside": (16.68 / 46.14) ** 3, "fraction_outside": 1 - (16.68 / 46.14) ** 3,
                                    "inputs_from": "research_notes/session_2026_12_time_thread/verify_horizon/REPORT_RU.md lines 15-18"}
a_H = 1.37e26
D["bag_of_gold_entropy_marolf_scaling"] = {"S ~ (a/l_P)^(3/2) for a = 1.37e26 m": (a_H / lP) ** 1.5,
                                           "throat_area_entropy_nats": math.pi * alpha,
                                           "note": "interior radiation entropy is unbounded by the throat area in classical GR"}
out["D_numbers"] = D

json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
