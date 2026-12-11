#!/usr/bin/env python3
"""The cosmic event horizon as the ring's 'third sink' and its conflict with the next lap.

Regimes (c = 1, distances in Gly, times in Gyr):
  R1  LCDM (Planck 2018): eternal acceleration, true event horizon.
  R2  DESI DR2 CPL (w0 = -0.752, wa = -0.86) extrapolated, flat: dark energy fades.
  R3  same + slight closure Omega_K = -0.002: fades, turns around, recollapses.
For each: when acceleration ends, whether an event horizon exists (finite remaining
conformal time), how much of today's observable universe already lies beyond it, the
Gibbons-Hawking entropy of the horizon, turnaround/crunch, and whether light emitted today
comes back (the 'delay line').  Output: horizon_sink_regimes.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp

H0_GYR = 67.4 / 977.792          # km/s/Mpc -> 1/Gyr
OMEGA_R = 9.1e-5
L_P_GLY = 1.616255e-35 / 9.4607e24
LN2 = math.log(2.0)


def make_model(om, ok, w0, wa):
    ode = 1.0 - om - ok - OMEGA_R

    def f_de(a):
        return a ** (-3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * (1.0 - a))

    def w_de(a):
        return w0 + wa * (1.0 - a)

    def h2(a):
        return H0_GYR**2 * (OMEGA_R / a**4 + om / a**3 + ok / a**2 + ode * f_de(a))

    def acc(a):  # (d^2a/dt^2)/a
        return H0_GYR**2 * (-OMEGA_R / a**4 - 0.5 * om / a**3
                            - 0.5 * (1.0 + 3.0 * w_de(a)) * ode * f_de(a))
    return h2, acc, ode, w_de


def analyse(name, om, ok, w0, wa, t_max=2.0e5):
    h2, acc, ode, w_de = make_model(om, ok, w0, wa)
    res = {"Omega_m": om, "Omega_k": ok, "w0": w0, "wa": wa, "Omega_DE": ode}
    # past: age and particle horizon
    age = quad(lambda a: 1.0 / (a * math.sqrt(h2(a))), 1e-12, 1.0, limit=400)[0]
    chi_ph = quad(lambda a: 1.0 / (a * a * math.sqrt(h2(a))), 1e-12, 1.0, limit=400)[0]
    res["age_Gyr"] = age
    res["particle_horizon_comoving_Gly"] = chi_ph
    # future: integrate a(t), conformal distance chi(t) = int dt / a
    def rhs(t, y):
        a, adot, chi = y
        return [adot, acc(a) * a, 1.0 / a]
    y0 = [1.0, math.sqrt(h2(1.0)), 0.0]
    def crunch(t, y):
        return y[0] - 1e-3
    crunch.terminal, crunch.direction = True, -1
    def runaway(t, y):
        return y[0] - 1e6
    runaway.terminal, runaway.direction = True, 1
    sol = solve_ivp(rhs, (0.0, t_max), y0, events=[crunch, runaway], rtol=1e-10, atol=1e-12,
                    dense_output=True, max_step=50.0)
    t = sol.t
    a, adot, chi = sol.y
    qacc = np.array([acc(x) for x in a])
    sign_change = np.where(np.diff(np.sign(qacc)) < 0)[0]
    res["acceleration_ends_at"] = (
        {"t_from_now_Gyr": float(t[sign_change[0]]), "a": float(a[sign_change[0]])}
        if len(sign_change) else "never (within integration)")
    turn = np.where(np.diff(np.sign(adot)) < 0)[0]
    if len(turn):
        res["turnaround"] = {"t_from_now_Gyr": float(t[turn[0]]), "a_max": float(a[turn[0]])}
    if sol.t_events[1].size:
        res["a_reaches_1e6_at_Gyr"] = float(sol.t_events[1][0])
    if sol.t_events[0].size:
        res["crunch_t_from_now_Gyr"] = float(sol.t_events[0][0])
        res["conformal_distance_light_travels_now_to_crunch_Gly"] = float(chi[-1])
    else:
        res["conformal_distance_by_end_of_integration_Gly"] = float(chi[-1])
        res["integration_end_Gyr"] = float(t[-1])
        # does chi converge? compare last two decades
        k1 = np.searchsorted(t, t[-1] / 10.0)
        res["chi_growth_last_decade_Gly"] = float(chi[-1] - chi[k1])
    # event horizon (remaining conformal time) estimate via a-integral where H stays > 0
    if "turnaround" not in res:
        if wa == 0.0 and w0 < -1.0 / 3.0:
            chi_eh = quad(lambda x: 1.0 / (x * x * math.sqrt(h2(x))), 1.0, np.inf, limit=800)[0]
            res["event_horizon_comoving_Gly"] = chi_eh
        else:
            res["event_horizon_comoving_Gly"] = "none: the conformal distance keeps growing (matter domination)"
    res["total_conformal_distance_bang_to_end_Gly"] = chi_ph + float(chi[-1])
    return res, sol


out: dict = {}
r1, _ = analyse("LCDM", 0.315, 0.0, -1.0, 0.0)
r2, _ = analyse("DESI_CPL_flat", 0.319, 0.0, -0.752, -0.86)
r3, sol3 = analyse("DESI_CPL_closed", 0.319, -0.002, -0.752, -0.86)

# R1 numbers: fraction of observable universe already beyond the event horizon; horizon entropy
chi_eh, chi_ph = r1["event_horizon_comoving_Gly"], r1["particle_horizon_comoving_Gly"]
r1["fraction_of_observable_volume_inside_event_horizon"] = (chi_eh / chi_ph) ** 3
r1["redshift_of_event_horizon_today"] = None
h2_1, _, _, _ = make_model(0.315, 0.0, -1.0, 0.0)
# z at which comoving distance = chi_eh
def chi_of_z(z):
    return quad(lambda a: 1.0 / (a * a * math.sqrt(h2_1(a))), 1.0 / (1 + z), 1.0)[0]
lo, hi = 0.0, 20.0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if chi_of_z(mid) < chi_eh else (lo, mid)
r1["redshift_of_event_horizon_today"] = 0.5 * (lo + hi)
r1["GH_entropy_event_horizon_now_kB"] = math.pi * chi_eh**2 / L_P_GLY**2
ode = 0.685
r_dS = 1.0 / (H0_GYR * math.sqrt(ode))
r1["de_Sitter_radius_Gly"] = r_dS
r1["GH_entropy_asymptotic_kB"] = math.pi * r_dS**2 / L_P_GLY**2
r1["sink_capacity_left_kB"] = r1["GH_entropy_asymptotic_kB"] - r1["GH_entropy_event_horizon_now_kB"]

# R3: closed space circumference; does today's light circle the universe before the crunch?
ok = -0.002
r_curv_now = 1.0 / (H0_GYR * math.sqrt(-ok))      # comoving curvature radius (a0 = 1)
r3["comoving_curvature_radius_Gly"] = r_curv_now
r3["circumference_Gly"] = 2 * math.pi * r_curv_now
if "conformal_distance_light_travels_now_to_crunch_Gly" in r3:
    r3["light_from_today_laps_around_universe_before_crunch"] = (
        r3["conformal_distance_light_travels_now_to_crunch_Gly"] / r3["circumference_Gly"])
    r3["light_from_big_bang_laps_before_crunch"] = r3["total_conformal_distance_bang_to_end_Gly"] / r3["circumference_Gly"]
    r3["light_from_today_reaches_antipode"] = (
        r3["conformal_distance_light_travels_now_to_crunch_Gly"] >= math.pi * r_curv_now)

out["R1_LCDM_eternal_acceleration"] = r1
out["R2_DESI_flat_fading_dark_energy"] = r2
out["R3_DESI_closed_recollapse"] = r3

# entropy production by atoms (stars + dust) vs sink capacity
out["entropy_budget_kB"] = {
    "atoms_stars_dust_radiation_total": 2.4e87,
    "black_holes": 3.1e104,
    "event_horizon_now": r1["GH_entropy_event_horizon_now_kB"],
    "event_horizon_asymptotic": r1["GH_entropy_asymptotic_kB"],
    "sink_left_over_atom_output": r1["sink_capacity_left_kB"] / 2.4e87,
}

path = Path(__file__).with_suffix(".json")
path.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
print(json.dumps(out, indent=1, default=str))
