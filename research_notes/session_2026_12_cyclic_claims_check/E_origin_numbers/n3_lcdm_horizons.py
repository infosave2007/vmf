"""N3: round-trip light table (static) and proper LCDM horizons. Also used by N2."""
import json, math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import common as K


def E(a, Om=K.Omega_m, Or=K.Omega_r, OL=None, Ok=0.0):
    if OL is None:
        OL = 1.0 - Om - Or - Ok
    return math.sqrt(Or / a**4 + Om / a**3 + Ok / a**2 + OL)


def horizons(H0=K.H0, Om=K.Omega_m, Or=K.Omega_r):
    f_eta = lambda a: 1.0 / (a * a * E(a, Om, Or))
    f_t = lambda a: 1.0 / (a * E(a, Om, Or))
    # particle horizon: split integral for accuracy
    chi_p = sum(quad(f_eta, lo, hi, epsabs=0, epsrel=1e-11, limit=400)[0]
                for lo, hi in [(0, 1e-6), (1e-6, 1e-3), (1e-3, 1.0)])
    chi_e = quad(f_eta, 1.0, np.inf, epsabs=0, epsrel=1e-11, limit=400)[0]
    age = sum(quad(f_t, lo, hi, epsabs=0, epsrel=1e-11, limit=400)[0]
              for lo, hi in [(0, 1e-6), (1e-6, 1e-3), (1e-3, 1.0)])
    D = K.c / H0
    return chi_p * D, chi_e * D, age / H0, f_eta, f_t, D


def main():
    out = {"inputs": K.summary()}
    # ---------- static table ----------
    static = {}
    rows = [("brain 15 cm", 0.15, "1 ns", 4.4e26),
            ("Earth 12740 km", 1.2740e7, "0.085 s", 5.1e18),
            ("Milky Way 1e5 ly", 1e5 * K.ly, "2e5 yr", 69000),
            ("Laniakea 520 Mly (literature diameter, from memory)", 5.2e8 * K.ly, "1 Gyr", 13.8),
            ("Laniakea 500 Mly (to get exactly 1 Gyr)", 5.0e8 * K.ly, "1 Gyr", 13.8),
            ("event horizon 16.7 Gly taken as size", 16.7 * K.Gly, "33.4 Gyr", 0.41),
            ("event horizon, diameter 33.4 Gly (same convention as other rows)", 33.4 * K.Gly, "-", None),
            ("observable universe 93 Gly", 93 * K.Gly, "186 Gyr", 0.074)]
    for name, L, tclaim, nclaim in rows:
        t = 2 * L / K.c
        n = K.AGE / t
        static[name] = {"L_m": L, "round_trip_s": t, "round_trip_yr": t / K.yr,
                        "cycles_in_13.8_Gyr": n, "claimed_time": tclaim, "claimed_cycles": nclaim,
                        "ratio_recomputed_over_claimed": (n / nclaim) if nclaim else None}
    out["static_table"] = static
    # real ages of the objects, for the "13.8 Gyr for everything" assumption
    out["static_table_with_real_ages"] = {
        "Earth (4.54 Gyr)": 4.54 * K.Gyr / (2 * 1.2740e7 / K.c),
        "human brains (3e5 yr, Homo sapiens)": 3e5 * K.yr / (2 * 0.15 / K.c),
        "one brain, 80 yr life": 80 * K.yr / (2 * 0.15 / K.c),
        "Milky Way disc (about 13 Gyr)": 13.0 / 0.2 * 1e3,
    }

    # ---------- proper LCDM ----------
    chi_p, chi_e, age, f_eta, f_t, D = horizons()
    lc = {"age_Gyr": age / K.Gyr,
          "particle_horizon_comoving_Gly": chi_p / K.Gly,
          "event_horizon_comoving_Gly": chi_e / K.Gly,
          "hubble_radius_Gly": D / K.Gly,
          "total_conformal_span_Gly": (chi_p + chi_e) / K.Gly}
    # (a) round trip that starts today: out at eta0 -> reflected at eta0 + chi -> back at eta0 + 2 chi <= eta_inf
    chi_rt = chi_e / 2.0
    lc["a_max_comoving_distance_for_round_trip_started_today_Gly"] = chi_rt / K.Gly
    # redshift at which we see today an object at comoving distance chi
    def chi_of_z(z):
        return quad(f_eta, 1.0 / (1 + z), 1.0, epsabs=0, epsrel=1e-11)[0] * D
    z_rt = brentq(lambda z: chi_of_z(z) - chi_rt, 1e-4, 20)
    z_e = brentq(lambda z: chi_of_z(z) - chi_e, 1e-4, 50)
    lc["redshift_today_of_round_trip_limit"] = z_rt
    lc["redshift_today_of_event_horizon"] = z_e
    # cosmic time needed for a round trip to comoving distance chi (signal starts today)
    def t_of_conformal_advance(deta):
        # find a1: int_1^a1 da/(a^2 E) * D = deta ; then t = int_1^a1 da/(a E) / H0
        # integrate in x = ln a to keep quad well behaved
        ge = lambda x: math.exp(x) * f_eta(math.exp(x))
        gt = lambda x: math.exp(x) * f_t(math.exp(x))
        g = lambda la: quad(ge, 0.0, la, epsabs=0, epsrel=1e-11, limit=400)[0] * D - deta
        la1 = brentq(g, 1e-12, 40, xtol=1e-15, rtol=1e-13)
        a1 = math.exp(la1)
        return quad(gt, 0.0, la1, epsabs=0, epsrel=1e-11, limit=400)[0] / K.H0, a1
    rt_times = {}
    for name, chi in [("1e5 ly (galaxy scale, bound, no expansion inside)", 1e5 * K.ly),
                      ("260 Mly (Laniakea radius)", 2.6e8 * K.ly),
                      ("520 Mly (Laniakea diameter)", 5.2e8 * K.ly),
                      ("1 Gly", 1.0 * K.Gly), ("4 Gly", 4.0 * K.Gly), ("6 Gly", 6.0 * K.Gly),
                      ("8 Gly", 8.0 * K.Gly), ("8.3 Gly", 8.3 * K.Gly)]:
        t, a1 = t_of_conformal_advance(2 * chi)
        rt_times[name] = {"static_round_trip_Gyr": 2 * chi / K.c / K.Gyr,
                          "LCDM_round_trip_Gyr": t / K.Gyr, "scale_factor_at_return": a1,
                          "ratio_LCDM_over_static": t / (2 * chi / K.c)}
    lc["round_trip_started_today_to_comoving_distance"] = rt_times
    # (b) volume fractions
    lc["fraction_of_observable_comoving_volume_inside_event_horizon"] = (chi_e / chi_p) ** 3
    lc["fraction_beyond_event_horizon"] = 1 - (chi_e / chi_p) ** 3
    lc["fraction_inside_round_trip_limit"] = (chi_rt / chi_p) ** 3
    lc["fraction_beyond_round_trip_limit"] = 1 - (chi_rt / chi_p) ** 3
    # past round trips: number of full there-and-back trips possible since the Big Bang over comoving chi
    lc["past_round_trips_since_big_bang"] = {
        "comoving radius = event horizon 16.7 Gly": chi_p / (2 * chi_e),
        "comoving radius = particle horizon 46.1 Gly": 0.5,
        "comoving radius = round-trip limit 8.34 Gly": chi_p / (2 * chi_rt)}
    lc["largest_comoving_radius_with_one_full_round_trip_in_whole_history_Gly"] = (chi_p + chi_e) / 2 / K.Gly
    # future number of round trips across "event horizon radius": light sent today reaches chi_e only at t = infinity
    lc["future_round_trips_to_event_horizon"] = "0 (one-way arrival only at t = infinity)"
    # sensitivity H0 = 70, Om = 0.3
    H0b = 70e3 / K.Mpc
    Orb = 2.4728e-5 / 0.7**2 * (1 + 0.22710731766 * K.N_eff)
    cp, ce, ag, *_ = horizons(H0b, 0.3, Orb)
    lc["sensitivity_H0_70_Om_0.3"] = {"particle_Gly": cp / K.Gly, "event_Gly": ce / K.Gly,
                                      "age_Gyr": ag / K.Gyr, "fraction_beyond": 1 - (ce / cp) ** 3,
                                      "round_trip_limit_Gly": ce / 2 / K.Gly}
    out["LCDM"] = lc
    out["repo_comparison"] = {"repo_event_horizon_Gly": 16.679337368069557,
                              "repo_fraction_inside": 0.047245579403154145,
                              "repo_particle_horizon_Gly": 46.1379612538995}
    json.dump(out, open("n3_lcdm_horizons.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "inputs"}, indent=1))


if __name__ == "__main__":
    main()
