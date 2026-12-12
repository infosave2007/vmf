#!/usr/bin/env python3
"""What dark fraction does the model's OWN conversion channel (n <-> chi, Br ~ 1%) give in chemical equilibrium?
In a two-fluid star mu_i * exp(nu/2) is constant for each fluid, so mu_chi = mu_n everywhere iff it holds at the centre.
mu_B(P) of the visible EOS is obtained (i) by thermodynamic integration d ln mu = dP/(eps+P) from the surface,
(ii) as (eps+P)/n_b with the n_b column of the repo table. Both are reported."""
import json, math
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
import my_two_fluid as tf
vis = tf.VisibleEOS()
P, E, N = vis.P, vis.E, vis.N
mu_tab = (E + P) / N
lnmu_int = np.log(mu_tab[0]) + cumulative_trapezoid(P / (E + P), np.log(P), initial=0.0)
mu_int = np.exp(lnmu_int)
print("mu_B: surface %.2f ; at P=1 MeV/fm3: int %.2f table %.2f ; at P=60: int %.2f table %.2f ; at P=300: int %.2f table %.2f" % (
    mu_tab[0], np.interp(1.0, P, mu_int), np.interp(1.0, P, mu_tab), np.interp(60, P, mu_int), np.interp(60, P, mu_tab), np.interp(300, P, mu_int), np.interp(300, P, mu_tab)))
out = {}
for label, mu_arr in (("thermo_integrated", mu_int), ("table_eps_plus_P_over_n", mu_tab)):
    for GD in (3000.0, 1955.0, 10000.0):
        dark = tf.DarkEOS(GD)
        def pcd_eq(pcv):
            mu = float(np.interp(pcv, P, mu_arr))
            if mu <= dark.m * (1 + 1e-9):
                return 0.0
            return math.exp(brentq(lambda lp: dark.mu(math.exp(lp)) - mu, math.log(1e-9), math.log(5000.0), xtol=1e-10))
        def star(pcv):
            return tf.solve_star(vis, dark, pcv, pcd_eq(pcv), vacuum_extra_km=0.0)
        pcv = math.exp(brentq(lambda lp: star(math.exp(lp))["M"] - 1.36, math.log(15.0), math.log(400.0), xtol=1e-7))
        s = star(pcv)
        pts = [(star(float(p))["M"], float(p)) for p in np.geomspace(80.0, 680.0, 24)]
        mm = max(pts)
        # P at which mu_B = m_chi -> where the equilibrium dark fluid ends
        P_edge = float(np.interp(dark.m, mu_arr, P))
        out["%s_GD%g" % (label, GD)] = dict(f_DM_eq_1p36=float(s["f"]), Rv=float(s["Rv"]), Rd=float(s["Rd"]), Lambda_1p36=float(s["Lambda"]),
                                           Mmax_eq=float(mm[0]), pcv_at_Mmax=mm[1], P_vis_where_muB_eq_mchi=P_edge)
        print("%s GD=%g: equilibrium 1.36 Msun star: f_DM=%.3f%%  Rv=%.3f Rd=%.3f (%s)  Lambda=%.1f ;  Mmax_eq=%.3f" % (
            label, GD, 100 * s["f"], s["Rv"], s["Rd"], "core" if s["Rd"] < s["Rv"] else "halo", s["Lambda"], mm[0]), flush=True)
json.dump(out, open("check_equilibrium_results.json", "w"), indent=1)
