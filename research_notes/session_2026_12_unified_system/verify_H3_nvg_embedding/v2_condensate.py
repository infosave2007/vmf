#!/usr/bin/env python3
"""Independent check of N2 (GeV units). Thermal integrals from Bessel sums and direct Gauss-Laguerre-type quadrature,
gap equation dV/dW=0 instead of a scan of V. Lattice check by integrating the trace anomaly. Extras: defects, vector, gravitons."""
import json, math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
MPL, EB, W0, LAM, GS, Q, GW = 2.435e18, 2.2e16, .859, 1.05, .939/.859, .7826/.859, 10.12
RC = LAM*W0**4/4; R30 = math.pi**2/30; o = {"rho_c_GeV4": RC}
xg, wg = np.polynomial.legendre.leggauss(400); xg = 20*(xg+1); wg = 20*wg
def dJ(m2, T, s):
    """dF/dm2 per degree of freedom: (1/4pi^2) int k^2/E n(E) dk ; s=+1 boson, -1 fermion (sign of loop included by n>0)"""
    y = m2/T**2
    if y >= 0: E = np.sqrt(xg**2+y); n = 1/(np.exp(E)-s); return T*T/(4*math.pi**2)*float(np.sum(wg*xg**2/E*n))
    # y<0 (boson): principal value. Subtract the double pole 1/E^2=1/(k^2-a^2) and add its principal value in closed form.
    a = math.sqrt(-y); K = a+40.
    k1 = a*np.sin((np.arange(4000)+.5)/4000*math.pi/2); w = np.sqrt(a*a-k1*k1); lo = np.sum(k1**2*(-1/np.tan(w/2)/(2*w)+1/w**2)*w)*math.pi/2/4000
    u = (np.arange(8000)+.5)/8000*math.acosh(K/a); k2 = a*np.cosh(u); E = a*np.sinh(u)
    hi = np.sum(k2**2*(1/np.expm1(np.minimum(E, 700))-1/E))*math.acosh(K/a)/8000
    return T*T/(4*math.pi**2)*float(lo+hi+K+a/2*math.log((K-a)/(K+a)))
FERM = {"A": [(8, GS**2)], "B": [(36, 1/9)]}
def grad(W, T, c):
    """(dV/dW)/(2W)"""
    r = LAM/2*(W*W-W0*W0)
    for n, h in FERM[c]: r += n*h*dJ(h*W*W, T, -1)
    r += 3*Q*Q*dJ(Q*Q*W*W, T, 1)+3*LAM*dJ(LAM*(3*W*W-W0*W0), T, 1)+LAM*dJ(LAM*(W*W-W0*W0), T, 1)
    return r
assert abs(dJ(0, 1., 1)-1/24) < 1e-4 and abs(dJ(0, 1., -1)-1/48) < 1e-4
for c, D in (("A", (8*GS**2/2+3*Q*Q+4*LAM)/24), ("B", (4/2+3*Q*Q+4*LAM)/24)):
    T0 = math.sqrt(LAM*W0**2/2/D); Ws = np.linspace(.002, 1.05*W0, 240); row = {}
    def broken(T):
        g = np.array([grad(w, T, c) for w in Ws]); i = np.where((g[:-1] < 0) & (g[1:] >= 0))[0]; return Ws[i[-1]] if len(i) else 0.
    lo, hi = .5, 1.8
    for _ in range(16):
        m = (lo+hi)/2
        if broken(m) > 0: lo = m
        else: hi = m
    row.update({"D": D, "T0_high_T": T0, "highest_T_with_broken_minimum": lo, "W_there": broken(lo), "W/W0_at_0.157": broken(.157)/W0, "D_needed_for_157.3MeV/D": LAM*W0**2/2/.1573**2/D}); row['check_dJ_y=-0.09_vs_series'] = [dJ(-.09, 1., 1), 1/24+.09/32/math.pi**2*(math.log(.09/16/math.pi**2)+2*.5772157-1.5+.5)]; o["one_loop_"+c] = row
# variant: only quarks and W-scalars (no omega, no nucleon): lowest plausible coefficient gives higher Tc; variant repo content with rho N=9
D3 = (9*(695.3/859)**2+3*(702.6/859)**2+4)/24; o["repo_content_rho_omega_N"] = {"D": D3, "T0": math.sqrt(LAM*W0**2/2/D3), "D_needed/D": LAM*W0**2/2/.1573**2/D3}
o["ratios"] = {str(T): RC/(R30*61.75*T**4) for T in (.15, .1565, .2, .25, .3)}
B = 44.5*math.pi**2/90*.1565**4; o["bag"] = {"B_for_156.5": B, "ratio": RC/B, "two_phase_Tc": (RC*90/math.pi**2/44.5)**.25, "melted_P<0_below_GeV": (RC*90/math.pi**2/47.5)**.25}
g2 = .077; o["gluon_condensate"] = {"SVZ_0.012_b9": RC/(9/32*.012), "Bali_b9_as_builder": RC/(9/32*g2), "Bali_b11_quenched": RC/(11/32*g2), "Bali_plus_1sigma_b11": RC/(11/32*(g2+.087)), "Bali_plus_1sigma_b9": RC/(9/32*(g2+.087)), "sigma_distance_b11": (RC*32/11-g2)/.087}
# lattice: (e-3p)/T^4 table values (1407.6387), melted W adds 4 RC/T^4; unmelted W with T_c 0.9 adds almost nothing
o["lattice"] = {"300MeV": [4*RC/.3**4, 2.96], "400MeV": [4*RC/.4**4, 1.99], "excess": [4*RC/.3**4/2.96, 4*RC/.4**4/1.99], "max_rho_vac_from_table_400MeV_GeV4": 1.99*.4**4/4, "RC_over_that": RC/(1.99*.4**4/4)}
def pT(m, T, n, s):
    E = np.sqrt(xg**2+(m/T)**2); return n/(6*math.pi**2)*float(np.sum(wg*xg**4/E/(np.exp(E)-s)))   # p/T^4 of a free gas
ex = {T: pT(.939, T, 8, -1)+pT(.7826, T, 3, 1)+pT(1.2448, T, 1, 1) for T in (.3, .4)}
o["lattice"]["unmelted_W_sector_added_on_top_of_QCD_p/T4"] = {str(T): v for T, v in ex.items()}; o["lattice"]["lattice_p/T4_and_error"] = {"0.3": [3.072, .14], "0.4": [3.782, .132]}
o["lattice"]["melted_free_QCD_minus_RC_p/T4_400MeV"] = 47.5*math.pi**2/90-RC/.4**4
# forced Tc
a = RC/(R30*61.75*.1573**4); S = (1+a)**.75; o["forced_157"] = {"alpha": a, "entropy": S, "z_eq": 3414.6/S-0, "vac_efolds": math.log((RC/R30/61.75)**.25/.1573), "dN": math.log(S)/3, "older_gravitons_diluted_by": S**(4/3), "delta_neutron_bound_ok": None}
# defects of the broken symmetry (Kibble). String tension ~ pi W0^2 ln~1..; wall sigma=8 m f^2 for a phase with potential
G = 1/(8*math.pi*MPL**2); sig = 8*.967*W0**2; Hdom = sig/(3*MPL**2)   # rho_wall~sigma H = 3 H^2 M^2
o["defects"] = {"G_mu_strings(ln=1)": G*math.pi*W0**2, "wall_tension_GeV3_if_phase_has_cos_potential": sig, "walls_would_dominate_at_T_GeV_if_stable": math.sqrt(Hdom*MPL/math.sqrt(math.pi**2*3.4/90)), "age_s_then": .5/Hdom*6.58e-25}
# vector mean field at cosmic baryon density n_B=eta n_gamma, eps=G n^2/(2W^2)
nb = 6.1e-10*2*1.202/math.pi**2*.9**3*(61.75/3.91); ev = (GW/Q)**2*nb**2/2/W0**2; o["vector_energy_over_radiation_T=0.9GeV"] = ev/(R30*61.75*.9**4)
o["W_below_which_charge_term_exceeds_rho_c_GeV"] = math.sqrt((GW/Q)**2*nb**2/2/RC)
Hm = EB**2/MPL/math.sqrt(12); o["bounce"] = {"H_max/m_W": Hm/(math.sqrt(2*LAM)*W0), "T_rad_next_bounce_eV(g=3.9)": EB*(30*4.257387e-134/math.pi**2/3.9)**.25*1e9, "rho_ratio": RC/EB**4, "T_peak/Tc": 1.2015e14/1.33,
  "dW_kick_H/2pi_over_W0": Hm/2/math.pi/W0, "sudden_kick_energy_1/2 (H W0)^2_over_rho_bounce": .5*(Hm*W0)**2/EB**4}
o["adiabatic_H/m_at_1GeV"] = math.sqrt(math.pi**2/90*61.75)/MPL/(math.sqrt(2*LAM)*W0)
o["mass_ratio_vector_over_radial_any_f"] = Q/math.sqrt(2*LAM)
print(json.dumps(o, indent=1)); json.dump(o, open(Path(__file__).with_suffix(".json"), "w"), indent=1)
