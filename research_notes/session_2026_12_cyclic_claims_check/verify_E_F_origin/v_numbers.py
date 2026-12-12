#!/usr/bin/env python3
"""Independent recomputation of group N numbers (routes differ from the checker's scripts).

N1: exponent from the de Sitter instanton action pi/(G H^2) and from the horizon entropy.
N2: energies; acceleration equation; turnaround tests by ODE in ln a.
N3: flat LCDM horizons by closed-form hypergeometric functions and by an ODE in conformal time.
N4: closed dust junction: Misner-Sharp mass (sympy), areal radius along the time-symmetric slice (numerics).
N5/N6: Bekenstein numbers, masses.
"""
import json, math, os
import numpy as np
import mpmath as mp
import sympy as sp
from scipy import constants as C
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
c, G, hbar, kB = C.c, C.G, C.hbar, C.k
GeV = 1e9 * C.e
yr = 365.25 * 86400.0
Gyr = 1e9 * yr
ly = c * yr
Gly = 1e9 * ly
Mpc = 3.0856775814913673e22
m_p = C.m_p
mPl = math.sqrt(hbar * c / G)
lPl = math.sqrt(hbar * G / c**3)
tPl = lPl / c
mPl_GeV = mPl * c**2 / GeV
Mred_GeV = mPl_GeV / math.sqrt(8 * math.pi)
out["constants"] = dict(c=c, G=G, hbar=hbar, kB=kB, m_p=m_p, m_Planck_kg=mPl, l_Planck_m=lPl,
                        t_Planck_s=tPl, m_Planck_GeV=mPl_GeV, M_reduced_GeV=Mred_GeV)

# ---------------- N1 ----------------
# Route: de Sitter with energy density V (natural units, GeV^4). H^2 = 8 pi G V/3, G = 1/m_P^2.
# Instanton |S_E| = pi/(G H^2) = horizon entropy A/4G with A = 4 pi/H^2.
def B_of(V14_GeV):
    V = mp.mpf(V14_GeV)**4
    Gn = 1 / mp.mpf(mPl_GeV)**2
    H2 = 8 * mp.pi * Gn * V / 3
    return mp.pi / (Gn * H2)

n1 = {}
for label, e in [("V14 = reduced Planck mass 2.435e18", Mred_GeV), ("V14 = literal 2.4e18", 2.4e18),
                 ("V14 = 0.3 GeV", 0.3), ("V14 = non-reduced Planck mass", mPl_GeV), ("V14 = 1.6e16 GeV", 1.6e16)]:
    B = B_of(e)
    n1[label] = dict(B=float(B), log10_P_tunnel=float(-B / mp.log(10)), log10_P_HH=float(B / mp.log(10)))
n1["check 24 pi^2"] = float(24 * mp.pi**2)
n1["ratio B(M_red)/(24 pi^2)"] = float(B_of(Mred_GeV) / (24 * mp.pi**2))
# where is B = 1
V14_B1 = float((mp.mpf(3) / 8)**0.25 * mPl_GeV)
n1["B=1 at V14_GeV"] = V14_B1
n1["B=1 in reduced Planck masses"] = V14_B1 / Mred_GeV
n1["B=1 in non-reduced Planck masses"] = V14_B1 / mPl_GeV
# de Sitter radius at B = 1 in Planck lengths: 1/H = sqrt(G B / pi)
n1["dS radius at B=1 in l_P"] = math.sqrt(1 / math.pi)
# today's dark energy
H0 = 67.4e3 / Mpc
OL = 0.685
RdS = c / (H0 * math.sqrt(OL))
n1["B today (pi R_dS^2/l_P^2)"] = math.pi * RdS**2 / lPl**2
n1["log10 exp(B today)"] = n1["B today (pi R_dS^2/l_P^2)"] / math.log(10)
out["N1"] = n1

# ---------------- N2 ----------------
rho_c = 3 * H0**2 / (8 * math.pi * G)
RH = c / H0
uL = OL * rho_c * c**2
E_DE_hub = uL * 4 / 3 * math.pi * RH**3
age = 13.8 * Gyr
E_br = 8e9 * 20 * age
E_st = 2e22 * 3.828e26 * age
n2 = dict(H0_km_s_Mpc=67.4, Omega_L=OL, rho_c=rho_c, R_H_m=RH, R_H_Gly=RH / Gly, u_L_J_m3=uL,
          E_DE_Hubble_sphere_J=E_DE_hub, closed_form_OL_c5_over_2GH0=OL * c**5 / (2 * G * H0),
          E_brains_J=E_br, ratio_brains=E_br / E_DE_hub, E_stars_J=E_st, ratio_stars=E_st / E_DE_hub)
out["N2"] = n2

# ---------------- N3 ----------------
Om = 0.315
OLf = 1 - Om
# closed forms, flat matter + Lambda:
# future comoving distance  int_1^inf da/(a^2 E) ; past  int_0^1 da/(a^2 E), E = sqrt(Om a^-3 + OL)
def Ea(a):
    return math.sqrt(Om / a**3 + OLf)
# hypergeometric: int_0^1 da / sqrt(Om a + OL a^4) = (2/sqrt(Om)) 2F1(1/6,1/2;7/6; -OL/Om)
chi_p = 2 / mp.sqrt(Om) * mp.hyp2f1(mp.mpf(1) / 6, 0.5, mp.mpf(7) / 6, -OLf / Om)
# int_1^inf da / sqrt(Om a + OL a^4) = (1/sqrt(OL)) 2F1(1/3,1/2;4/3; -Om/OL)
chi_e = 1 / mp.sqrt(OLf) * mp.hyp2f1(mp.mpf(1) / 3, 0.5, mp.mpf(4) / 3, -Om / OLf)
# age: (2/(3 sqrt(OL))) asinh(sqrt(OL/Om))
t0 = 2 / (3 * math.sqrt(OLf)) * math.asinh(math.sqrt(OLf / Om))
DH_Gly = RH / Gly
tH_Gyr = 1 / H0 / Gyr
chi_p = float(chi_p); chi_e = float(chi_e)
n3 = dict(Omega_m=Om, H0=67.4, D_H_Gly=DH_Gly,
          chi_particle_Gly=chi_p * DH_Gly, chi_event_Gly=chi_e * DH_Gly, age_Gyr=t0 * tH_Gyr,
          frac_volume_inside_event=(chi_e / chi_p)**3, frac_beyond_event=1 - (chi_e / chi_p)**3,
          round_trip_limit_Gly=0.5 * chi_e * DH_Gly, frac_inside_round_trip=(0.5 * chi_e / chi_p)**3,
          past_round_trips_over_event_radius=chi_p / (2 * chi_e))
# cross-check by ODE in conformal time: da/deta = a^2 E(a)
def rhs(eta, y):
    a = y[0]
    return [a * a * Ea(a), 1.0 / 1.0 * a]  # y[1] = cosmic time t: dt/deta = a
# redshift today of the comoving distance chi_rt
def chi_of_a_emit(ae):
    return quad(lambda a: 1 / (a * a * Ea(a)), ae, 1)[0]
z_rt = 1 / brentq(lambda ae: chi_of_a_emit(ae) - 0.5 * chi_e, 1e-3, 1) - 1
n3["z_of_round_trip_limit"] = z_rt
# round-trip time to a comoving distance d (Gly): conformal interval 2 d
def round_trip_time_Gyr(d_Gly):
    deta = 2 * d_Gly / DH_Gly
    sol = solve_ivp(rhs, [0, deta], [1.0, 0.0], rtol=1e-10, atol=1e-12)
    return sol.y[1, -1] * tH_Gyr, sol.y[0, -1]
rt = {}
for d in [0.26, 1.0, 4.0, 8.0, 8.3]:
    t, a_end = round_trip_time_Gyr(d)
    rt["%g Gly" % d] = dict(round_trip_Gyr=t, static_Gyr=2 * d, a_at_return=a_end)
n3["round_trips_sent_today"] = rt
# ODE check of event horizon: integrate deta/dlna from a=1 to a=e^40
sol = solve_ivp(lambda x, y: [1 / (math.exp(x) * Ea(math.exp(x)))], [0, 40], [0.0], rtol=1e-11, atol=1e-13)
n3["chi_event_Gly_by_ODE"] = sol.y[0, -1] * DH_Gly
# with radiation
Or = 9.2e-5
def Er(a):
    return math.sqrt(Om / a**3 + Or / a**4 + (1 - Om - Or))
cp_r = quad(lambda a: 1 / (a * a * Er(a)), 0, 1)[0]
ce_r = quad(lambda x: 1 / (math.exp(x) * Er(math.exp(x))), 0, 60)[0]
n3["with_radiation"] = dict(chi_particle_Gly=cp_r * DH_Gly, chi_event_Gly=ce_r * DH_Gly, frac_beyond=1 - (ce_r / cp_r)**3)
# static table
tab = {}
for name, D_m in [("brain 0.15 m", 0.15), ("Earth 12740 km", 1.274e7), ("Milky Way 1e5 ly", 1e5 * ly),
                  ("Laniakea 520 Mly", 5.2e8 * ly), ("Laniakea 500 Mly", 5.0e8 * ly),
                  ("event horizon 16.7 Gly (as radius)", 16.7 * Gly), ("observable 93 Gly", 93 * Gly)]:
    T = 2 * D_m / c
    tab[name] = dict(round_trip_s=T, round_trip_yr=T / yr, cycles_in_13p8_Gyr=age / T)
n3["static_table"] = tab
out["N3"] = n3

# ---------------- N2 physics: q0 and turnaround ----------------
q0 = 0.5 * 0.315 - 0.685
n2["q0"] = q0
n2["rho_plus_3p_today_in_rho_c"] = 0.315 - 2 * 0.685
n2["extra_dust_to_cancel_acceleration_rho_c"] = 2 * 0.685 - 0.315
n2["that_mass_in_Hubble_sphere_kg"] = (2 * 0.685 - 0.315) * rho_c * 4 / 3 * math.pi * RH**3
# closed LCDM: E^2 = Om a^-3 + OK a^-2 + OL ; turnaround needs E^2 = 0 for a > 1
def min_E2_closed(Om_, OK_):
    OL_ = 1 - Om_ - OK_
    a = np.logspace(0, 4, 400001)
    e2 = Om_ / a**3 + OK_ / a**2 + OL_
    return float(e2.min())
n2["min_E2_OK=-0.002"] = min_E2_closed(0.315, -0.002)
n2["min_E2_OK=-0.05"] = min_E2_closed(0.315, -0.05)
# CPL closed: rho_DE = OL a^(-3(1+w0+wa)) exp(-3 wa (1-a))
def E2_cpl(a, Om_, OK_, w0, wa):
    OL_ = 1 - Om_ - OK_
    return Om_ / a**3 + OK_ / a**2 + OL_ * a**(-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))
w0, wa, OKc = -0.752, -0.86, -0.002
f = lambda a: E2_cpl(a, 0.315, OKc, w0, wa)
a_turn = brentq(f, 2, 1e4)
t_turn = quad(lambda x: 1 / math.sqrt(max(f(math.exp(x)), 1e-300)), 0, math.log(a_turn), limit=400)[0] * tH_Gyr
n2["CPL_closed_turnaround"] = dict(w0=w0, wa=wa, Omega_K=OKc, a_turn=a_turn, Om_over_absOK=0.315 / 0.002,
                                   time_from_today_Gyr=t_turn, w_at_a3=w0 + wa * (1 - 3), w_at_a_turn=w0 + wa * (1 - a_turn))
aa = np.logspace(0, 6, 200001)
n2["CPL_flat_min_E2"] = float(E2_cpl(aa, 0.315, 0.0, w0, wa).min())
n2["E_DE_event_horizon_J"] = uL * 4 / 3 * math.pi * (chi_e * RH)**3
n2["E_DE_particle_horizon_J"] = uL * 4 / 3 * math.pi * (chi_p * RH)**3
n2["stars_ratio_if_consistent_volume"] = E_st / n2["E_DE_particle_horizon_J"]

# ---------------- N4 ----------------
n4 = {}
# sympy: Misner-Sharp mass of closed dust FRW, a(eta) = (am/2)(1-cos eta), dtau = a deta (c = G = 1)
eta, chi, am = sp.symbols('eta chi a_m', positive=True)
a = am / 2 * (1 - sp.cos(eta))
R = a * sp.sin(chi)
R_tau = sp.diff(R, eta) / a
R_chi = sp.diff(R, chi) / a
ms = sp.simplify(R / 2 * (1 + R_tau**2 - R_chi**2))
n4["Misner_Sharp_mass_symbolic(G=c=1)"] = str(sp.simplify(ms))
n4["residual_vs_(a_m/2)sin^3"] = str(sp.simplify(ms - am / 2 * sp.sin(chi)**3))
# numbers
a_max = c / H0
pref = c**2 * a_max / (2 * G)
n4["a_max_m (c/H0, H0=67.4)"] = a_max
n4["prefactor_kg"] = pref
n4["a_max from 9.2e52 kg"] = 2 * G * 9.2e52 / c**2
n4["total_proper_dust_mass_closed_kg"] = 3 * math.pi / 2 * pref  # rho*2 pi^2 a^3 at max, rho_max = 3c^2/(8 pi G a_max^2)
for nm, M in [("proton", m_p), ("Planck mass", mPl)]:
    s3 = M / pref
    delta = s3**(1 / 3)
    R0 = a_max * math.sin(delta)
    rs = 2 * G * M / c**2
    # proper length of the vacuum neck from R0 down to r_s on the time-symmetric slice
    # l = int_rs^R0 dR/sqrt(1-rs/R) ~ R0 for R0 >> rs
    n4[nm] = dict(delta_rad=delta, dust_boundary_areal_radius_m=R0, r_s_m=rs, r_s_in_l_Planck=rs / lPl,
                  R0_over_rs=R0 / rs, R0_over_c_s=R0 / c,
                  dRdl_at_boundary_interior=-math.cos(delta),
                  one_minus_cos2delta=float(mp.sin(mp.mpf(delta))**2), rs_over_R0=rs / R0,
                  throat_pinch_proper_time_s=math.pi * G * M / c**3,
                  dust_boundary_fall_time_Gyr=(math.pi / 2) * R0 * math.sqrt(R0 / rs) / c / Gyr,
                  interior_crunch_after_max_Gyr=(math.pi / 2) * a_max / c / Gyr,
                  ball_of_critical_dust_radius_m=(3 * M / (4 * math.pi * rho_c))**(1 / 3))
# explicit numerical walk along the time-symmetric slice with a moderate angle to show the geometry
d = 0.3
am_ = 1.0
rs_ = am_ * math.sin(d)**3
R0_ = am_ * math.sin(d)
# interior: R = am sin chi, chi from 0 to pi - d : max R = am at chi = pi/2, then falls to R0, slope dR/dl = cos chi < 0
# exterior: dR/dl = -sqrt(1 - rs/R) until R = rs, then +sqrt
def walk():
    # isotropic-like parametrisation: R = rs cosh^2(u/2)?  use dR/dl = -/+ sqrt(1-rs/R), l = proper length
    # go with parameter s: R = rs (1 + s^2), dl = 2 rs sqrt(1+s^2) ds, s from s0 > 0 (dust side) to -inf (our side)
    s0 = math.sqrt(R0_ / rs_ - 1)
    return s0
s0 = walk()
n4["toy delta=0.3"] = dict(a_max=1.0, dust_boundary_R=R0_, r_s=rs_, slope_interior_at_boundary=math.cos(math.pi - d),
                           slope_schwarzschild_branch=-math.sqrt(1 - rs_ / R0_),
                           minimal_sphere_on_slice=rs_, s0=s0,
                           comment="slopes match with the minus sign, so R keeps decreasing in vacuum from R0 to r_s (s from s0 to 0) and then grows (s<0)")
# charged case: extremal RN with Q = e
Mq = C.e / math.sqrt(4 * math.pi * C.epsilon_0 * G)
n4["charged_extremal_Q=e"] = dict(M_kg=Mq, M_GeV=Mq * c**2 / GeV, in_proton_masses=Mq / m_p, in_electron_masses=Mq / C.m_e,
                                  sqrt_alpha_mPl_kg=math.sqrt(C.fine_structure) * mPl, r_m=G * Mq / c**2,
                                  S_BH_extremal_pi_alpha=math.pi * C.fine_structure,
                                  E_field_at_r_V_m=C.e / (4 * math.pi * C.epsilon_0 * (G * Mq / c**2)**2),
                                  E_Schwinger_V_m=C.m_e**2 * c**3 / (C.e * hbar))
n4["charged_extremal_Q=e"]["E_ratio"] = n4["charged_extremal_Q=e"]["E_field_at_r_V_m"] / n4["charged_extremal_Q=e"]["E_Schwinger_V_m"]
n4["electron_Q_over_M_geometric"] = (C.e / math.sqrt(4 * math.pi * C.epsilon_0 * G)) / C.m_e
out["N4"] = n4

# ---------------- N5 / N6 ----------------
rp = 0.84075e-15  # CODATA 2022 proton rms charge radius (CODATA 2018: 0.8414e-15)
def bek(Rm, Ej):
    return 2 * math.pi * Rm * Ej / (hbar * c)
n5 = {}
n5["proton_R=0.8414fm_nat"] = bek(0.8414e-15, m_p * c**2)
n5["proton_R=0.8414fm_bits"] = n5["proton_R=0.8414fm_nat"] / math.log(2)
n5["proton_R=0.84075fm_nat"] = bek(rp, m_p * c**2)
n5["proton_R=1fm_bits"] = bek(1e-15, m_p * c**2) / math.log(2)
n5["proton_R=Compton_reduced_nat"] = bek(hbar / (m_p * c), m_p * c**2)
n5["Planck_cell_A_over_4_nat"] = 4 * math.pi * lPl**2 / (4 * lPl**2)
n5["Planck_cell_bits"] = math.pi / math.log(2)
n5["deficit_3.1e104_over_25.14"] = 3.1e104 / n5["proton_R=0.8414fm_nat"]
n5["deficit_vs_pi"] = 3.1e104 / math.pi
n5["electron_R=reduced_Compton_nat"] = bek(hbar / (C.m_e * c), C.m_e * c**2)
n5["Dvali_species_N_max=(mPl/m_e)^2"] = (mPl / C.m_e)**2
n5["ln_N_max"] = math.log((mPl / C.m_e)**2)
out["N5"] = n5
n6 = dict(M_Hubble_sphere_kg=c**3 / (2 * G * H0), H0_for_exact_9p2e52=c**3 / (2 * G * 9.2e52) * Mpc / 1e3,
          R_H_m=RH, R_H_Gly=RH / Gly, rho_c=rho_c, protons_per_m3=rho_c / m_p,
          rs_proton_m=2 * G * m_p / c**2, matter_in_Hubble_sphere_kg=0.315 * c**3 / (2 * G * H0),
          matter_in_particle_horizon_kg=0.315 * rho_c * 4 / 3 * math.pi * (chi_p * RH)**3,
          particle_horizon_diameter_Gly=2 * chi_p * DH_Gly,
          hbar_c_over_13p6TeV_m=hbar * c / (13.6e3 * GeV))
out["N6"] = n6
json.dump(out, open(os.path.join(HERE, "v_numbers.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
