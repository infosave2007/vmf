#!/usr/bin/env python3
"""N4 (core scale of the limiting density, CMC slices) and N5 (remnants)."""
import json, math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import erfcinv, erfc
MPL, EB, RCN = 2.435e18, 2.2e16, 1.05*0.859**4/4
GEVCM, GEVG, GEVS, MSUN = 1.973269804e-14, 1.78266192e-24, 6.582119569e-25, 1.98847e33
G = 1/(8*math.pi*MPL**2)
def core(r):
    l = math.sqrt(3)*MPL/math.sqrt(r); return {"rho_c_GeV4": r, "l_cm": l*GEVCM, "M_crit_g": 3*math.sqrt(3)/4*l/G*GEVG, "l_GeV-1": l, "T_max_MeV_or_GeV_g106.75": (30*r/(math.pi**2*106.75))**.25}
b, n = core(EB**4), core(RCN)
o = {"N4": {"bounce": b, "NVG": n, "NVG_l_km": n["l_cm"]/1e5, "NVG_Mcrit_Msun": n["M_crit_g"]/MSUN,
  "density_ratio": EB**4/RCN, "length_ratio": n["l_cm"]/b["l_cm"], "l_b_over_Planck_length": b["l_GeV-1"]/math.sqrt(G), "Mcrit_over_Planck_mass": b["M_crit_g"]/(1/math.sqrt(G)*GEVG),
  "(l/r_s)^2_10Msun_bounce": (b["l_cm"]/(2.95325e5*10))**2, "(l/r_s)^2_10Msun_NVG": (n["l_cm"]/(2.95325e5*10))**2,
  "if_NVG_density_were_the_bounce": {"P_chi_at_pivot": 2.6397e-7*(RCN/EB**4), "A_s_max_with_unit_coupling": 2.6397e-7*(RCN/EB**4)/16, "needed": 2.1e-9, "T_max_GeV": n["T_max_MeV_or_GeV_g106.75"]},
  "mean_density_of_hole_at_Mcrit/rho_c(<8/27)": 8/27/1.0}}
# CMC slices: cylinders r=const inside Schwarzschild have K=|3M-2r|/sqrt(r^3(2M-r)); K_max=3 H_max=3/(2l)
rows = []
for name, Mg, l in (("10 Msun, bounce scale", 10*MSUN, b["l_GeV-1"]), ("1e15 g, bounce scale", 1e15, b["l_GeV-1"]), ("10 Msun, NVG scale (Schwarzschild)", 10*MSUN, n["l_GeV-1"])):
    M = Mg/GEVG*G; f = lambda lr: math.log(3*M-2*math.exp(lr))-0.5*math.log(math.exp(3*lr)*(2*M-math.exp(lr)))-math.log(3/(2*l))
    r = math.exp(brentq(f, math.log(1e-8*(2*M*l*l)**(1/3)), math.log(1.499999*M))); rows.append({"case": name, "r_lim_over_(2GM l^2)^(1/3)": r/(2*M*l*l)**(1/3), "r_lim_over_r_s": r/2/M, "r_lim_cm": r*GEVCM})
o["N4"]["CMC_limit_at_Kmax"] = rows
o["N4"]["CMC_limit_today_K~0"] = "r=1.5 GM=0.75 r_s (Schwarzschild), repo printer_layers_bridge.json"
# stress of the cuscuton on a static body today: U(theta_0)
o["N4"]["cuscuton_energy_density_inside_any_body_today_over_rho_c"] = {"quadratic -x^2": (1.5824e-112)**2, "screening -2 d x_s, V4": 2*1.5824e-115}
# ---- N5
Mr = b["M_crit_g"]/GEVG; h = 0.677; rho_dm = 0.1200*1.05371e-5; s0 = 2891.0   # cm^-3
nrem = rho_dm/Mr; Y = nrem/s0
gam = 0.2; Hmax = EB**2/MPL/math.sqrt(12); tau = lambda m: 407*(m/1e10)**3        # s, arXiv:2002.12778 eq. 14
# V4 history after the bounce: radiation rho_r ~ a^-4 with equality rho_r=rho_phi=4.427e-22 rho_c; stiff field rho_phi ~ a^-6
RREH = 4.427002323967924e-22*EB**4; gst = 106.75
def at_total(rho):      # returns T and entropy density when the total density is rho
    f = lambda la: math.log(RREH*(math.exp(-4*la)+math.exp(-6*la)))-math.log(rho)
    la = brentq(f, -60, 40); T = (30*RREH*math.exp(-4*la)/(math.pi**2*gst))**.25; return T, 2*math.pi**2/45*gst*T**3
MHtot = lambda rho: 4*math.pi*MPL**2/math.sqrt(rho/3)*MPL
dc = 6/8*math.sin(math.pi/4)**2                        # threshold for w=1, analytic formula from memory (0.375); radiation 0.41-0.45
rows = []
for m in (1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9):
    Mg = m/GEVG; H = gam*4*math.pi*MPL**2/Mg; rho = 3*H*H*MPL**2; T, sr = at_total(rho); beta = Y*Mg*sr/rho
    Hev = 1/(2*tau(m)/GEVS); Tev = math.sqrt(Hev*MPL/math.sqrt(math.pi**2*gst/90)); dom = Y*Mg*4/(3*Tev)
    sig = dc/(math.sqrt(2)*float(erfcinv(beta)))
    rows.append({"M_g": m, "rho_form/rho_c": rho/EB**4, "T_form_GeV": T, "era": "kination" if rho > 2*RREH else "radiation", "beta_needed": beta, "beta_needed_if_radiation_from_start": Y*Mg*4/3/math.sqrt(H*MPL/math.sqrt(math.pi**2*gst/90)),
       "rho_PBH/rho_rad_at_evaporation": dom, "sigma_needed": sig, "P_zeta_needed~(9/4)^2_sigma^2": sig**2*81/16})
def Ydom(m):      # abundance if holes dominate before evaporation
    H = 2/(3*tau(m)/GEVS); T = math.sqrt(H*MPL/math.sqrt(math.pi**2*106.75/90)); return 0.75*T/(m/GEVG)*Mr*s0/rho_dm
Mdom = brentq(lambda x: math.log(Ydom(10**x)), 1, 9)
Ph = 2.1e-9; sig = math.sqrt(16/81*Ph); lb = lambda s: -(dc/s)**2/2/math.log(10)-math.log10(dc/s*math.sqrt(math.pi/2))
kH = 4426.; VH = 4/3*math.pi*kH**3; nbh = 5e7/10*VH; dn = 72.6770075
Nrem_H = nrem*VH*(3.0857e24)**3
o["N5"] = {"M_rem_g": b["M_crit_g"], "n_rem_cosmic_cm-3": nrem, "n_rem_local_0.4GeV/cm3_cm-3": 0.4/Mr, "flux_local_per_km2_yr_220km/s": 0.4/Mr*2.2e7*1e10*3.156e7,
  "n_over_s": Y, "horizon_mass_at_Hmax_g": 4*math.pi*MPL**2/Hmax*GEVG, "gamma*M_H_at_reheating_equality_g": gam*MHtot(2*RREH)*GEVG,
  "beta_table": rows, "M_if_holes_dominate_and_remnants_are_all_DM_g": 10**Mdom,
  "available": {"P_zeta_max": Ph, "sigma": sig, "log10_beta": lb(sig), "largest_P_zeta_from_bounce_quanta~hbar_eff": 6.66e-9, "log10_beta_for_that": lb(math.sqrt(16/81*6.66e-9))},
  "previous_cycle": {"stellar_BH_in_Hubble_volume_from_5e7Msun/Mpc3_and_10Msun": nbh, "dilution_exp(-3dN)": math.exp(-3*dn), "expected_now": nbh*math.exp(-3*dn),
     "if_all_DM_were_remnants_in_previous_cycle": Nrem_H*math.exp(-3*dn), "Hubble_volumes_per_one_old_stellar_hole": 1/(nbh*math.exp(-3*dn))}}
Path(__file__).with_suffix(".json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
