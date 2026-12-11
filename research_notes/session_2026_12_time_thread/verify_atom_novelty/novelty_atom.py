#!/usr/bin/env python3
"""Independent NVG/novelty checks for atom_on_thread.py. Writes novelty_atom.json."""
import json, math
from pathlib import Path
HBARC=197.3269804  # MeV fm
ALPHA=7.2973525693e-3; ME=0.51099895; MMU=105.6583755; MP=938.27208816
C=299792458.0; H=6.62607015e-34; HBAR=H/2/math.pi; EV=1.602176634e-19
A0_FM=52917.7210903
W0=859.0; LAM=1.05; MOM=782.6; GOM=10.12
out={}
# 1. g_s and masses
mW=math.sqrt(2*LAM)*W0
out["g_s"]={"m_p/W0":MP/W0,"M_N(939)/W0":939/W0,"m_W_MeV":mW,
  "note":"g_s is defined as M_N/W0: a calibration, not a prediction"}
# 2. Yukawa ranges and suppression at atomic distances
rng={"W_scalar_1245":HBARC/mW,"omega_vector_782.6":HBARC/MOM,"Walecka_sigma_500":HBARC/500,"Walecka_sigma_550":HBARC/550,
     "light_scalar_23MeV":HBARC/23.0,"light_scalar_198MeV":HBARC/198.0}
a_mu_fm=A0_FM*ME/(MMU*MP/(MMU+MP))
supp={k:{"range_fm":v,"exponent_at_a0_e^-x":A0_FM/v,"exponent_at_muH_a_mu":a_mu_fm/v} for k,v in rng.items()}
out["yukawa"]={"ranges":supp,"a0_fm":A0_FM,"muonic_bohr_radius_fm":a_mu_fm,
  "g_omega^2/4pi":GOM**2/(4*math.pi),
  "tree_level_lepton_coupling":0.0,
  "note":"W and A couple to nucleons/baryon current only; electron and muon couplings are zero in the action, so the tree-level e-p and mu-p shift is exactly 0"}
# 3. finite size shifts and precision
def fs(n,mr,r): # (2/3n^3) alpha^4 mr^3 r^2/(hbar c)^2 , MeV
    return 2/(3*n**3)*ALPHA**4*mr**3*r**2/HBARC**2
mr_e=ME*MP/(ME+MP); mr_mu=MMU*MP/(MMU+MP)
rp=0.84075; rp_old=0.8775
hz=lambda mev: mev*1e6*EV/H
out["finite_size"]={
 "H_1S_kHz_rp0.84075":hz(fs(1,mr_e,rp))/1e3,
 "H_1S_kHz_difference_0.8775_vs_0.84075":hz(fs(1,mr_e,rp_old)-fs(1,mr_e,rp))/1e3,
 "H_1S2S_measured_uncertainty_Hz":10,
 "muH_2S_meV_rp0.84075":fs(2,mr_mu,rp)*1e9,
 "muH_coeff_meV_per_fm2_leading":fs(2,mr_mu,1.0)*1e9,
 "muH_puzzle_difference_meV":(fs(2,mr_mu,rp_old)-fs(2,mr_mu,rp))*1e9,
 "muH_Lamb_exp_uncertainty_meV":0.0023,
}
# heavy-vector contact term with kinetic mixing eps: delta<r^2> = 6 eps g/(e m^2) (lepton universal, degenerate with r_p)
e=math.sqrt(4*math.pi*ALPHA)
dr2_allowed=2*rp*0.00064  # fm^2 from CODATA 2022 r_p uncertainty 0.00064 fm
eps_max=dr2_allowed/(6*GOM/e*(HBARC/MOM)**2)
out["hypothetical_eps_mixing"]={"delta_r2_allowed_fm2":dr2_allowed,"eps_max_if_A_mixes_with_photon":eps_max,
 "VMD_omega_pole_r2_fm2":6*(HBARC/MOM)**2,"VMD_r_fm":math.sqrt(6)*HBARC/MOM,
 "note":"a vector of 782.6 MeV acts as a contact term, indistinguishable from r_p in both H and muH; with VMD it is the standard omega pole already inside the measured proton form factor"}
# 4. Darwin term = measurable footprint of Zitterbewegung in hydrogen
darwin_1s=ME*ALPHA**4/2*1e6  # eV, n=1 l=0: m c^2 alpha^4/(2 n^3)
out["Darwin_term_1S"]={"eV":darwin_1s,"GHz":darwin_1s*EV/H/1e9,
 "note":"ZB is unobservable for a free electron; in the atom it appears as the Darwin contact term (Dirac/QED, not NVG)"}
# 5. ground state F=1 hyperfine: finite memory
tau21=1.1e7*3.15576e7; lap1=2*math.pi*A0_FM*1e-15/(ALPHA*C)
out["H_1S_F1_hyperfine"]={"lifetime_s":tau21,"memory_horizon_laps":tau21/lap1,"lap_s":lap1}
out["H_2s_two_photon"]={"Gamma_s^-1":8.2290823,"lifetime_s":1/8.2290823,"script_value":0.1222}
out["Lya_reduced_mass"]={"NR_reduced_mass_Hz":0.75*13.605693122994*EV/H/(1+ME/MP),"script_Hz":2467381470188118.0,
  "measured_1S2P_Hz_approx":2.4660e15}
out["Rydberg_wavepacket_period_n50_s"]=1.5198298e-16*50**3
# 6. cuscuton today on clocks
H0=67.4e3/3.085677581e22; yr=3.15576e7; x0=2.6e-46
U_earth=3.986004418e14/6.371e6/C**2; U_sun=1.32712440018e20/1.495978707e11/C**2
v_cmb=369.82e3/C
out["cuscuton_clocks"]={"x0":x0,"H0_per_yr":H0*yr,
 "drift_if_W0_tracked_x_per_yr":x0*H0*yr*3, # dx/dt ~ 3 H x (matter era scale)
 "mu_dot_bound_per_yr":3.6e-17,
 "redshift_correction_Earth_surface":2*x0*U_earth,
 "PPN_preferred_frame_order_x0_U_wcmb2":x0*U_sun*v_cmb**2,
 "clock_fractional_precision_today":1e-18,
 "note":"cuscuton couples to atoms only through the metric (and is not derived from the NVG action); no channel changes W0 or alpha"}
# 7. LV coefficient comparison
out["LV"]={"b_n_GeV":1e-33,"b_n_over_mp":1e-33/0.938,"margin_as_in_script":1e-33/0.938/x0,
 "note":"b is CPT-odd spin coupling; a timelike-foliation field gives at most CPT-even c_mu nu ~ x0 u_mu u_nu (spin-independent); and minimal coupling gives only gravitational (PPN) effects ~x0*U"}
# 8. BH limit surface
f_lya=2467381470188118.0
out["BH"]={"years":1/(f_lya*1.8e-44)/yr,"limit_surface_r_over_rs":[0.67,0.75],
 "note":"inside the event horizon (r<r_s): no signal reaches outside observers; the lapse ratio is a foliation label, not an observable redshift"}
p=Path(__file__).with_suffix(".json"); p.write_text(json.dumps(out,indent=1)+"\n"); print(json.dumps(out,indent=1))
