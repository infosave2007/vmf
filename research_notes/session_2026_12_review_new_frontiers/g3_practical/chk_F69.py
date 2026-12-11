"""Reviewer check F69: sensitivity of headline g_aee reach to asserted SPD dark count / efficiency and to volume assumptions."""
import sys, math
sys.path.insert(0, "verification")
import nvg_frontier69_ferromagnon_yig_ferrite_haloscope_12p8ghz_audit as f
pa = f.compute_part_a_and_calibration()
print("QCD-axion relation check: m_a = 5.69 ueV * 1e12/f_a =", 5.69e12/pa["f_a_GeV"], "ueV (script input 53.0)")
mats = {r["material"]: r for r in f.compute_ferrite_material_comparison(pa)}
fq = pa["f_theta_GHz"]*1e9; Eph = f.H_PLANCK*fq; g0 = pa["g_aee_DFSZ"]
P1L = mats["Polycrystal_YIG"]["P_out_practical_DFSZ_W"]; P10 = mats["SingleCrystal_YIG"]["P_out_practical_DFSZ_W"]
print("per-cm^3 power ratio single-crystal/poly =", (P10/10)/(P1L/1000), "-> 2.54x headline is set by asserted volumes 10 vs 1000 cm^3")
def spd_g(P, rdc, eta, t=100*3600.0, snr=5.0):
    s2=snr**2; r=(s2+math.sqrt(s2*s2+4*s2*rdc*t))/(2*t); return g0*math.sqrt((r/eta)*Eph/P)
for label, rdc, eta in (("script: Rdc=1e-4 Hz, eta=0.70", 1e-4, 0.70), ("demonstrated-class SMPD: Rdc=85 Hz, eta=0.43", 85.0, 0.43), ("optimistic future: Rdc=1e-2 Hz, eta=0.5", 1e-2, 0.5)):
    print(f"1 L poly-YIG, 100 h, {label}: g_aee_min = {spd_g(P1L, rdc, eta):.3e}  (WD 2.8e-13, RGB ~1.6e-13)")
# QUAX cross-check volume: script assumes 80 cm^3; QUAX 2020 used a few mm-size YIG spheres (~0.01-0.1 cm^3 total)
for V in (80.0, 0.1, 0.024):
    b = f.compute_axion_wind_field(g_aee=1.7e-11, rho_dm_gev_cm3=0.45)
    p = f.compute_ferromagnon_power_w(f_hz=10.4e9, mu0_ms_t=0.245, delta_h_oe=1.0, volume_m3=V*1e-6, b_a_rms_t=b)["P_out_W"]
    print(f"QUAX-like cross-check, V={V} cm^3: P_out = {p:.3e} W (gate window 1e-22..1e-21)")
