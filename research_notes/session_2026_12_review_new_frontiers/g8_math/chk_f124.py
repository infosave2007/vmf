"""Reviewer check for F124: resolution and 'ordinary viscosity' control."""
import sys, math, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/vmf/research_notes/session_2026_12_review_new_frontiers/g8_math/run")
import numpy as np
import nvg_frontier124_math_3d_pseudospectral_navier_stokes_nvg_audit as f

def tg(X, Y, Z):
    a = 1.5
    return np.stack([a*np.sin(X)*np.cos(Y)*np.cos(Z), -a*np.cos(X)*np.sin(Y)*np.cos(Z), np.zeros_like(X)], 0)

def run(n, nu0, nu1, T=2.8, dt=0.008, label=""):
    r = f._run_simulation(tg, nu_0=nu0, nu_1=nu1, dt=dt, n_steps=int(round(T/dt)), n=n, sample_every=10)
    om = [s["Omega"] for s in r["series"]]
    tpk = r["series"][int(np.argmax(om))]["t"]
    print(f"{label:28s} n={n:3d} nu0={nu0:.4f} nu1={nu1:.3f} Om0={r['Omega_0']:.4f} peakOm={r['peak_Omega']:.4f} t_peak={tpk:.2f} "
          f"winf0={r['w_inf_0']:.3f} peak_winf={r['peak_w_inf']:.3f} BKM={r['BKM_integral']:.3f} E_end={r['E_final']:.4f}")
    return r

run(16, 0.005, 0.0, label="classical (author)")
run(16, 0.005, 0.008, label="NVG (author)")
run(32, 0.005, 0.0, dt=0.004, label="classical 32^3 resolution")
for nu in (0.02, 0.03, 0.05):
    run(16, nu, 0.0, label="plain viscosity control")
run(16, 0.005, 0.0, T=6.0, label="classical longer T=6")
