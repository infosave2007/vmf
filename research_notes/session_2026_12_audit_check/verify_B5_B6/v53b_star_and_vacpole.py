"""Verifier 5.3 STAR part + 5.2 side-check (vacuum-pole control via monkeypatch of pole function)."""
import sys, json, itertools
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/user/vmf/verification")
import numpy as np
import nvg_frontier5_hades_spectral_dileptons as f5
import nvg_frontier91_hades_hepdata_acceptance_chi2_audit as f91
import nvg_frontier92_multi_experiment_hades_star_dalitz_audit as f92
import nvg_frontier98_star_full_qgp_omega_dileptons_audit as f98
from v53_nnls_zero import subset_ls  # noqa (re-runs v53 on import; acceptable)
out = {}
p5, win = f5.load_b5_winner_params(); kg = f5.b5._gl_grid()
def star(path, T0, Tfo, n0_rat, nfo_rat, T_qgp):
    rows = f92._load_star_binned_table(path)
    mf = np.linspace(150.0, 2900.0, 276)
    sp = f92._fireball_custom(p5, kg, mf, T0, Tfo, n0_rat, nfo_rat)
    wt = np.power(np.minimum(mf/320.0, 1.0), 1.2)
    q = f98._qgp_qqbar_spectrum(mf, T_c=155.0, T_max=T_qgp); om = f98._freezeout_omega_spectrum(mf, 20.0)
    def ba(arr):
        o = np.zeros(len(rows))
        for i, r in enumerate(rows):
            k = (mf >= r["M_lo_MeV"]) & (mf <= r["M_hi_MeV"]); s = mf[k]
            # own trapezoid
            o[i] = float(np.sum(0.5*(arr[k][1:]+arr[k][:-1])*np.diff(s)) / max(s[-1]-s[0], 1.0))
        return o
    y = np.array([r["yield"] for r in rows]); e = np.array([r["err_tot"] for r in rows])
    res = {}
    for nm in ("NVG_ArchA", "BrownRho_control", "Vacuum_VMD"):
        c, chi, unc = subset_ls([ba(sp[nm]*wt), ba(om), ba(q)], y, e)
        res[nm] = dict(A_hadronic=float(c[0]), A_omega=float(c[1]), A_QGP=float(c[2]), chi2=chi, unconstrained=[float(u) for u in unc])
    c, chi, _ = subset_ls([ba(om), ba(q)], y, e)
    res["no_hadronic_model_at_all"] = dict(A_omega=float(c[0]), A_QGP=float(c[1]), chi2=chi)
    res["qgp_only"] = subset_ls([ba(q)], y, e)[1]
    return res
out["star_19p6"] = star(f92.STAR_T4_PATH, 150.0, 105.0, 0.65, 0.05, 215.0)
out["star_200"] = star(f92.STAR_T5_PATH, 170.0, 110.0, 0.15, 0.02, 320.0)
# vacuum-pole control: same widths, rho pole pinned to 775.3
pts = [p for p in f91._load_hepdata_points(f91.FIG3_PATH) if 130.0 <= p["M_ee_MeV"] <= 980.0]
m = np.array([p["M_ee_MeV"] for p in pts]); y = np.array([p["yield_per_pi0_GeVinv"] for p in pts]); e = np.array([p["err_total"] for p in pts])
orig = f5.vector_pole_masses
def pinned(p, st):
    d = orig(p, st); d["m_rho_eff_MeV"] = 775.3; return d
f5.vector_pole_masses = pinned
spv = f91._fireball_spectrum_at_masses(p5, kg, m)
f5.vector_pole_masses = orig
out["hades_23_pinned_vacuum_pole_same_width_chi2"] = subset_ls([spv["NVG_ArchA"]], y, e)[1]
k20 = m >= 200.0
out["n_bins_ge200"] = int(k20.sum())
json.dump(out, open("v53b_star_and_vacpole.json", "w"), indent=1)
print(json.dumps(out, indent=1))
