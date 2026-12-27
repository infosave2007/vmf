"""Isocurvature of quanta under modulated reheating, with CAMB and a vector of initial conditions (the block used CLASS). Tables of V8: plik-lite, low TT, lensing, DESI DR2.
Separate universes: on slices of equal phi after the bounce the density of quanta does not know about chi, thermal radiation is multiplied by 1+g chi, matter by its power 3/4:
zeta_gamma=zeta_nu=zeta_m=g chi/4, zeta_q=0. All free-streaming radiation together: S = 3(zeta_nu,eff-zeta_gamma) = -3 zeta_gamma dN/N.
Signs and amplitudes of the CAMB modes were read off from time evolution at early times: entry -1 of mode 1 gives a positive late matter contrast, i.e. zeta=+1;
mode 4 gives delta_nu=1, delta_gamma=-R_nu/R_gamma, matter 0; modes 2, 3 give delta_c=1, delta_b=1.
Usage: r4_isocurvature.py   (UNI_SCRATCH, CUSCUTON_VERIF)"""
import json, math, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CC = Path(os.environ.get("CUSCUTON_VERIF", "/home/user/infosave2007/cuscuton-cycles/verification"))
sys.path[:0] = [str(CC), str(CC / "likelihood")]
import numpy as np, camb
import fit_v8 as f
f.load_planck(Path(os.environ["UNI_SCRATCH"]) / "data" / next(iter(f.SOURCES)))
L = f.PLANCK


def vector(dN, sgn=1.0):
    n = 3.044 + dN
    r = 0.22711 * n                      # R_nu/R_gamma
    fq = 0.22711 * dN / (1 + r)
    A = -3 * dN / n / (0.75 * (1 + r)) * sgn
    return [-(1 - sgn * fq), -0.75 * r * A, -0.75 * r * A, A, 0.0]


def residual(p, dN, iso, w_table=None):
    P = camb.CAMBparams()
    P.set_cosmology(H0=p[0], ombh2=p[1], omch2=p[2], mnu=0.06, tau=p[5], nnu=3.044 + dN)
    if w_table is not None:
        P.DarkEnergy = camb.dark_energy.DarkEnergyPPF()
        P.DarkEnergy.set_w_a_table(*w_table)
    P.InitPower.set_params(As=p[4] * 1e-9, ns=p[3])
    if iso:
        P.scalar_initial_condition = "initial_vector"
        P.InitialConditionVector = vector(dN, iso)
    P.set_for_lmax(2600, lens_potential_accuracy=1)
    P.NonLinear = camb.model.NonLinear_both
    r = camb.get_results(P)
    cl = r.get_total_cls(2600, CMB_unit="muK")
    c2 = p[6]**2
    out = [L["W_plik"] @ (L["plik_X_data"] - f.plik_bins(cl[:, 0], cl[:, 3], cl[:, 1]) / c2)]
    ell = np.arange(2, len(cl))
    ctt = cl[2:, 0] * 2 * np.pi / ell / (ell + 1)
    for i in range(2):
        s = slice(L["lowl_blmin"][i], L["lowl_blmax"][i] + 1)
        out.append([(L["lowl_X_data"][i] - L["lowl_bweight"][s] @ ctt[s] / c2) / L["lowl_X_sig"][i]])
    pp = r.get_lens_potential_cls(2600)[:, 0]
    out.append(L["W_lens"] @ np.array([L["lens_bandpowers"][i - 1] - (L[f"lens_win_w_{i}"] @ pp[L[f"lens_win_ell_{i}"]] + L[f"lens_dwin_w_{i}"] @ pp[L[f"lens_dwin_ell_{i}"]] - L["lens_fid_corr"][i - 1]) for i in range(1, 10)]))
    rd, bao = r.get_derived_params()["rdrag"], []
    for z, kind in zip(L["desi_z"], L["desi_qty"]):
        dm, dh = r.comoving_radial_distance(float(z)), 299792.458 / r.hubble_parameter(float(z))
        bao.append({"DM_over_rs": dm, "DH_over_rs": dh, "DV_over_rs": (z * dm * dm * dh)**(1 / 3)}[str(kind)] / rd)
    out.append(L["W_desi"] @ (np.array(bao) - L["desi_val"]))
    out.append([(p[5] - 0.0544) / 0.0073, (p[6] - 1) / 0.0025])
    return np.concatenate(out)


SC = np.array(f.STEP)


def fit(p, dN, iso, J=None):
    fun = lambda p: residual(p, dN, iso)
    if J is None: J = np.column_stack([(fun(p + 0.3 * SC * e) - fun(p - 0.3 * SC * e)) / 0.6 for e in np.eye(7)])
    r = fun(p)
    for _ in range(5):
        q = p - SC * np.linalg.lstsq(J, r, rcond=None)[0]
        n = fun(q)
        if n @ n > r @ r - 0.005: break
        p, r = q, n
    return float(r @ r), p, J


if __name__ == "__main__":
    p = np.array([68.3, 0.0225, 0.1178, 0.970, 2.11, 0.058, 1.0])
    _, p, _ = fit(p, 0.0, 0)
    rows = []
    c0, p, J = fit(p, 0.0, 0)
    print("LCDM", c0, p, flush=True)
    for dN in (0.0269, 0.0534, 0.076, 0.17, 0.3205):
        a, pa, J = fit(p, dN, 0)
        b, pb, _ = fit(pa, dN, 1.0)
        rows.append({"dNeff": dN, "chi2_adiabatic": a, "chi2_isocurvature": b, "rise": b - a, "rise_from_LCDM": b - c0, "n_s": [pa[3], pb[3]], "h": [pa[0] / 100, pb[0] / 100]})
        print(rows[-1], flush=True)
        (HERE / "r4_isocurvature.json").write_text(json.dumps({"chi2_LCDM": c0, "rows": rows}, indent=1, default=float))
        p = pa
