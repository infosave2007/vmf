#!/usr/bin/env python3
"""Second Boltzmann code. CAMB needs rho_de>0, so rho_de is cut at a floor; the same cut table is given to CLASS as well.
Compared: chi2 minus LCDM. q of the r=1 minima of refit.json."""
import json, math, sys
from multiprocessing import Pool
import numpy as np
from scipy.interpolate import CubicSpline
import vlib as V
import refit as R


def camb_vec(q, h, L):
    import camb
    from camb.dark_energy import DarkEnergyPPF
    P, D = V.F8.PLANCK, None
    p = camb.CAMBparams()
    p.set_cosmology(H0=100 * h, ombh2=q[1], omch2=q[2], mnu=V.MNU, omk=0, tau=q[5], nnu=3.044)
    if L is not None:
        k = L.N > -4.0
        N, rho = L.N[k], np.maximum(L.rho[k], FLOOR)
        w = -1 - np.gradient(np.log(rho), N) / 3
        a = np.exp(N)
        D = DarkEnergyPPF(); D.set_w_a_table(np.concatenate([[1e-6, 0.98 * a[0]], a]), np.concatenate([[-1, -1], w])); p.DarkEnergy = D
    p.InitPower.set_params(As=q[4] * math.exp(2 * q[5]) * 1e-9, ns=q[3])
    p.set_for_lmax(2600, lens_potential_accuracy=1); p.NonLinear = camb.model.NonLinear_both
    r = camb.get_results(p)
    cl = r.get_total_cls(2600, CMB_unit="muK"); cal2 = q[6]**2
    out = [P["W_plik"] @ (P["plik_X_data"] - V.F8.plik_bins(cl[:, 0], cl[:, 3], cl[:, 1]) / cal2)]
    l = np.arange(2, len(cl)); ct = cl[2:, 0] * 2 * np.pi / l / (l + 1)
    out.append(np.array([(P["lowl_X_data"][i] - P["lowl_bweight"][(s := slice(P["lowl_blmin"][i], P["lowl_blmax"][i] + 1))] @ ct[s] / cal2) / P["lowl_X_sig"][i] for i in range(2)]))
    pp = np.concatenate([r.get_lens_potential_cls(2600)[:, 0], np.zeros(200)])
    out.append(P["W_lens"] @ (P["lens_bandpowers"] - np.array([P[f"lens_win_w_{i}"] @ pp[P[f"lens_win_ell_{i}"]] + P[f"lens_dwin_w_{i}"] @ pp[P[f"lens_dwin_ell_{i}"]] - P["lens_fid_corr"][i - 1] for i in range(1, 10)])))
    rd = r.get_derived_params()["rdrag"]; bao = []
    for z, kind in zip(P["desi_z"], P["desi_qty"]):
        a, b = r.comoving_radial_distance(float(z)), 299792.458 / r.hubble_parameter(float(z))
        bao.append({"DM_over_rs": a, "DH_over_rs": b, "DV_over_rs": (z * a * a * b)**(1 / 3)}[str(kind)] / rd)
    out.append(P["W_desi"] @ (np.array(bao) - P["desi_val"])); out.append(np.array([(q[5] - 0.0544) / 0.0073, (q[6] - 1) / 0.0025]))
    g = np.linspace(0, 2.4, 1500); chi = CubicSpline(g, r.comoving_radial_distance(g))
    out += [V.F8.sn_residual(n, chi) for n in V.SN]
    return np.concatenate(out)


FLOOR = 0.002


def cut(L):
    rho = np.maximum(L.rho, FLOOR)
    L.p = np.where(L.rho > FLOOR, L.p, -FLOOR); L.rho = rho
    return L


def job(f):
    q = np.array(f["q"]); m = V.mask(f["data"], V.sizes()); chi = lambda v: float(v[m] @ v[m])  # noqa: E731
    if f["model"] == "lcdm":
        return {"model": "lcdm", "data": f["data"], "CLASS": chi(V.class_vector(q, f["h"], None, "k")[0]), "CAMB": chi(camb_vec(q, f["h"], None))}
    mk = lambda h: V.Late(V.omega_m(q, h), h, f["c_de"], f["delta0"], r=f["r"], n=2001)  # noqa: E731
    L = mk(f["h"]); mn = float(L.rho.min())
    full = chi(V.class_vector(q, f["h"], L, "k")[0])
    # the cut changes the distance to last scattering; restore the acoustic angle by a small shift of h
    x = lambda L: np.maximum(L.rho, FLOOR) + L.m + L.rad  # noqa: E731
    dist = lambda L, X: np.trapezoid(np.exp(-L.N) / np.sqrt(X), L.N) / L.h  # noqa: E731
    from scipy.optimize import brentq
    goal = dist(L, L.x) * 1.0
    h = brentq(lambda h: dist(M := mk(h), x(M)) - goal, f["h"] - 0.03, f["h"] + 0.03, xtol=1e-6)
    M = cut(mk(h))
    M.scr = M.scr * 0 + M.scr
    return {"model": f["model"], "delta0": f["delta0"], "data": f["data"], "min_rho_de": mn, "h_shift": h - f["h"], "CLASS_uncut": full,
            "CLASS_cut": chi(V.class_vector(q, h, M, "k")[0]), "CAMB_cut": chi(camb_vec(q, h, M))}


if __name__ == "__main__":
    F = json.loads((R.HERE / "refit.json").read_text())["fits"]
    F = [f for f in F if f["model"] == "lcdm" or f["delta0"] in (0.04, 0.3) and f["model"] == "r1"]
    with Pool(2, V.prepare) as p:
        rows = p.map(job, F, chunksize=1)
    L = {r["data"]: r for r in rows if r["model"] == "lcdm"}
    for r in rows:
        if r["model"] != "lcdm":
            r.update(CLASS_minus_LCDM=r["CLASS_uncut"] - L[r["data"]]["CLASS"], CLASS_cut_minus_LCDM=r["CLASS_cut"] - L[r["data"]]["CLASS"], CAMB_cut_minus_LCDM=r["CAMB_cut"] - L[r["data"]]["CAMB"])
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    (R.HERE / "camb_check.json").write_text(json.dumps(rows, indent=1))
