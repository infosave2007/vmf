"""Variant builder, slices and delta N derivatives shared by the F2-F7 scripts."""
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from h2core import (G_STAR, GEV_IN_INV_MPC, MAIN, M_PL_GEV, OMEGA_R_H2, PHI_FREEZE_40, SETS, Model, Params, calibrate, late_universe, step)

HERE = Path(__file__).parent
CACHE = Path(__import__("os").environ.get("UNI_CACHE", "/tmp/uni/work_cycle"))
PHASE = 1.309018009          # attractor phase of the bounce for P=40; refined by build()
A_S, N_S, K_PIVOT = 2.1e-9, 0.965, 0.05
Q1 = json.loads((HERE / "f6_gravitons.json").read_text())["q1_over_hbar"] if (HERE / "f6_gravitons.json").exists() else 0.015243
DNEFF = 2.8588097749180634


def hbar(E_b):
    return (E_b / M_PL_GEV)**4


def build(name, variant="A", chi0=0.5, phase=PHASE, **kw):
    """Calibrated model. A: m fitted. C: P fitted, radiation of 4 scalars made at the bounce."""
    E_b = kw.get("E_b", 2.2e16)
    if variant == "C":
        kw = {"m": 1e-17, **kw}
        kw["R0"] = kw.pop("n_scalars", 4) * hbar(E_b) * Q1
        fit_P = True
        kw.setdefault("P", 47.0)
    else:
        # for chi0>1.8 chi dominates before it rolls: rho~m^2 chi0^2/2 at the fixed freeze point
        kw = {"m": 1.8e-11 / chi0**2 if chi0 < 1.8 else 7.8e-12 / chi0, **kw}
        fit_P = False
    M, info = calibrate(name, fit_P=fit_P, phi_b=phase, chi0=chi0, **kw)
    for _ in range(3):
        end = M.cycle(phase, chi0)["phase_end"]
        if abs(end - phase) < 1e-9:
            break
        phase = end
        start = {**kw, "m": M.p.m, "P": M.p.P}
        M, info = calibrate(name, fit_P=fit_P, phi_b=phase, chi0=chi0, **start)
    info["phase"] = phase
    return M, info


def slices(info):
    """H on the radiation, matter and today slices."""
    d, late, x0 = info["set"], info["late"], info["x0"]
    om, orr = d["omega_m"] * x0, late["omega_r"] * x0
    H = lambda z: math.sqrt((om * (1 + z)**3 + orr * (1 + z)**4) / 3)  # noqa: E731
    return {"radiation": H(1e9), "matter": H(30.0), "today": info["H0"]}


def deltaN(M, info, names=("radiation", "matter", "today"), h=0.04, chi=None):
    """First and second derivative of N(H fixed) with respect to chi_0 (not its logarithm), and of phi_freeze."""
    chi = chi or M.p.chi0
    H = slices(info)
    grid = [chi * math.exp(j * h) for j in (-2, -1, 0, 1, 2)]
    out = {}
    rows = {n: [M.cycle(info["phase"], c, stop_H=H[n]) for c in grid] for n in names}

    def derivs(f):
        d1 = (f[0] - 8 * f[1] + 8 * f[3] - f[4]) / (12 * h)
        d2 = (-f[0] + 16 * f[1] - 30 * f[2] + 16 * f[3] - f[4]) / (12 * h * h)
        return d1 / chi, (d2 - d1) / chi**2
    for n in names:
        d1, d2 = derivs([r["N_stop"] for r in rows[n]])
        out[n] = {"N1": d1, "N2": d2, "fNL": 5 / 6 * d2 / d1**2}
    r = rows[names[-1]]
    f1, _ = derivs([q["phi_freeze"] for q in r])
    m1, _ = derivs([math.log(q["M"]) for q in r])
    r1, _ = derivs([math.log(q["R"]) for q in r])
    z = out["radiation"]["N1"]
    out["dN_dlnchi0_radiation"] = z * chi
    out["R_matter"] = out["matter"]["N1"] / z if "matter" in names else None
    out["R_today"] = out["today"]["N1"] / z if "today" in names else None
    out["dphi_freeze_dzeta"] = f1 / z
    # S = delta ln(n_m) - (3/4) delta ln(rho_r)
    out["S_mr_over_zeta"] = (m1 - 0.75 * r1) / z
    return out


def save(name, payload):
    f = lambda o: float(o) if isinstance(o, np.floating) else (o.tolist() if isinstance(o, np.ndarray) else str(o))  # noqa: E731
    (HERE / name).write_text(json.dumps(payload, indent=1, default=f) + "\n")
