#!/usr/bin/env python3
"""G step 5 (C8): neutron stars in the h-class (GH and GC towers), ell from rho_c = U_W(0).

Structure equations (from the reduced action S ~ Int N d/dr[r^3 h(psi)] + matter, checked in g1: E_N = 2 (r^3 h)', E_f = 2 N' r h'(psi);
unified first law dm = 4 pi r^2 eps dr):
    m' = 4 pi r^2 eps,   u = 2 m ell^2/r^3,   f = 1 - (r^2/ell^2) G(u),
    (ln N)' = 4 pi r (eps + P) G'(u)/f          [h'(psi) = 1/G'(u)],
    P' = -(eps + P) [ (ln N)' + f'/(2f) ],   f' = -2 r G/ell^2 - G'(u) (2 m'/r - 6 m/r^2).
GR is G(u) = u.  The gravitational mass seen outside is M = m(R) (exterior f = 1 - (r^2/ell^2) G(2 M ell^2/r^3)).
EOS: the producer's TW99 and Bridge8 (J = 31, L = 60) tables with the SLy crust, exactly as in E_eibi (imported, unchanged).
Tidal deformability is not computed (needs the non-spherical perturbation equations of the 4D lift): joint 8-term test not feasible.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.integrate import solve_ivp

VER = Path("/home/user/vmf/verification")
EDIR = Path("/home/user/vmf/research_notes/session_2026_12_new_sector/E_eibi")
sys.path.insert(0, str(VER))
sys.path.insert(0, str(EDIR))
import nvg_heldout_joint_likelihood_audit as JL  # noqa: E402
import nvg_forward_band_propagation_audit as FB  # noqa: E402
import e2_neutron_stars as E2                    # noqa: E402  (only tw99_inputs / bridge8_inputs are used)

OUT = Path(__file__).with_suffix(".json")
K, MS = JL.K_CONV, JL.M_SUN_KM
ELL = json.loads(Path(__file__).with_name("g3_tests.json").read_text())["constants"]["ell_km"]
P_SURF = 1e-9
GRAV = {
    "GR": (lambda u: u, lambda u: 1.0),
    "GH": (lambda u: u / (1 + u), lambda u: 1 / (1 + u) ** 2),
    "GC": (lambda u: u * (1 - u), lambda u: 1 - 2 * u),
}


def star(eos, Pc, grav):
    Gf, dG = GRAV[grav]
    ec, _ = eos.eps_dedp(Pc)
    r0 = 1e-5
    m0 = 4 * math.pi / 3 * r0 ** 3 * ec * K

    def rhs(r, y):
        m, P = y
        if P <= 0:
            return [0.0, 0.0]
        eps, _ = eos.eps_dedp(P)
        ek, pk = eps * K, P * K
        dm = 4 * math.pi * r * r * ek
        u = 2 * m * ELL ** 2 / r ** 3
        g, dg = Gf(u), dG(u)
        f = 1 - r * r * g / ELL ** 2
        dlnN = 4 * math.pi * r * (ek + pk) * dg / f
        fp = -2 * r * g / ELL ** 2 - dg * (2 * dm / r - 6 * m / r ** 2)
        dP = -(ek + pk) * (dlnN + fp / (2 * f)) / K
        return [dm, dP]

    ev = lambda r, y: y[1] - P_SURF
    ev.terminal, ev.direction = True, -1
    sol = solve_ivp(rhs, [r0, 60.0], [m0, Pc], events=ev, rtol=1e-9, atol=[1e-14, 1e-13], max_step=0.05, method="DOP853")
    R = float(sol.t_events[0][0]) if len(sol.t_events[0]) else float(sol.t[-1])
    M = float(sol.y[0, -1]) / MS
    return M, R, ec


def branch(eos, grav, n=70):
    Pcs = np.logspace(math.log10(8.0), math.log10(eos.p_max * 0.999), n)
    rows = [(pc, *star(eos, pc, grav)) for pc in Pcs]
    arr = np.array(rows)
    i = int(np.argmax(arr[:, 1]))
    # refine the maximum
    lo, hi = Pcs[max(i - 1, 0)], Pcs[min(i + 1, n - 1)]
    fine = np.array([(pc, *star(eos, pc, grav)) for pc in np.linspace(lo, hi, 25)])
    j = int(np.argmax(fine[:, 1]))
    Mmax, R_Mmax, Pc_max, ec_max = fine[j, 1], fine[j, 2], fine[j, 0], fine[j, 3]
    st = arr[: i + 1]
    out = {"M_max": float(Mmax), "R_at_Mmax": float(R_Mmax), "Pc_Mmax": float(Pc_max), "eps_c_Mmax": float(ec_max),
           "u_centre_Mmax": float(ec_max / RHO_C), "max_interior_at_table_end": bool(i == n - 1)}
    for Mt in (1.4, 2.0, 1.34, 1.418, 1.44, 2.07):
        if st[:, 1].min() < Mt < Mmax:
            # interpolate in ln Pc on the stable branch, then recompute
            lp = np.interp(Mt, st[:, 1], np.log(st[:, 0]))
            for _ in range(3):
                M1, R1, e1 = star(eos, math.exp(lp), grav)
                k = int(np.searchsorted(st[:, 1], Mt))
                k = min(max(k, 1), len(st) - 1)
                slope = (st[k, 1] - st[k - 1, 1]) / (math.log(st[k, 0]) - math.log(st[k - 1, 0]))
                lp += (Mt - M1) / slope
            M1, R1, e1 = star(eos, math.exp(lp), grav)
            out[f"R_{Mt}"] = float(R1)
            out[f"M_check_{Mt}"] = float(M1)
            out[f"u_centre_{Mt}"] = float(e1 / RHO_C)
            out[f"u_surface_{Mt}"] = float(2 * M1 * MS * ELL ** 2 / R1 ** 3)
        else:
            out[f"R_{Mt}"] = None
    return out


HBARC = 197.3269804
RHO_C = 1.05 * 859.0 ** 4 / 4 / HBARC ** 3          # MeV/fm^3
res = {"ell_km": ELL, "rho_c_MeV_fm3": RHO_C, "P_surf": P_SURF,
       "E_eibi_GR_regression_targets": {"TW99": [2.076, 12.34, 11.41], "Bridge8": [2.097, 12.95, 12.37]}}
t0 = time.time()
for name in ("TW99", "Bridge8"):
    tab, nuc = E2.tw99_inputs() if name == "TW99" else E2.bridge8_inputs(31.0, 60.0)
    eos, info = FB.build_eos(tab, crust="sly", match="eps", pressure="consistent")
    res[name] = {}
    for grav in ("GR", "GH", "GC"):
        res[name][grav] = branch(eos, grav)
        print(name, grav, res[name][grav], round(time.time() - t0, 1), flush=True)
    for grav in ("GH", "GC"):
        g, b = res[name][grav], res[name]["GR"]
        res[name][grav + "_minus_GR"] = {"dM_max": g["M_max"] - b["M_max"],
                                         "dR_1.4_km": (g["R_1.4"] - b["R_1.4"]) if g["R_1.4"] and b["R_1.4"] else None,
                                         "dR_2.0_km": (g["R_2.0"] - b["R_2.0"]) if g["R_2.0"] and b["R_2.0"] else None}
        print(name, grav, "shift", res[name][grav + "_minus_GR"], flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))

# partial statistic (declared as partial, not the pre-registered 8-term test): the 5 mass/radius terms with STATIC radii
# (no rotation correction, no Lambda-tilde, nuclear terms 7-8 unchanged by gravity), same data and two-piece Gaussians as JL.
from scipy.special import log_ndtr
def partial(br):
    D = JL.DATA
    c, z = {}, {}
    m0, s0 = D["1_Mmax_J0740"]["m"], D["1_Mmax_J0740"]["sigma"]
    z["Mmax"] = (br["M_max"] - m0) / s0
    c["Mmax"] = float(-2 * log_ndtr(z["Mmax"]))
    for term, key in (("2_R207_J0740", "R_2.07"), ("3_R134_J0030", "R_1.34"), ("4_R1418_J0437", "R_1.418"), ("5_R144_J0614", "R_1.44")):
        v = br.get(key)
        if v is None:
            v = br["R_at_Mmax"]
        d = D[term]
        sg = d["sp"] if v > d["c"] else d["sm"]
        z[term] = (v - d["c"]) / sg
        c[term] = z[term] ** 2
    return {"chi2_5_terms_static": float(sum(c.values())), "z": z, "max_abs_z_radius_terms": max(abs(v) for k, v in z.items() if k != "Mmax")}
for name in ("TW99", "Bridge8"):
    res[name]["partial_5_term_static"] = {g: partial(res[name][g]) for g in ("GR", "GH", "GC")}
    print(name, "partial", json.dumps(res[name]["partial_5_term_static"]))
res["partial_note"] = ("5 of the 8 pre-registered terms with static radii; GW170817 Lambda-tilde is missing (it would grow with the radius); "
                       "this is NOT the declared S test and is reported for orientation only")
res["C8_shift_rule (TW99 M_max >= 2.07)"] = {g: bool(res["TW99"][g]["M_max"] >= 2.07) for g in ("GH", "GC")}
res["joint_8_term_test"] = "not feasible: tidal deformability and rotation need the non-spherical equations of the 4D lift, which are not known"
OUT.write_text(json.dumps(res, indent=1, default=float))
print("done", res["C8_shift_rule (TW99 M_max >= 2.07)"])
