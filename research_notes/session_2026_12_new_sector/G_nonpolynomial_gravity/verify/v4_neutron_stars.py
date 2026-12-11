#!/usr/bin/env python3
"""Verifier, step 4: neutron stars in the h-class with an independently derived structure equation and own integrator.

Own derivation (from E_N ~ (r^3 h(psi))', E_f ~ N' r h'(psi), checked off-shell in v1 B1; matter enters as in GR):
   m' = 4 pi r^2 eps,  r^3 h(psi) = 2m  ->  ell^2 psi = G(u), u = 2 m ell^2/r^3,  f = 1 - r^2 psi,
   Phi' = (ln N)' + f'/(2f) = [ G'(u) (4 pi r P + 3 m/r^2) - r G(u)/ell^2 ] / f ,   P' = -(eps + P) Phi'.
(GR: G = u gives (m + 4 pi r^3 P)/(r^2 f).)  Integrated in ln P is avoided; plain (m, P) with LSODA and own unit constants.
Only the EOS tables (repo builders, the same as in E_eibi) are shared with the builder."""
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

sys.path.insert(0, "/home/user/vmf/verification")
sys.path.insert(0, "/home/user/vmf/research_notes/session_2026_12_new_sector/E_eibi")
import nvg_forward_band_propagation_audit as FB  # noqa: E402
import e2_neutron_stars as E2                    # noqa: E402

c, Gn, MeV = 299792458.0, 6.67430e-11, 1.602176634e-13
KC = Gn * MeV * 1e45 / c ** 4 * 1e6               # MeV/fm^3 -> km^-2
MSUN = 1.32712440018e20 / c ** 2 / 1e3
hbarc = 197.3269804
RHO_C = 1.05 * 859.0 ** 4 / 4 / hbarc ** 3
ELL = math.sqrt(3 / (8 * math.pi * RHO_C * KC))
GR = (lambda u: u, lambda u: 1.0)
GH = (lambda u: u / (1 + u), lambda u: 1 / (1 + u) ** 2)
GC = (lambda u: u * (1 - u), lambda u: 1 - 2 * u)
TW = {"GR": GR, "GH": GH, "GC": GC}


def star(eos, Pc, tw):
    g, dg = TW[tw]
    ec = eos.eps_dedp(Pc)[0] * KC
    r0 = 1e-4
    y0 = [4 * math.pi / 3 * r0 ** 3 * ec, Pc]

    def rhs(r, y):
        m, P = y
        if P <= 0:
            return [0.0, 0.0]
        e = eos.eps_dedp(P)[0] * KC
        p = P * KC
        u = 2 * m * ELL ** 2 / r ** 3
        f = 1 - r * r * g(u) / ELL ** 2
        dphi = (dg(u) * (4 * math.pi * r * p + 3 * m / r ** 2) - r * g(u) / ELL ** 2) / f
        return [4 * math.pi * r * r * e, -(e + p) * dphi / KC]

    ev = lambda r, y: y[1] - 1e-9
    ev.terminal, ev.direction = True, -1
    s = solve_ivp(rhs, [r0, 40.0], y0, events=ev, method="LSODA", rtol=1e-10, atol=[1e-16, 1e-14], max_step=0.02)
    return s.y[0, -1] / MSUN, s.t[-1], ec / KC / RHO_C


def scan(eos, tw):
    lp = np.linspace(math.log(10.0), math.log(eos.p_max * 0.999), 60)
    Ms = np.array([star(eos, math.exp(x), tw)[0] for x in lp])
    i = int(Ms.argmax())
    o = minimize_scalar(lambda x: -star(eos, math.exp(x), tw)[0], bounds=(lp[max(i - 1, 0)], lp[min(i + 1, len(lp) - 1)]),
                        method="bounded", options={"xatol": 1e-5})
    Mmax, Rmax, uc = star(eos, math.exp(o.x), tw)
    out = {"M_max": Mmax, "R_at_Mmax": Rmax, "u_centre_Mmax": uc, "at_table_end": bool(i == len(lp) - 1)}
    for Mt in (1.4, 2.0):
        if Mt < Mmax:
            x = brentq(lambda x: star(eos, math.exp(x), tw)[0] - Mt, lp[0], o.x, xtol=1e-9)
            M1, R1, u1 = star(eos, math.exp(x), tw)
            out[f"R_{Mt}"] = R1
            out[f"u_centre_{Mt}"] = u1
    return out


res = {"ell_km": ELL, "K_conv": KC, "rho_c": RHO_C}
t0 = time.time()
builder = json.loads(Path("/home/user/vmf/research_notes/session_2026_12_new_sector/G_nonpolynomial_gravity/g5_neutron_stars.json").read_text())
for name in ("TW99", "Bridge8"):
    tab, _ = E2.tw99_inputs() if name == "TW99" else E2.bridge8_inputs(31.0, 60.0)
    eos, _ = FB.build_eos(tab, crust="sly", match="eps", pressure="consistent")
    res[name] = {}
    for tw in ("GR", "GH", "GC"):
        r = scan(eos, tw)
        b = builder[name][tw]
        r["diff_vs_builder"] = {k: r[k] - b[k] for k in ("M_max", "R_1.4", "R_2.0") if k in r and b.get(k) is not None}
        res[name][tw] = r
        print(name, tw, r, round(time.time() - t0, 1), flush=True)
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
