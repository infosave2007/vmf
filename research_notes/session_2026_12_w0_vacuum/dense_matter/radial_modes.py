#!/usr/bin/env python3
"""Radial (fundamental-mode) stability of hadronic, bag and hybrid (bag core + Bridge8 envelope) stars.

Perturbation equations of Chandrasekhar (1964) in the Lagrangian form of Gondek, Haensel & Zdunik (1997, A&A 325,
217) / Kokkotas & Ruoff (2001, A&A 366, 565), variables xi = Delta r / r and Delta P, geometric units (km):
  xi'  = -(3 xi + DP/(Gamma P))/r - P' xi/(eps + P)
  DP'  = xi [w2 e^(lam-nu) (eps+P) r - 4 P'] + xi [P'^2 r/(eps+P) - 8 pi e^lam (eps+P) P r]
         + DP [P'/(eps+P) - 4 pi (eps+P) r e^lam]
  centre: DP = -3 Gamma P xi, surface: DP = 0; Gamma P = (eps + P) dP/deps (equilibrium sound speed).
Phase interface at P = p_t (Pereira, Flores & Lugones 2018, ApJ 860 12): [DP] = 0 always;
  rapid conversion: [xi - DP/(r P')] = 0;  slow conversion: [xi] = 0.
Validation: omega_0^2 must change sign at the maximum mass of the Bridge8 hadronic sequence and of the bag-star sequence.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import dm_core as D

HERE = Path(__file__).resolve().parent
T0 = time.time()
K, MSK = D.K_CONV, D.M_SUN_KM
FOURPI = 4.0 * math.pi


class Model:
    """eps(P), deps/dP in MeV/fm^3 with an optional interface pressure p_t (core above)."""

    def __init__(self, eps_dedp_out, eps_dedp_core=None, p_t=None):
        self.out, self.core, self.p_t = eps_dedp_out, eps_dedp_core, p_t

    def ed(self, P, side=None):
        if self.p_t is None:
            return self.out(P)
        if side == "core" or (side is None and P >= self.p_t):
            return self.core(P)
        return self.out(P)


def _rhs_factory(model, w2t, side_state):
    def rhs(r, v):
        m, P, nu, xi, dP = v
        Pp = max(P, 1e-14)
        e, dedp = model.ed(Pp, side_state["side"])
        eg, pg, mg = e * K, Pp * K, m * MSK
        fac = r * (r - 2 * mg)
        Pprime = -(eg + pg) * (mg + FOURPI * r ** 3 * pg) / fac
        el = r / (r - 2 * mg)
        GP = (eg + pg) / max(dedp, 1e-12)
        dm = FOURPI * r * r * eg / MSK
        dnu = 2 * (mg + FOURPI * r ** 3 * pg) / fac
        dxi = -(3 * xi + dP / GP) / r - Pprime * xi / (eg + pg)
        ddP = (xi * (w2t * math.exp(-nu) * el * (eg + pg) * r - 4 * Pprime)
               + xi * (Pprime ** 2 * r / (eg + pg) - 8 * math.pi * el * (eg + pg) * pg * r)
               + dP * (Pprime / (eg + pg) - FOURPI * (eg + pg) * r * el))
        return [dm, Pprime / K, dnu, dxi, ddP]
    return rhs


def shoot(model, Pc, w2, conv="rapid", p_surf=1e-6, nu_shift=None, max_step=0.02):
    """integrate background + perturbation for physical w2 [km^-2]; returns (DP(R) relative, M, R, nuR)."""
    if nu_shift is None:
        w2t = 0.0
    else:
        w2t = w2 * nu_shift
    side = {"side": "core" if (model.p_t is not None and Pc > model.p_t) else None}
    e_c, dedp_c = model.ed(Pc, side["side"])
    GPc = (e_c + Pc) / dedp_c * K
    r0 = 1e-6
    v = [FOURPI / 3 * r0 ** 3 * e_c * K / MSK, Pc, 0.0, 1.0, -3.0 * GPc]
    r = r0
    targets = []
    if model.p_t is not None and Pc > model.p_t:
        targets.append(("interface", model.p_t))
    targets.append(("surface", p_surf))
    scale = 1.0
    for kind, tgt in targets:
        rhs = _rhs_factory(model, w2t, side)

        def ev(rr, vv, t=tgt):
            return vv[1] - t
        ev.terminal, ev.direction = True, -1
        sol = solve_ivp(rhs, (r, 300.0), v, method="DOP853", rtol=1e-9, atol=1e-13, max_step=max_step, events=[ev])
        if sol.t_events[0].size == 0:
            raise RuntimeError("target not reached")
        r = float(sol.t_events[0][0])
        v = list(sol.y_events[0][0])
        scale = max(scale, float(np.max(np.abs(sol.y[4]))))
        if kind == "interface":
            m, P, nu, xi, dP = v
            mg, pg = m * MSK, P * K
            e_in = model.ed(P, "core")[0] * K
            e_out = model.ed(P * (1 - 1e-12), None if model.p_t is None else "out")[0] * K
            fac = r * (r - 2 * mg)
            Pp_in = -(e_in + pg) * (mg + FOURPI * r ** 3 * pg) / fac
            Pp_out = -(e_out + pg) * (mg + FOURPI * r ** 3 * pg) / fac
            if conv == "rapid":
                xi = xi + (dP / r) * (1.0 / Pp_out - 1.0 / Pp_in)
            v = [m, P * (1 - 1e-12), nu, xi, dP]
            side["side"] = "out"
    m, P, nu, xi, dP = v
    return dP / scale, m, r, nu


def omega0_sq(model, Pc, conv="rapid", w2_lo=-2.0, w2_hi=2.0, n=41):
    """lowest eigenvalue w0^2 [km^-2] and number of eigenvalues below 0 found on the scan."""
    _, M, R, nuR = shoot(model, Pc, 0.0, conv)
    mg = M * MSK
    nu_shift = math.exp(nuR) / (1 - 2 * mg / R)  # e^{-nu_true} = e^{-nu} * e^{nuR}/(1-2M/R)
    f = lambda w2: shoot(model, Pc, w2, conv, nu_shift=nu_shift)[0]
    grid = np.concatenate([-np.geomspace(abs(w2_lo), 1e-6, n // 2), np.geomspace(1e-6, w2_hi, n // 2)])
    vals = [f(w) for w in grid]
    roots = []
    for i in range(len(grid) - 1):
        if np.sign(vals[i]) != np.sign(vals[i + 1]):
            roots.append(brentq(f, grid[i], grid[i + 1], xtol=1e-12, rtol=1e-10))
    return {"Pc": Pc, "M": M, "R": R, "w0_sq_km-2": (roots[0] if roots else None),
            "n_negative_eigen_on_scan": int(sum(1 for x in roots if x < 0)), "roots_km-2": roots[:4],
            "f0_sign_at_w2_lo": float(np.sign(vals[0]))}


def main():
    import run_dense_matter as RD
    p8 = D.bridge8_params()
    tab, eos_h, info = RD.hadronic_bridge8(p8)
    edH = lambda P: eos_h.eps_dedp(P)
    out = {}
    # validation 1: Bridge8 hadronic sequence, w0^2 sign change at M_max (P_c = 377.5 MeV/fm^3 from partial_tov)
    hadr = Model(edH)
    rows = [omega0_sq(hadr, pc, w2_lo=-0.05, w2_hi=0.05) for pc in (250.0, 340.0, 420.0, 600.0)]
    def g(pc):
        r = omega0_sq(hadr, pc, w2_lo=-0.05, w2_hi=0.05)
        return r["w0_sq_km-2"]
    try:
        pc0 = brentq(g, 340.0, 420.0, xtol=0.05)
    except Exception as e:  # noqa: BLE001
        pc0 = None
    tovres = json.loads((HERE / "partial_tov.json").read_text())
    pcmax = tovres["V5_bridge8_reproduction"]["P_c_Mmax_MeV_fm3"]
    out["validation_hadronic"] = {"rows": rows, "Pc_w0eq0": pc0, "Pc_Mmax_TOV": pcmax,
                                  "rel": (pc0 / pcmax - 1) if pc0 else None,
                                  "pass": bool(pc0 is not None and abs(pc0 / pcmax - 1) < 0.01)}
    print(f"[{time.time() - T0:6.1f}s] hadronic validation {out['validation_hadronic']['Pc_w0eq0']} vs {pcmax}", flush=True)
    (HERE / "partial_radial.json").write_text(json.dumps(out, indent=1, default=float))
    # validation 2: quartic bag star (massless beta), zero crossing at Pc/B = 5.087
    B = D.B_QUARTIC; Bf = B / D.HC3
    bt = RD.bag_tables(B, "beta_massless")
    Pq, Eq = bt["p"] / D.HC3, bt["eps"] / D.HC3
    Pq[0] = 0.0
    dEdP = np.gradient(Eq, Pq)

    def edQ(P):
        return float(np.interp(P, Pq, Eq)), float(np.interp(P, Pq, dEdP))
    bag = Model(edQ)
    sh = lambda pc: omega0_sq(bag, pc, w2_lo=-5.0, w2_hi=5.0)["w0_sq_km-2"]
    rows_b = [omega0_sq(bag, f * Bf, w2_lo=-5.0, w2_hi=5.0) for f in (3.0, 4.5, 6.0, 9.0)]
    try:
        pcb = brentq(sh, 4.5 * Bf, 6.0 * Bf, xtol=1e-3 * Bf)
    except Exception:  # noqa: BLE001
        pcb = None
    pmax_b = tovres["pure_bag_stars"]["quartic|beta_massless"]["Pc_over_B"] * Bf
    out["validation_bag"] = {"rows": rows_b, "Pc_w0eq0_over_B": (pcb / Bf if pcb else None), "Pc_Mmax_over_B": pmax_b / Bf,
                             "pass": bool(pcb is not None and abs(pcb / pmax_b - 1) < 0.01)}
    print(f"[{time.time() - T0:6.1f}s] bag validation {out['validation_bag']['Pc_w0eq0_over_B']} vs {pmax_b / Bf}", flush=True)
    (HERE / "partial_radial.json").write_text(json.dumps(out, indent=1, default=float))
    # hybrids: Bridge8 envelope + massless bag core (quartic, MS517), rapid and slow conversion
    hyb_out = {}
    for name, Bv in (("quartic", D.B_QUARTIC), ("MS517", D.EVAC["MS517"])):
        h = tovres["hybrid_stars"][f"{name}|beta_massless"]
        p_t = h["p_t_MeV_fm3"]
        bt = RD.bag_tables(Bv, "beta_massless")
        Pq, Eq = bt["p"] / D.HC3, bt["eps"] / D.HC3
        Pq[0] = 0.0
        dEdP = np.gradient(Eq, Pq)
        edQ = (lambda P, Pq=Pq, Eq=Eq, dEdP=dEdP: (float(np.interp(P, Pq, Eq)), float(np.interp(P, Pq, dEdP))))
        mdl = Model(edH, edQ, p_t)
        Bfv = Bv / D.HC3
        pcs = [p_t * (1 - 1e-3), p_t * (1 + 1e-4), p_t * (1 + 1e-2), p_t * 1.5, p_t * 3.0, 5e3, 3e4, 2e5, 1e6]
        rows_h = []
        for pc in pcs:
            for conv in ("rapid", "slow"):
                try:
                    r = omega0_sq(mdl, pc, conv, w2_lo=-5.0, w2_hi=5.0, n=61)
                except Exception as e:  # noqa: BLE001
                    r = {"Pc": pc, "error": str(e)[:100]}
                r["conv"] = conv
                r["core"] = bool(pc > p_t)
                rows_h.append(r)
                print(f"[{time.time() - T0:6.1f}s] {name} Pc {pc:.1f} {conv}: w0^2 {r.get('w0_sq_km-2')} M {r.get('M')}", flush=True)
        hyb_out[name] = {"p_t": p_t, "rows": rows_h,
                         "any_core_config_stable_rapid": bool(any(r.get("core") and r.get("conv") == "rapid" and (r.get("w0_sq_km-2") or -1) > 0 for r in rows_h)),
                         "any_core_config_stable_slow": bool(any(r.get("core") and r.get("conv") == "slow" and (r.get("w0_sq_km-2") or -1) > 0 for r in rows_h))}
        out["hybrids"] = hyb_out
        (HERE / "partial_radial.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"done {time.time() - T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
