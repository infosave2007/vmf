#!/usr/bin/env python3
"""Task J (b), CONDITIONAL part: tensor sector of the generic-direction quadratic form of the SECONDARY action A
(arXiv:2509.19016, R + sum_{n>=3} alpha_n Z_(n), alpha_n = -ell^(2(n-1))/(n-2), i.e. h = psi/(1-ell^2 psi) - ell^2 psi^2)
on its own radiation FLRW background.  The primary action B has no quadratic form on FLRW (j2), so nothing of this
kind exists for it.

Method (numerical, mp 80 digits; no symbolic step):
  metric  ds^2 = -dt^2 + a^2 [e^{eps A} dx^2 + e^{-eps A} dy^2 + dz^2],  A = A(t, z)   (unimodular '+' tensor mode)
        = gbar + eps*h1(J) + eps^2*h2(J) + ...,   J = (A, A_t, A_z, A_tt, A_tz, A_zz) at a point (a = 1 there).
  The generic quadratic form Q (exists by tests D1-D3 of j2) is evaluated on the non-generic jet h1 by polarisation
  with a generic jet g:  Q[h1] = (Q[g+2h1] + Q[g-2h1] - 2Q[g])/8, and the second-order metric term adds L1[h2].
  This gives  L2 = a^3 sum c_IJ J_I J_J.   In Fourier space (physical wavenumber p) and after integration by parts:
     L2 ~ a^3 { c44 A_tt^2 + (1/2)(G_T + g2 p^2) A_t^2 - (1/2)(F_T p^2 + f4 p^4) A^2 },
     G_T = 2 (c22 - d/dt c24 - 3H c24),  g2 = 2 (c55 + 2 c46),  f4 = -2 c66,
     F_T = -2 { c33 - d/dt(c35 - c26) - H (c35 - c26) - [d2/dt2 c46 + 2H d/dt c46 + (Hdot + H^2) c46] }.
  GR: c44 = 0, G_T = F_T = 1, g2 = f4 = 0.   Dispersion (WKB): 2 c44 w^4 + (G_T + g2 p^2) w^2 - (F_T p^2 + f4 p^4) = 0.
  Extra (Ostrogradsky) tensor mode at p = 0: w^2 = m^2 = -G_T/(2 c44).
Units ell = 1."""
from __future__ import annotations

import json
import random
import sys
import time

import mpmath as mp

import j_engine as E
import j_tests as T
from j_tests import f

t0 = time.time()
NMAX = 140
rng = random.Random(5005)
G1 = E.random_jet(rng, T.conv)
G2 = E.random_jet(rng, T.conv)
NAMES = ["A", "At", "Az", "Att", "Atz", "Azz"]


def L_tower(j, nmax=NMAX, only=None):
    inv = E.invariants(*j, T.HALF, T.ONE)
    if only == "GR":
        return inv["R"]
    Z = E.Z_tower(inv, nmax if only is None else max(only, 5), T.ONE)
    if only is not None:
        return Z[only]
    return inv["R"] + sum(-Z[n] / (n - 2) for n in range(3, nmax + 1))


def tensor_jets(J, H, Hd):
    """first-order jet h1 (xx = +, yy = -) and second-order jet h2 (xx = yy = + a^2 A^2/2) of the unimodular tensor mode."""
    A0, At, Az, Att, Atz, Azz = J

    def build(F, sx, sy):
        F0, Ft, Fz, Ftt, Ftz, Fzz = F
        g0, g1, g2 = E.empty_jet(4, zero=mp.mpf(0))
        for i, s in ((1, sx), (2, sy)):
            g0[i][i] = s * F0
            g1[i][i][0] = s * (2 * H * F0 + Ft)
            g1[i][i][3] = s * Fz
            g2[i][i][0][0] = s * ((2 * Hd + 4 * H * H) * F0 + 4 * H * Ft + Ftt)
            g2[i][i][0][3] = g2[i][i][3][0] = s * (2 * H * Fz + Ftz)
            g2[i][i][3][3] = s * Fzz
        return g0, g1, g2

    h1 = build(J, 1, -1)
    F2 = (A0 * A0 / 2, A0 * At, A0 * Az, At * At + A0 * Att, At * Az + A0 * Atz, Az * Az + A0 * Azz)
    h2 = build(F2, 1, 1)
    return h1, h2


def coeffs(H, Hd, Lf, g=G1, eps_rel=mp.mpf("1e-14")):
    """c_IJ of the tensor quadratic form at one background point."""
    bg = T.jet_flrw(H, Hd)
    scale = max(abs(Hd), H * H)
    e = eps_rel * scale

    def Lp(h, sgn=1):
        return Lf(E.add_jets(bg, h, 1, sgn * e))

    def even(h):   # (L(e h) + L(-e h))/2  (the background value cancels in the combinations used below)
        return (Lp(h, 1) + Lp(h, -1)) / 2

    def odd(h):
        return (Lp(h, 1) - Lp(h, -1)) / (2 * e)

    ev_g = even(g)
    od_g = odd(g)

    def QT(J):
        h1, h2 = tensor_jets(J, H, Hd)
        q = (even(E.add_jets(g, h1, 1, 2)) + even(E.add_jets(g, h1, 1, -2)) - 2 * ev_g) / (8 * e * e)
        l1 = odd(E.add_jets(g, h2, 1, 1)) - od_g
        return q + l1

    unit = lambda i: [mp.mpf(1) if k == i else mp.mpf(0) for k in range(6)]
    diag = [QT(unit(i)) for i in range(6)]
    c = {}
    for i in range(6):
        c[(i, i)] = diag[i]
        for k in range(i + 1, 6):
            J = [a + b for a, b in zip(unit(i), unit(k))]
            c[(i, k)] = (QT(J) - diag[i] - diag[k]) / 2
    return c


def canonical(bgfun, s, sdot_fun, Lf, g=G1, rel_step=mp.mpf("1e-5")):
    """bgfun(s) -> (H, Hdot); sdot_fun(s) -> ds/dt.  Returns the canonical tensor coefficients at s."""
    ds = rel_step * (abs(s) if s != 0 else 1)
    pts = [s - ds, s, s + ds]
    cs = [coeffs(*bgfun(p), Lf, g) for p in pts]
    H, Hd = bgfun(s)
    sd = sdot_fun(s)
    sdd = (sdot_fun(s + ds) - sdot_fun(s - ds)) / (2 * ds) * sd  # d/dt(sdot) = sdot' * sdot

    def d1(key):
        return (cs[2][key] - cs[0][key]) / (2 * ds) * sd

    def d2(key):
        c2 = (cs[2][key] - 2 * cs[1][key] + cs[0][key]) / ds ** 2
        c1 = (cs[2][key] - cs[0][key]) / (2 * ds)
        return c2 * sd * sd + c1 * sdd

    c = cs[1]
    k = lambda a, b: (NAMES.index(a), NAMES.index(b))
    c22, c24, c33, c35, c26, c46, c44, c55, c66 = (c[k("At", "At")], c[k("At", "Att")], c[k("Az", "Az")], c[k("Az", "Atz")],
                                                    c[k("At", "Azz")], c[k("Att", "Azz")], c[k("Att", "Att")], c[k("Atz", "Atz")],
                                                    c[k("Azz", "Azz")])
    GT = 2 * (c22 - d1(k("At", "Att")) - 3 * H * c24)
    g2 = 2 * (c55 + 2 * c46)
    f4 = -2 * c66
    FT = -2 * (c33 - (d1(k("Az", "Atz")) - d1(k("At", "Azz"))) - H * (c35 - c26)
               - (d2(k("Att", "Azz")) + 2 * H * d1(k("Att", "Azz")) + (Hd + H * H) * c46))
    # symmetry checks: shift symmetry (all c_{A,*} = 0) and parity in z (odd number of z-derivatives = 0)
    shift = max(abs(c[(0, j)]) for j in range(6))
    odd_pairs = [k("At", "Az"), k("At", "Atz"), k("Az", "Att"), k("Az", "Azz"), k("Att", "Atz"), k("Atz", "Azz")]
    par = max(abs(c[p]) for p in odd_pairs)
    return {"H": H, "Hd": Hd, "c44": c44, "GT": GT, "g2": g2, "FT": FT, "f4": f4, "shift_check": shift, "parity_check": par,
            "raw": {f"{NAMES[i]}*{NAMES[j]}": c[(i, j)] for (i, j) in c}}


# ----------------------------------------------------------------------------------------------- backgrounds
def hA(y):
    return y / (1 - y) - y * y


def hAp(y):
    return 1 / (1 - y) ** 2 - 2 * y


def bg_tower_rad(x):
    """radiation background of the A tower: h_A(H^2) = x, Hdot = -2 h_A/h_A'."""
    x = mp.mpf(x)
    y = mp.findroot(lambda yy: hA(yy) - x, x / (1 + x))
    return mp.sqrt(y), -2 * x / hAp(y)


def xdot(x):
    H, _ = bg_tower_rad(x)
    return -4 * H * x


def pack(r):
    m2 = -r["GT"] / (2 * r["c44"]) if r["c44"] != 0 else mp.inf
    cT2 = r["FT"] / r["GT"]
    disc = r["g2"] ** 2 + 8 * r["c44"] * r["f4"]
    uv = None
    if r["c44"] != 0:
        if disc >= 0:
            uv = [f((-r["g2"] + s * mp.sqrt(disc)) / (4 * r["c44"]), 8) for s in (1, -1)]
        else:
            uv = "complex"
    return {"ell*H": f(r["H"], 10), "ell^2*H^2": f(r["H"] ** 2, 10), "ell^2*Hdot": f(r["Hd"], 10), "G_T": f(r["GT"], 10), "F_T": f(r["FT"], 10),
            "c_T^2=F_T/G_T": f(cT2, 10), "c44 (coefficient of A_tt^2, units ell^2)": f(r["c44"], 10), "g2": f(r["g2"], 10), "f4": f(r["f4"], 10),
            "m^2*ell^2 = -G_T/(2 c44)": f(m2, 10), "|m^2|/H^2": f(abs(m2) / r["H"] ** 2, 6),
            "UV (w/p)^2 roots of 2c44 v^2 + g2 v - f4 = 0": uv,
            "shift_symmetry_check_max|c_A*|": f(r["shift_check"], 3), "parity_check_max|odd|": f(r["parity_check"], 3)}




def main():
    out = {"script": "j4_tensor_A.py", "dps": mp.mp.dps, "nmax": NMAX,
           "status": "CONDITIONAL: generic-direction quadratic form of the secondary action A only",
           "normalisation": "L2 = a^3{c44 A_tt^2 + (1/2)(G_T + g2 p^2)A_t^2 - (1/2)(F_T p^2 + f4 p^4)A^2}; GR: G_T = F_T = 1, others 0"}
    x03 = mp.mpf("0.3")
    H3, Hd3 = bg_tower_rad(x03)

    # --- checks of the pipeline with known answers (all on the tower background at x = 0.3)
    r = canonical(bg_tower_rad, x03, xdot, lambda j: L_tower(j, only="GR"))
    out["check_GR_alone_x=0.3 (expect G_T = F_T = 1, rest 0)"] = pack(r)
    print("GR", out["check_GR_alone_x=0.3 (expect G_T = F_T = 1, rest 0)"], round(time.time() - t0, 1), flush=True)
    r = canonical(bg_tower_rad, x03, xdot, lambda j: L_tower(j, only=2))
    out["check_Z2=GaussBonnet/2 (expect all 0: topological)"] = {k: f(r[k], 6) for k in ("c44", "GT", "g2", "FT", "f4")}
    out["check_Z2_raw_c_IJ (nonzero raw entries show that the time-derivative terms are exercised)"] = {k: f(v, 8) for k, v in r["raw"].items() if abs(v) > mp.mpf("1e-20")}
    print("GB", out["check_Z2=GaussBonnet/2 (expect all 0: topological)"], flush=True)
    r = canonical(bg_tower_rad, x03, xdot, lambda j: E.invariants(*j, T.HALF, T.ONE)["R"] ** 2)
    Rb = 6 * (Hd3 + 2 * H3 * H3)
    out["check_R^2 (expect G_T = F_T = 2*Rbar, rest 0)"] = {**{k: f(r[k], 12) for k in ("c44", "GT", "g2", "FT", "f4")}, "2*Rbar": f(2 * Rb, 12)}
    print("R2", out["check_R^2 (expect G_T = F_T = 2*Rbar, rest 0)"], flush=True)
    r3 = canonical(bg_tower_rad, x03, xdot, lambda j: L_tower(j, only=3))
    out["check_Z3_analytic (derived in the report: c44 = 0, g2 = f4 = 12*Hdot)"] = {"g2": f(r3["g2"], 12), "f4": f(r3["f4"], 12), "12*Hdot": f(12 * Hd3, 12),
                                                                                 "c44": f(r3["c44"], 3)}
    print("Z3", out["check_Z3_analytic (derived in the report: c44 = 0, g2 = f4 = 12*Hdot)"], flush=True)

    # --- independence of the generic jet g and of nmax, at x = 0.3
    ra = canonical(bg_tower_rad, x03, xdot, L_tower, g=G1)
    rb = canonical(bg_tower_rad, x03, xdot, L_tower, g=G2)
    rc = canonical(bg_tower_rad, x03, xdot, lambda j: L_tower(j, nmax=90), g=G1)
    out["check_independence_x=0.3"] = {
        "rel_diff_between_two_generic_jets": {k: f(T.rel(ra[k], rb[k]), 3) for k in ("GT", "g2", "FT", "f4")},
        "c44_for_the_two_jets (numerical zero)": [f(ra["c44"], 3), f(rb["c44"], 3)],
        "largest_raw_|c_IJ|": f(max(abs(v) for v in ra["raw"].values()), 6),
        "rel_diff_nmax_90_vs_140": {k: f(T.rel(ra[k], rc[k]), 3) for k in ("GT", "g2", "FT", "f4")}}
    print(out["check_independence_x=0.3"], round(time.time() - t0, 1), flush=True)
    out["raw_c_IJ_x=0.3"] = {k: f(v, 12) for k, v in ra["raw"].items()}

    # --- per-order contributions at x = 0.3 (the tower is sum_n alpha_n Z_n, alpha_n = -1/(n-2))
    per = {}
    for n in (3, 4, 5, 6, 7, 8):
        rn = r3 if n == 3 else canonical(bg_tower_rad, x03, xdot, lambda j, n=n: L_tower(j, only=n))
        per[n] = {"c44": f(rn["c44"], 3), "G_T": f(rn["GT"], 10), "F_T": f(rn["FT"], 10), "g2": f(rn["g2"], 10), "f4": f(rn["f4"], 10)}
        print("Z", n, per[n], round(time.time() - t0, 1), flush=True)
    out["per_order_Z_n_contribution_x=0.3 (multiply by alpha_n = -1/(n-2))"] = per

    # --- scan in x on the tower's own radiation background
    scan = {}
    raw = {}
    for x in ("1e-6", "1e-4", "1e-2", "0.05", "0.1", "0.15", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "0.99"):
        r = canonical(bg_tower_rad, mp.mpf(x), xdot, L_tower)
        scan[x] = pack(r)
        raw[x] = r
        y = r["H"] ** 2
        scan[x]["for_comparison_h'(psi) of this tower"] = f(hAp(y), 10)
        scan[x]["p_*^2*ell^2 = G_T/|g2| where the kinetic term changes sign (only if g2 < 0)"] = f(r["GT"] / abs(r["g2"]), 6) if r["g2"] < 0 else None
        print(x, scan[x], round(time.time() - t0, 1), flush=True)
    out["radiation_scan"] = scan

    # --- zero of F_T (onset of the long-wavelength gradient instability) by bisection
    lo, hi = mp.mpf("0.15"), mp.mpf("0.2")
    flo = raw["0.15"]["FT"]
    for _ in range(12):
        mid = (lo + hi) / 2
        fm = canonical(bg_tower_rad, mid, xdot, L_tower)["FT"]
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    out["F_T_zero_crossing_x"] = f((lo + hi) / 2, 6)
    print("F_T = 0 at x =", out["F_T_zero_crossing_x"], round(time.time() - t0, 1), flush=True)
    # zero of g2
    lo, hi = mp.mpf("0.15"), mp.mpf("0.2")
    glo = raw["0.15"]["g2"]
    for _ in range(10):
        mid = (lo + hi) / 2
        gm = coeffs(*bg_tower_rad(mid), L_tower)
        k = lambda a, b: (NAMES.index(a), NAMES.index(b))
        gm = 2 * (gm[k("Atz", "Atz")] + 2 * gm[k("Att", "Azz")])
        if (gm > 0) == (glo > 0):
            lo, glo = mid, gm
        else:
            hi = mid
    out["g2_zero_crossing_x"] = f((lo + hi) / 2, 5)
    print("g2 = 0 at x =", out["g2_zero_crossing_x"], flush=True)

    # --- small-x law and BBN
    small = {}
    for x in ("1e-6", "1e-5", "1e-4"):
        r = raw[x] if x in raw else canonical(bg_tower_rad, mp.mpf(x), xdot, L_tower)
        xx = mp.mpf(x)
        small[x] = {"(G_T-1)/x^2": f((r["GT"] - 1) / xx ** 2, 8), "(F_T-1)/x^2": f((r["FT"] - 1) / xx ** 2, 8),
                    "(c_T^2-1)/x^2": f((r["FT"] / r["GT"] - 1) / xx ** 2, 8), "g2/x": f(r["g2"] / xx, 8), "f4/x": f(r["f4"] / xx, 8)}
    out["small_x_law_radiation"] = small
    rho_c = mp.mpf("1.4292e11")
    rho_bbn = mp.pi ** 2 / 30 * mp.mpf("10.75")
    x_bbn = rho_bbn / rho_c
    r = canonical(bg_tower_rad, x_bbn, xdot, L_tower)
    out["BBN_T=1MeV"] = {"x": f(x_bbn, 6), "c_T^2-1": f(r["FT"] / r["GT"] - 1, 6), "c_T-1": f(mp.sqrt(r["FT"] / r["GT"]) - 1, 6),
                         "G_T-1": f(r["GT"] - 1, 6), "g2": f(r["g2"], 6),
                         "note": "CONDITIONAL (generic quadratic form of action A); for the primary action B c_T is not defined"}
    print("BBN", out["BBN_T=1MeV"], flush=True)

    # --- today: LambdaCDM background at tiny curvature; only Z_3 matters; scaling (ell H0)^4 checked with two values
    Om = mp.mpf("0.315")
    today = {}
    for h0 in ("1e-2", "1e-3"):
        H0 = mp.mpf(h0)
        bgf = lambda N, H0=H0: (H0 * mp.sqrt(Om * mp.exp(-3 * N) + 1 - Om), -mp.mpf(3) / 2 * H0 ** 2 * Om * mp.exp(-3 * N))
        sd = lambda N, H0=H0: H0 * mp.sqrt(Om * mp.exp(-3 * N) + 1 - Om)
        # s = N = ln a; use an absolute step
        r = canonical(lambda N: bgf(N), mp.mpf(0), sd, L_tower, rel_step=mp.mpf("1e-5"))
        today[h0] = {"(c_T^2-1)/(ell H0)^4": f((r["FT"] / r["GT"] - 1) / H0 ** 4, 8), "(G_T-1)/(ell H0)^4": f((r["GT"] - 1) / H0 ** 4, 8),
                     "g2/(ell H0)^2": f(r["g2"] / H0 ** 2, 8), "c44": f(r["c44"], 3)}
        kap = (r["FT"] / r["GT"] - 1) / H0 ** 4
    ellH0 = mp.mpf("2201.7") * mp.mpf("67.4") * 1000 / mp.mpf("3.0856775814913673e22") / mp.mpf("299792458")
    out["today_LCDM"] = {"scaled_runs": today, "ell*H0/c": f(ellH0, 6), "c_T^2-1_today": f(kap * ellH0 ** 4, 4), "c_T-1_today": f(kap * ellH0 ** 4 / 2, 4),
                         "GW170817_bound_1e-15_satisfied": bool(abs(kap * ellH0 ** 4 / 2) < mp.mpf("1e-15")),
                         "note": "CONDITIONAL (generic quadratic form of action A, low-momentum limit); for the primary action B c_T is not defined"}
    print("today", out["today_LCDM"], flush=True)

    out["seconds"] = round(time.time() - t0, 1)
    with open("j4_tensor_A.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("done", out["seconds"])


if __name__ == "__main__":
    main()
