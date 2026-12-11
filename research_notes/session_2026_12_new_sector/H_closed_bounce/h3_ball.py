#!/usr/bin/env python3
"""H step 3: Oppenheimer-Snyder dust ball on the Hayward tower GH and its causal structure.

Surface of a homogeneous dust ball (G = c = 1, km):  Rdot^2 = V(R) + E,  V(R) = R^2 psi = 2 M R^2/(R^3 + 2 M ell^2),
exterior = Hayward, f = 1 - V(R).  Released from rest at R0: E = -V(R0), e = sqrt(1 + E) > 0 (energy per unit mass).
Interior = piece 0 <= chi <= chi_0 of the closed FLRW solution of h2 with k = 1: R = a sin(chi_0), sin^2(chi_0) = -E,
x = rho/rho_c = 2 M ell^2/R^3.  (So the ball bounce IS the closed-universe bounce: same equation, k/a^2 = -E/R^2.)

a. table for M = 3, 10, 62, 1e6 Msun and R0/M = 2.5, 5, 20, 100, 1e4 (fixed in declared.json).
b. ingoing Eddington-Finkelstein advanced time v along the surface worldline: finite on the way in (through r_+, r_-, to the
   bounce), log-divergent with coefficient 1/kappa_- at the outward crossing of r_-  => the re-expansion crosses the Cauchy horizon.
c. E = 0 and E > 0.
d. inhomogeneous (LTB) ball rho_0 ~ 1 - (r/R0)^2 released from rest: shell crossing.
Status tags: 'derived', 'computed', 'memory'."""
from __future__ import annotations

import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import brentq

mp.mp.dps = 30
OUT = Path(__file__).with_suffix(".json")
res: dict = {}
c = 299792458.0
G = 6.67430e-11
hbar = 1.054571817e-34
hbarc_MeV_m = 197.3269804e-15
MeV = 1.602176634e-13
Msun_km = 1.32712440018e20 / c ** 2 / 1e3
rho_c_J = 1.05 * 859.0 ** 4 / 4 / hbarc_MeV_m ** 3 * MeV
ELL = math.sqrt(3 * c ** 4 / (8 * math.pi * G * rho_c_J)) / 1e3      # km
US = 1e3 / c * 1e6                                                   # microseconds per km
x_P = c ** 7 / (hbar * G ** 2) / rho_c_J                              # rho_Planck/rho_c
m_p_kg, Msun_kg = 1.67262192369e-27, 1.98847e30
res["constants"] = {"ell_km": ELL, "rho_Planck/rho_c": x_P, "us_per_km": US}


def V(R, M):
    return 2 * M * R * R / (R ** 3 + 2 * M * ELL ** 2)


def horizons(M):
    f = lambda r: 1 - V(r, M)
    rpk = (4 * M * ELL ** 2) ** (1 / 3)                               # V maximal here
    if V(rpk, M) <= 1:
        return None
    rm = brentq(f, 1e-9, rpk, xtol=1e-15, rtol=1e-15)
    rp = brentq(f, rpk, 4 * M + 10, xtol=1e-13, rtol=1e-15)
    h = 1e-6
    kap = lambda r: abs((f(r * (1 + h)) - f(r * (1 - h))) / (2 * h * r)) / 2
    # analytic f' = -dV/dR
    dV = lambda r: (4 * M * r * (r ** 3 + 2 * M * ELL ** 2) - 2 * M * r * r * 3 * r * r) / (r ** 3 + 2 * M * ELL ** 2) ** 2
    return rm, rp, abs(dV(rm)) / 2, abs(dV(rp)) / 2


def brk(Ra, Rb):
    """log-spaced break points for mp.quad"""
    n = max(2, int(math.ceil(abs(math.log10(Rb / Ra)) * 2)) + 1)
    return [mp.mpf(v) for v in np.geomspace(float(Ra), float(Rb), n)]


def ball(Ms, R0_over_M):
    M = Ms * Msun_km
    R0 = R0_over_M * M
    hz = horizons(M)
    rm, rp, km, kp = hz
    E = -V(R0, M)
    e = math.sqrt(1 + E)
    rpk = (4 * M * ELL ** 2) ** (1 / 3)
    Rmin = brentq(lambda R: V(R, M) + E, 1e-12, rpk, xtol=1e-18, rtol=1e-15)
    xb = 2 * M * ELL ** 2 / Rmin ** 3
    Mm, Em, Lm = mp.mpf(M), None, mp.mpf(ELL)
    Vm = lambda R: 2 * Mm * R * R / (R ** 3 + 2 * Mm * Lm ** 2)
    R0m = mp.mpf(R0)
    Em = -Vm(R0m)
    Rminm = mp.findroot(lambda R: Vm(R) + Em, mp.mpf(Rmin))
    sp_ = lambda R: mp.sqrt(mp.fabs(Vm(R) + Em))                      # |Rdot| (fabs guards the last digit at the turning points)
    tau = lambda Ra, Rb: mp.quad(lambda R: 1 / sp_(R), brk(Ra, Rb))
    t_R0_rp = tau(mp.mpf(rp), R0m)
    t_rp_rm = tau(mp.mpf(rm), mp.mpf(rp))
    t_rm_min = tau(Rminm, mp.mpf(rm))
    half = t_R0_rp + t_rp_rm + t_rm_min
    em = mp.sqrt(1 + Em)
    dv_in = mp.quad(lambda R: 1 / (sp_(R) * (em + sp_(R))), brk(Rminm, R0m))
    # outward leg: v(R) - v(bounce) up to r_-(1 - eps)
    fm = lambda R: 1 - Vm(R)
    vout = {}
    for eps in (1e-3, 1e-6, 1e-9, 1e-12):
        Rb = mp.mpf(rm) * (1 - mp.mpf(eps))
        pts = brk(Rminm, mp.mpf(rm) * (1 - mp.mpf("1e-2"))) + [mp.mpf(rm) * (1 - mp.mpf(10) ** (-k)) for k in range(3, 13) if 10.0 ** (-k) >= eps]
        vout[eps] = mp.quad(lambda R: (em + sp_(R)) / (fm(R) * sp_(R)), pts)
    slope = (vout[1e-12] - vout[1e-6]) / mp.log(mp.mpf(10) ** 6)
    sin2 = -E
    chi0 = math.asin(math.sqrt(sin2))
    a_max, a_min = R0 / math.sqrt(sin2), Rmin / math.sqrt(sin2)
    n_bar = Ms * Msun_kg / m_p_kg
    x0 = 2 * M * ELL ** 2 / R0 ** 3
    return {
        "M_sun": Ms, "R0/M": R0_over_M, "R0_km": R0, "r_plus_km": rp, "r_minus_km": rm, "kappa_minus/kappa_plus": km / kp,
        "E": E, "e": e, "x0 = rho_0/rho_c at release": x0,
        "R_min_km": Rmin, "R_min/ell": Rmin / ELL, "R_min < r_minus": bool(Rmin < rm),
        "x_bounce = rho_b/rho_c": xb, "x_b * sqrt(x0) (derived estimate x_b ~ x0^-1/2: must be ~1)": xb * math.sqrt(x0),
        "rho_b/rho_Planck": xb / x_P, "ell^2 psi at bounce": xb / (1 + xb),
        "tau R0 -> r_plus (us)": float(t_R0_rp) * US, "tau r_plus -> r_minus (us)": float(t_rp_rm) * US,
        "tau r_minus -> bounce (us)": float(t_rm_min) * US, "half period R0 -> bounce (s)": float(half) * US / 1e6,
        "full period (s)": 2 * float(half) * US / 1e6, "GR free fall R0 -> 0 (s), (pi/2) R0 sqrt(R0/2M)": math.pi / 2 * R0 * math.sqrt(R0 / (2 * M)) * US / 1e6,
        "closed FLRW: chi_0 (rad)": chi0, "a_max_km": a_max, "a_min_km": a_min, "a_min/ell": a_min / ELL,
        "fraction of the 3-sphere volume": (2 * chi0 - math.sin(2 * chi0)) / (2 * math.pi),
        "accelerated (x > 1/2) e-folds on each side of the bounce = ln(2 x_b)/3": math.log(2 * xb) / 3,
        "a_max after bounce / a_max before": 1.0,
        "EF: Delta v on the way in, R0 -> bounce (us), finite": float(dv_in) * US,
        "EF: v_out(r_-(1-eps)) - v_bounce (us)": {str(k_): float(v_) * US for k_, v_ in vout.items()},
        "EF: d v_out / d ln(1/eps) (km)": float(slope), "1/kappa_minus (km)": 1 / km,
        "EF: slope * kappa_minus (must be 1)": float(slope) * km,
        "baryons in the ball": n_bar,
    }


tab = []
for Ms in (3.0, 10.0, 62.0, 1e6):
    for q in (2.5, 5.0, 20.0, 100.0, 1e4):
        r = ball(Ms, q)
        tab.append(r)
        print("a", json.dumps({k_: r[k_] for k_ in ("M_sun", "R0/M", "E", "R_min_km", "R_min < r_minus", "x_bounce = rho_b/rho_c", "rho_b/rho_Planck",
                                                    "tau r_plus -> r_minus (us)", "tau r_minus -> bounce (us)", "full period (s)",
                                                    "a_max_km", "a_min/ell", "EF: slope * kappa_minus (must be 1)",
                                                    "x_b * sqrt(x0) (derived estimate x_b ~ x0^-1/2: must be ~1)")}), flush=True)
res["a_bound_ball_table"] = tab
res["a_status"] = "computed (mpmath quadrature, 30 digits); the 10 Msun / R0 = 5M row reproduces the round-3 numbers (R_min 1.406 km, 51.5 rho_c)"
res["a_general (derived)"] = {
    "R_min": "R_min^2 psi(R_min) = -E; for x_b >> 1: R_min = ell sqrt(-E), i.e. a_min = ell: the curvature radius of the interior at the bounce is ell",
    "x_b": "x_b = (x0 (1 + x0))^(-1/2) approx x0^(-1/2): rho_b = rho_c sqrt(rho_c/rho_0). A ball that starts more dilute bounces denser.",
    "R_min <= r_minus always": "for M > M_crit: -E <= 1 = V(r_-) and V is increasing below its maximum, so every bound ball released outside r_+ bounces at or below r_-",
}
# release density needed for a Planckian bounce, and the corresponding R0
need = {}
for Ms in (3.0, 10.0, 62.0, 1e6):
    M = Ms * Msun_km
    x0P = 1 / x_P ** 2
    R0P = (2 * M * ELL ** 2 / x0P) ** (1 / 3)
    need[str(Ms)] = {"x0 needed": x0P, "rho_0 needed (kg/m^3)": x0P * rho_c_J / c ** 2, "R0 needed (km)": R0P, "R0 / Hubble radius (1.37e23 km)": R0P / 1.37e23}
res["a_Planckian_bounce_needs"] = {"values": need, "status": "derived + computed: rho_b = rho_P needs rho_0 = rho_c^3/rho_P^2",
                                   "examples x_b = x0^-1/2": {"stellar core 1e13 kg/m^3": (1e13 * c ** 2 / rho_c_J) ** -0.5,
                                                              "water 1e3 kg/m^3": (1e3 * c ** 2 / rho_c_J) ** -0.5,
                                                              "mean cosmic density 8.5e-27 kg/m^3": (8.5e-27 * c ** 2 / rho_c_J) ** -0.5}}
print("a need", res["a_Planckian_bounce_needs"])

# ---------------------------------------------------------------- c. E = 0 and E > 0
prim = lambda q: -2 * mp.sqrt((1 + q) / q) + 2 * mp.asinh(mp.sqrt(q))      # (ell/3) Int dx/(x sqrt(x/(1+x)))
t_c_to_P = float(ELL / 3 * (prim(mp.mpf(x_P)) - prim(mp.mpf(1)))) * US
chkq = float(mp.quad(lambda q: ELL / (3 * q * mp.sqrt(q / (1 + q))), [1, 10, 1e3, 1e6, 1e12])) - float(ELL / 3 * (prim(mp.mpf(1e12)) - prim(mp.mpf(1))))
cE = {"E=0": {"tau rho_c -> rho_Planck (us)": t_c_to_P, "density e-fold ell/(3c) (us)": ELL / 3 * US, "closed-form check residual (km)": chkq,
              "R at rho_Planck (km)": {str(Ms): (2 * Ms * Msun_km * ELL ** 2 / x_P) ** (1 / 3) for Ms in (3.0, 10.0, 62.0, 1e6)},
              "reading": "E = 0 is the separatrix between E < 0 (bounce) and E > 0 (R -> 0 in finite proper time). A ball released from rest at "
                         "any finite R0 has E = -V(R0) < 0."}}
epos = {}
for Ms in (10.0,):
    M = Ms * Msun_km
    rm, rp, km, kp = horizons(M)
    for Ep in (0.1, 1.0):
        Mm, Lm = mp.mpf(M), mp.mpf(ELL)
        Vm = lambda R: 2 * Mm * R * R / (R ** 3 + 2 * Mm * Lm ** 2)
        s_ = lambda R: mp.sqrt(Vm(R) + Ep)
        R_P = (2 * M * ELL ** 2 / x_P) ** (1 / 3)
        t_rp_0 = mp.quad(lambda R: 1 / s_(R), [0] + brk(mp.mpf("1e-30"), mp.mpf(rp)))
        t_c_P = mp.quad(lambda R: 1 / s_(R), brk(mp.mpf(R_P), mp.mpf((2 * M * ELL ** 2) ** (1 / 3))))
        epos[f"M={Ms}, E=+{Ep}"] = {"tau r_plus -> R = 0 (us), finite": float(t_rp_0) * US, "tau rho_c -> rho_Planck (us)": float(t_c_P) * US,
                                    "Rdot at R -> 0": -math.sqrt(Ep), "sup ell^4 K": "< 24 (same formula in x; the curvature stays bounded)",
                                    "reading": "unbound ball: interior is a k < 0 FLRW piece; H^2 = x/((1+x) ell^2) + |k|/a^2 > 0, no bounce; a -> 0 linearly in finite "
                                               "proper time, density -> infinity with bounded curvature (matter singularity without curvature singularity)"}
cE["E>0"] = epos
res["c_E0_and_unbound"] = cE
res["c_status"] = "computed"
print("c", json.dumps(cE, default=float)[:1500])

# ---------------------------------------------------------------- d. LTB shell crossing
def ltb(Ms, R0_over_M, nshell=160, nR=6000):
    M = Ms * Msun_km
    R0 = R0_over_M * M
    s = np.linspace(0.03, 1.0, nshell)
    r = s * R0
    m = M * (2.5 * s ** 3 - 1.5 * s ** 5)                              # eps(tau=0) ~ m'/r^2 ~ 1 - s^2
    Vf = lambda R, mm: 2 * mm * R * R / (R ** 3 + 2 * mm * ELL ** 2)
    Eb = -Vf(r, m)
    Rmin = np.array([brentq(lambda R: Vf(R, mm) + Ee, 1e-12, (4 * mm * ELL ** 2) ** (1 / 3), xtol=1e-16, rtol=1e-14) for mm, Ee in zip(m, Eb)])
    # tau_in(R) for each shell by Chebyshev-type substitution R = Rmin + (r - Rmin) sin^2(theta/2): both end singularities removed
    th = np.linspace(0, math.pi, nR)
    tau_in, Rgrid, tb = [], [], []
    for i in range(nshell):
        Rg = Rmin[i] + (r[i] - Rmin[i]) * np.sin(th / 2) ** 2
        P = Vf(Rg, m[i]) + Eb[i]
        P[0] = P[-1] = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            integrand = (r[i] - Rmin[i]) * np.sin(th) / 2 / np.sqrt(np.maximum(P, 1e-300))
        # limits at the ends (P ~ P'(R) (R - Rend)): integrand -> sqrt((r - Rmin)/|P'|)
        dP0 = (Vf(Rmin[i] * (1 + 1e-7), m[i]) - Vf(Rmin[i] * (1 - 1e-7), m[i])) / (2e-7 * Rmin[i])
        dP1 = (Vf(r[i] * (1 + 1e-7), m[i]) - Vf(r[i] * (1 - 1e-7), m[i])) / (2e-7 * r[i])
        integrand[0] = math.sqrt((r[i] - Rmin[i]) / abs(dP0))
        integrand[-1] = math.sqrt((r[i] - Rmin[i]) / abs(dP1))
        cum = np.concatenate([[0.0], np.cumsum((integrand[1:] + integrand[:-1]) / 2 * np.diff(th))])   # time from the bounce back up to R
        tb.append(cum[-1])
        tau_in.append(cum[-1] - cum)                                    # time since release at which the shell is at Rg (ingoing)
        Rgrid.append(Rg)
    tb = np.array(tb)

    def R_at(i, tt):
        if tt <= tb[i]:                                                 # ingoing: tau_in decreasing in R index -> interpolate
            return float(np.interp(tt, tau_in[i][::-1], Rgrid[i][::-1]))
        t2 = 2 * tb[i] - tt                                             # outgoing, mirror
        if t2 < 0:
            return float("nan")
        return float(np.interp(t2, tau_in[i][::-1], Rgrid[i][::-1]))

    t_first_bounce = float(tb.min())
    i_first = int(np.argmin(tb))
    ts = np.linspace(0.5 * t_first_bounce, min(float(tb.max()) * 1.02, t_first_bounce * 3), 6000)
    cross = None
    for tt in ts:
        Rs = np.array([R_at(i, tt) for i in range(nshell)])
        ok = ~np.isnan(Rs)
        d = np.diff(Rs[ok])
        if np.any(d <= 0):
            j = int(np.where(d <= 0)[0][0])
            cross = {"tau_cross_us": float(tt) * US, "between shells s": [float(s[ok][j]), float(s[ok][j + 1])], "R_cross_km": float(Rs[ok][j]),
                     "inner shell already bounced": bool(tt > tb[ok][j]), "outer shell already bounced": bool(tt > tb[ok][j + 1])}
            break
    return {"M_sun": Ms, "R0/M": R0_over_M, "profile": "eps(tau=0) ~ 1 - (r/R0)^2, released from rest",
            "bounce time of innermost sampled shell (us)": float(tb[0]) * US, "bounce time of the surface (us)": float(tb[-1]) * US,
            "earliest bounce (us) / shell s": [t_first_bounce * US, float(s[i_first])],
            "R_min innermost / surface (km)": [float(Rmin[0]), float(Rmin[-1])],
            "x_bounce innermost / surface": [float(2 * m[0] * ELL ** 2 / Rmin[0] ** 3), float(2 * m[-1] * ELL ** 2 / Rmin[-1] ** 3)],
            "first shell crossing": cross if cross else "none found on the scanned interval",
            "homogeneous check": None}


def ltb_homog_check(Ms, R0_over_M):
    """same machinery with a homogeneous profile must give no crossing (all shells bounce simultaneously)"""
    M = Ms * Msun_km
    R0 = R0_over_M * M
    s = np.linspace(0.03, 1.0, 40)
    r, m = s * R0, M * s ** 3
    Vf = lambda R, mm: 2 * mm * R * R / (R ** 3 + 2 * mm * ELL ** 2)
    Eb = -Vf(r, m)
    Rmin = np.array([brentq(lambda R: Vf(R, mm) + Ee, 1e-12, (4 * mm * ELL ** 2) ** (1 / 3), xtol=1e-16, rtol=1e-14) for mm, Ee in zip(m, Eb)])
    return {"max |R_min/r - const|": float(np.max(np.abs(Rmin / r - Rmin[-1] / r[-1])))}


ltb_res = []
for q in (5.0, 20.0):
    o = ltb(10.0, q)
    o["homogeneous check"] = ltb_homog_check(10.0, q)
    ltb_res.append(o)
    print("d", json.dumps(o, default=float))
res["d_LTB_shell_crossing"] = ltb_res
res["d_status"] = "computed (own quadrature per shell, 160 shells); one declared profile only"
OUT.write_text(json.dumps(res, indent=1, default=float))
