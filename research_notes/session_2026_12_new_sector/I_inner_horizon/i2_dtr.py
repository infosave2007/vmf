#!/usr/bin/env python3
"""I step 1: generalised Dray-'t Hooft-Redmount (DTR) relation for two crossing null shells in the curvature tower.

Derivation (thin-shell limit of the double-null equations of i0; r = r0 across both shells, r_uv bounded so a = r_u depends on u only
and b = r_v on v only inside the collision diamond; gauge s = 0 on the two incoming edges):
   uu:  a_u - 2 s_u a = -Q r0 T_uu / h'(psi)          vv:  b_v - 2 s_v b = -Q r0 T_vv / h'(psi)
   => P := e^{-2s} a b = -f/4 obeys  dP/dmu = P / h'(psi(P)),  d mu = -Q r0 T_uu du / a   (the same mu(u) for every v)
   => the map f_before -> f_after across the outgoing shell is the time-mu flow of ONE autonomous ODE, for every v.  Hence
        W(f_A) + W(f_D) = W(f_B) + W(f_C),     W(f) := Int h'(psi) df / f,   psi = (1 - f)/r0^2.
   With M = r^3 h(psi)/2 at fixed r0: h' df = -(2/r0) dM, so equivalently
        Int_{M_A}^{M_B} dM / f(M, r0) = Int_{M_C}^{M_D} dM / f(M, r0).                                  (gDTR)
   GR (h' = 1): W = ln f  => f_A f_D = f_B f_C (the classical DTR relation).
   GH (ell = 1): f(M, r) = (r^3 + 2 q M)/(r^3 + 2 M), q := 1 - r^2 = f*, so Int dM/f = M/q - (r^5/(2 q^2)) ln|r^3 + 2 q M|.
   The flux-flux term 4 Q^2 ell^2 eps^3 e^{-2s} T_uu T_vv in s_uv is what makes s jump at the collision; the 'kinematic' relation
   f_A f_D = f_B f_C (continuous s) does NOT hold in the tower.

Checks: (a) direct double-null evolution of two crossing THICK null-dust shells (i_kernel), widths -> 0;
(b) tables: post-crossing mass and curvature for the crossing point approaching r_minus, Price-law ingoing shells."""
import json
from pathlib import Path
import numpy as np
import mpmath as mp
from scipy.optimize import brentq
from i_lib import *

res = {}


def Wgh(M, r):
    q = 1 - r * r
    return M / q - r ** 5 / (2 * q * q) * np.log(abs(r ** 3 + 2 * q * M))


def fgh(M, r):
    return (r ** 3 + 2 * (1 - r * r) * M) / (r ** 3 + 2 * M)


def MD_gdtr(MA, MB, MC, r):
    """solve (gDTR) for M_D; returns inf if no finite root is needed (never happens for finite arguments: W -> -inf linearly)."""
    target = Wgh(MC, r) + Wgh(MB, r) - Wgh(MA, r)
    g = lambda M: Wgh(M, r) - target
    hi = max(MC, MB) + 1.0
    while g(hi) > 0:
        hi *= 2
    return brentq(g, MC, hi, xtol=1e-14, rtol=1e-14)


def MD_kinematic(MA, MB, MC, r):
    """what f_A f_D = f_B f_C would give with the GH f; returns None if no M_D >= 0 exists (f_D below the de Sitter floor f*)."""
    fD = fgh(MB, r) * fgh(MC, r) / fgh(MA, r)
    q = 1 - r * r
    if fD <= q:
        return None
    return r ** 3 * (1 - fD) / (2 * (fD - q))


# ------------------------------------------------------------------ (a) numerical check with thick null-dust shells
M0 = 3 * MSUN
rm, rp = horizons(M0)
chk = []
for (dr0, Ein, Aout) in ((0.05, 0.30, 6.0), (0.05, 0.05, 1.0), (0.30, 0.30, 1.0)):
    for w in (0.08, 0.04, 0.02):
        U = V = 0.10 + w + 0.06
        N = int(round(1600 * U / 0.2))
        r0 = rm + dr0 + (0.10 + w / 2) / 2              # so that the crossing radius is about r_minus + dr0
        Ev = lambda v, w=w: Ein * bump(v, 0.10, 0.10 + w)[0] ** 0.5 * 0 + Ein * (bump(v, 0.10, 0.10 + w)[0]) / (3 * w / 8)   # Int sin^4 = 3w/8
        Eu = lambda u, w=w: Aout * (bump(u, 0.10, 0.10 + w)[0]) / (3 * w / 8)
        idata = initial_data(M0, r0, N, N, U / N, V / N, Eu=Eu, Ev=Ev)
        ic = int(round((0.10 + w / 2) / (U / N)))
        out = evolve(idata, [0, ic, N])
        fin, row0 = out["final"], idata["row0"]
        Mp = lambda r, s, a, b: mass_from_psi(r, (1 + 4 * a * b) / r ** 2)      # a = lam
        MA = idata["M_row0"][0]
        MC = idata["M_row0"][-1]
        MB = Mp(fin[0][0], fin[1][0], fin[3][0], fin[4][0])
        MD = Mp(fin[0][-1], fin[1][-1], fin[3][-1], fin[4][-1])
        MD_int = fin[9][-1]
        rc = out["lines"][1][ic, 0]          # r at the centre of the collision diamond (u_c, v_c)
        pred = MD_gdtr(MA, MB, MC, rc)
        kin = MD_kinematic(MA, MB, MC, rc)
        gr_like = None
        chk.append({"r_c - r_minus": rc - rm, "width": w, "N": N, "M_A": MA, "M_B": MB, "M_C": MC, "M_D numeric (from psi)": MD, "M_D numeric (integrated)": MD_int,
                    "M_D gDTR": pred, "rel. diff gDTR": pred / MD - 1, "M_D from f_A f_D = f_B f_C (GH f)": kin,
                    "rel. diff kinematic": (kin / MD - 1) if kin else "no solution with M_D >= 0",
                    "jump of s at the collision (numeric)": float(fin[1][-1] - fin[1][0] - (row0[1][-1] - row0[1][0])),
                    "max eps^4 e^{-4s} Tuu Tvv in the diamond": float(out["rows"][:, 6].max()), "max K": float(out["rows"][:, 0].max())})
        print(json.dumps(chk[-1]))
res["a_thick_shell_check"] = chk

# resolution check of one case
w, dr0, Ein, Aout = 0.04, 0.05, 0.30, 6.0
cv = []
for N in (600, 1200, 2400):
    U = V = 0.10 + w + 0.06
    r0 = rm + dr0 + (0.10 + w / 2) / 2
    Ev = lambda v: Ein * (bump(v, 0.10, 0.10 + w)[0]) / (3 * w / 8)
    Eu = lambda u: Aout * (bump(u, 0.10, 0.10 + w)[0]) / (3 * w / 8)
    idata = initial_data(M0, r0, N, N, U / N, V / N, Eu=Eu, Ev=Ev)
    out = evolve(idata, [0, N])
    fin = out["final"]
    cv.append(float(mass_from_psi(fin[0][-1], (1 + 4 * fin[3][-1] * fin[4][-1]) / fin[0][-1] ** 2)))
res["a_resolution_check_M_D (N = 600, 1200, 2400)"] = cv
res["a_resolution_order"] = float(np.log2(abs(cv[0] - cv[1]) / abs(cv[1] - cv[2])))
print("resolution", cv, res["a_resolution_order"])

# ------------------------------------------------------------------ (b) tables: crossing point approaching r_minus
# Model: static GH of mass M; outgoing thin shell of energy dM_out = eta_out M crossed at advanced time v (counted from the moment
# when the outgoing shell is at f_A = -0.1) by an ingoing thin shell carrying the Price-law energy of one e-fold:
# dM_in(v) = eta_in M (1 + kappa_plus v)^-p / (kappa_minus/kappa_plus)... free data; we take dM_in = eta_in M (1 + kappa_plus v)^-p.
# |f_A| = 0.1 exp(-kappa_minus v) (outgoing ray approaching r_minus), r0 from f(M, r0) = f_A.
mp.mp.dps = 40
P_EXP = 12
tab = []
for ms in (3.0, 10.0, 62.0, 1e6):
    M = ms * MSUN
    rm_, rp_ = horizons(M)
    km, kp = kappas(M)
    # high-precision r_minus
    r0 = mp.findroot(lambda r: r ** 3 - 2 * mp.mpf(M) * r ** 2 + 2 * mp.mpf(M), mp.mpf(rm_), tol=1e-35)
    q = 1 - r0 ** 2
    MA = mp.mpf(M)
    for eta_in, eta_out in ((1e-2, 1e-2), (1e-4, 1e-4), (1e-2, 1e-6)):
        rowsT = []
        for kv in (0, 5, 10, 20, 40, 80, 160, 320, 1000, 10000):
            v = kv / km
            lnfA = mp.log(mp.mpf("0.1")) - kv                 # ln|f_A|, f_A < 0; the crossing radius is r_minus + O(|f_A|)
            fA = -mp.e ** lnfA
            # work with x = M - M_A to avoid cancellation;  r0^3 + 2 q M = f_A (r0^3 + 2 M_A) + 2 q x  (exact at the crossing radius up to O(f_A^2))
            den = lambda x: fA * (r0 ** 3 + 2 * MA) + 2 * q * x
            Wm = lambda x: x / q - r0 ** 5 / (2 * q * q) * mp.log(abs(den(x)))
            xB = mp.mpf(eta_in) * M * (1 + mp.mpf(kp) * v) ** (-P_EXP)
            xC = mp.mpf(eta_out) * M
            target = Wm(xC) + Wm(xB) - Wm(mp.mpf(0))
            g = lambda x: Wm(x) - target
            lo, hi = xC, xC + 1
            while g(hi) > 0:
                hi = xC + 2 * (hi - xC)
            xD = mp.findroot(g, (lo, hi), solver="anderson", tol=1e-30, maxsteps=500) if g(lo) > 0 else lo
            MDv = MA + xD
            uD = 2 * MDv / r0 ** 3
            psiD = uD / (1 + uD)
            K = 12 * uD ** 2 * (2 * uD ** 4 - 2 * uD ** 3 + 18 * uD ** 2 - 4 * uD + 1) / (uD + 1) ** 6
            fm = lambda x: den(x) / (r0 ** 3 + 2 * (MA + x))
            l10 = mp.log10(abs(fm(xB) * fm(xC) / fA))
            rowsT.append({"kappa_minus v": kv, "dM_in/M": float(xB / M), "M_D/M": float(MDv / M), "log10 (M_D - M_C)/dM_in": float(mp.log10((xD - xC) / xB)),
                          "u_D": float(uD), "psi_D ell^2": float(psiD), "1 - psi_D ell^2": float(1 - psiD), "K_D ell^4": float(K),
                          "f_D": float(1 - r0 ** 2 * psiD), "f* = 1 - r_minus^2": float(q),
                          "log10 |f_B f_C/f_A| (kinematic DTR would need f_D = -this; impossible when below f*)": float(l10),
                          "log10 m_D/M if the classical DTR + f = 1 - 2m/r were used (GR-like inflation)": float(mp.log10((1 + mp.mpf(10) ** l10) * r0 / 2 / M))})
        tab.append({"M_sun": ms, "eta_in": eta_in, "eta_out": eta_out, "kappa_minus*ell": km, "r_minus/ell": float(r0), "rows": rowsT})
        print(ms, eta_in, eta_out, [(r["kappa_minus v"], round(r["M_D/M"], 6), round(r["u_D"], 3), round(r["K_D ell^4"], 4)) for r in rowsT])
res["b_tables_Price_p12"] = tab
res["b_statement"] = ("Thin shells: M_D is finite for every finite crossing time and grows without bound as the crossing point tends to r_minus. "
                      "Fixed ingoing shell: M_D ~ (r^5/(2|q|)) kappa_minus v (linear in v, logarithmic in 1/|f_A|), instead of exp(kappa_minus v) in GR. "
                      "psi_D ell^2 = u_D/(1+u_D) < 1 and K_D ell^4 < 24 always: the region behind both shells tends to de Sitter with radius ell.")
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1, default=str))
