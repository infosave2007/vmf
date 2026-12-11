#!/usr/bin/env python3
"""I_inner_horizon: common library.  Units G = c = 1 and ell = 1 (lengths in units of ell = 2.2017 km), 4 pi G absorbed in phi.
Static GH (Hayward) metric, horizons, surface gravities; characteristic initial data; ctypes wrapper of i_kernel.c."""
from __future__ import annotations
import ctypes, subprocess
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ELL_KM = 2.2017
RG_KM = 1.476625                     # G Msun/c^2 in km
MSUN = RG_KM / ELL_KM                # 1 Msun in units of ell

_so = HERE / "i_kernel.so"
if not _so.exists() or _so.stat().st_mtime < (HERE / "i_kernel.c").stat().st_mtime:
    subprocess.check_call(["gcc", "-O2", "-fPIC", "-shared", "-o", str(_so), str(HERE / "i_kernel.c"), "-lm"])
_lib = ctypes.CDLL(str(_so))
_dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_lib.evolve.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, _dp, _dp, _dp, _dp, _dp,
                        ctypes.c_int, ctypes.c_int, _ip, _dp, _dp, _dp, ctypes.c_int]
_lib.evolve.restype = ctypes.c_int
NLV, NRV = 16, 12
LINE_COLS = ["r", "s", "phi", "lam", "b", "w", "z", "c", "d", "M", "psi", "K", "Ric2", "gphi", "Iff", "K2"]
ROW_COLS = ["maxK", "i_maxK", "maxRic2", "max|R|", "max|gphi|", "max eps^2|gphi|", "max Iff", "min eps", "max Cuu", "max Cvv", "max rmis", "max psi"]


# ------------------------------------------------------------------ static solution (general L2: 1 = GH, 0 = GR)
def psi0(r, M, L2=1.0):
    return 2 * M / (r ** 3 + 2 * M * L2)


def f0(r, M, L2=1.0):
    return 1 - r ** 2 * psi0(r, M, L2)


def df0(r, M, L2=1.0):
    den = r ** 3 + 2 * M * L2
    return -(4 * M * r / den - 6 * M * r ** 4 / den ** 2)


def horizons(M, L2=1.0):
    """r_minus, r_plus of the static GH metric (ell = 1)."""
    rr = np.roots([1.0, -2 * M, 0.0, 2 * M * L2])
    rr = sorted(x.real for x in rr if abs(x.imag) < 1e-12 and x.real > 0)
    return rr[0], rr[1]


def kappas(M, L2=1.0):
    rm, rp = horizons(M, L2)
    return abs(df0(rm, M, L2)) / 2, abs(df0(rp, M, L2)) / 2


def mass_from_psi(r, psi, L2=1.0):
    return r ** 3 * psi / (2 * (1 - L2 * psi))


# ------------------------------------------------------------------ field-equation right-hand sides (python copy, for the initial rays)
def rhs(L2, r, s, lam, b, w, z, Eu, Ev):
    """lam = e^{-2s} r_u"""
    e2 = np.exp(2 * s)
    a = e2 * lam
    psi = (1 + 4 * lam * b) / r ** 2
    eps = 1 - L2 * psi
    Tuu, Tvv = w * w + Eu / r ** 2, z * z + Ev / r ** 2
    X = psi * r * (3 * L2 * psi - 1) * e2 / 4
    Y = -(a * z + b * w) / r
    S = e2 * psi * (1 - 9 * L2 * psi + 9 * L2 ** 2 * psi ** 2) / 4 - eps ** 2 * w * z + 4 * L2 * eps ** 3 * Tuu * Tvv / e2
    return X, Y, S, psi, eps, Tuu, Tvv


def initial_data(M0, r0, Nu, Nv, du, dv, phi_u=None, phi_v=None, Eu=None, Ev=None, L2=1.0, v0=0.0, rtol=1e-12):
    """Characteristic data (kernel variable 3 is lam = e^{-2s} r_u).  Ingoing ray v = v0: gauge r = r0 - u/2 (a = -1/2).  Outgoing ray u = 0: gauge lam = -1/2 (generalised EF time).
    phi_u(u) -> (phi, w) on v = v0; phi_v(v) -> (phi, z) on u = 0; Eu(u), Ev(v): null-dust profiles (4 pi G r^2 T).  All vanish near the corner."""
    zero = lambda x: (np.zeros_like(x), np.zeros_like(x))
    zero1 = lambda x: np.zeros_like(x)
    phi_u, phi_v = phi_u or zero, phi_v or zero
    Eu, Ev = Eu or zero1, Ev or zero1
    un, vn = np.arange(Nu + 1) * du, v0 + np.arange(Nv + 1) * dv
    a0, b0 = -0.5, f0(r0, M0, L2) / 2
    d0 = df0(r0, M0, L2) / 4          # = psi r (1 - 3 L2 psi)/4 at the corner

    # --- ray v = v0, parameter u; state (s, b, z, d)
    def fu(u_, y):
        s, b, z, d = y
        r = r0 - u_ / 2
        _, w = phi_u(np.array([u_])); w = float(w[0])
        E_u, E_v = float(Eu(np.array([u_]))[0]), float(Ev(np.array([v0]))[0])
        X, Y, S, psi, eps, Tuu, Tvv = rhs(L2, r, s, a0 * np.exp(-2 * s), b, w, z, E_u, E_v)
        c = r * Tuu * eps ** 2 / (2 * a0)
        return [c, X, Y, S]
    z00 = float(phi_v(np.array([v0]))[1][0])
    sol = solve_ivp(fu, (0, un[-1]), [0.0, b0, z00, d0], t_eval=un, method="DOP853", rtol=rtol, atol=1e-15, max_step=4 * du)
    assert sol.success
    s_r, b_r, z_r, d_r = sol.y
    r_r = r0 - un / 2
    ph_r, w_r = phi_u(un)
    Xr, Yr, Sr, psir, epsr, Tuur, _ = rhs(L2, r_r, s_r, a0 * np.exp(-2 * s_r), b_r, w_r, z_r, Eu(un), float(Ev(np.array([v0]))[0]))
    c_r = r_r * Tuur * epsr ** 2 / (2 * a0)
    row0 = np.ascontiguousarray(np.stack([r_r, s_r, ph_r, a0 * np.exp(-2 * s_r), b_r, w_r, z_r, c_r, d_r]))
    M_row0 = mass_from_psi(r_r, psir, L2)

    # --- ray u = 0, parameter v.  Gauge: lam = e^{-2s} r_u = -1/2 exactly on this ray (generalised Eddington-Finkelstein gauge; for
    #     Vaidya-GH it is exact EF time, for the static solution s_v = f0'(r)/4).  lam_v = 0 fixes d = s_v = psi r (1 - 3 L2 psi)/4.
    #     (Evolving lam on this ray is useless: lam_v = xhat - 2 d lam is the blueshift instability itself, any error grows like e^{kappa_- v}.)
    #     state (r, b, s, w, c)
    lam0 = -0.5

    def dgauge(r, b):
        psi = (1 + 4 * lam0 * b) / r ** 2
        return psi * r * (1 - 3 * L2 * psi) / 4

    def fv(v_, y):
        r, b, s, w, c = y
        _, z = phi_v(np.array([v_])); z = float(z[0])
        E_v = float(Ev(np.array([v_]))[0])
        X, Y, S, psi, eps, Tuu, Tvv = rhs(L2, r, s, lam0, b, w, z, 0.0, E_v)
        d = dgauge(r, b)
        return [b, 2 * d * b - r * Tvv * eps ** 2, d, Y, S]
    w00 = float(phi_u(np.array([0.0]))[1][0])
    sol = solve_ivp(fv, (v0, vn[-1]), [r0, b0, 0.0, w00, 0.0], t_eval=vn, method="DOP853", rtol=rtol, atol=[1e-15, 1e-200, 1e-15, 1e-15, 1e-15], max_step=4 * dv)
    assert sol.success, sol.message
    r_c, b_c, s_c, w_c, c_c = sol.y
    ph_c, z_c = phi_v(vn)
    d_c = dgauge(r_c, b_c)
    col0 = np.ascontiguousarray(np.stack([r_c, s_c, ph_c, np.full_like(vn, lam0), b_c, w_c, z_c, c_c, d_c]))
    return dict(un=un, vn=vn, row0=row0, col0=col0, M_row0=np.ascontiguousarray(M_row0), Eu_n=np.ascontiguousarray(Eu(un).astype(float)),
                Ev_n=np.ascontiguousarray(Ev(vn).astype(float)), du=du, dv=dv, Nu=Nu, Nv=Nv, L2=L2)


def evolve(idata, lines, NIT=2, i_lo_mon=0):
    Nu, Nv = idata["Nu"], idata["Nv"]
    lines = np.ascontiguousarray(np.array(lines, dtype=np.int32))
    out_lines = np.zeros((len(lines), Nv + 1, NLV))
    out_rows = np.zeros((Nv, NRV))
    final = np.zeros((10, Nu + 1))
    rc = _lib.evolve(idata["L2"], Nu, Nv, idata["du"], idata["dv"], idata["row0"], idata["col0"], idata["Eu_n"], idata["Ev_n"], idata["M_row0"],
                     NIT, len(lines), lines, out_lines, out_rows, final, i_lo_mon)
    return dict(rc=rc, lines=out_lines, rows=out_rows, final=final, line_idx=lines)


def bump(x, x1, x2):
    """C^infinity-like compact bump sin^4 on [x1, x2], and its derivative."""
    x = np.asarray(x, dtype=float)
    t = (x - x1) / (x2 - x1)
    ins = (t > 0) & (t < 1)
    f = np.where(ins, np.sin(np.pi * np.clip(t, 0, 1)) ** 4, 0.0)
    df = np.where(ins, 4 * np.sin(np.pi * np.clip(t, 0, 1)) ** 3 * np.cos(np.pi * np.clip(t, 0, 1)) * np.pi / (x2 - x1), 0.0)
    return f, df


def smoothstep(x, x1, x2):
    """0 for x < x1, 1 for x > x2, C^2 in between; returns (f, f')."""
    x = np.asarray(x, dtype=float)
    t = np.clip((x - x1) / (x2 - x1), 0, 1)
    f = t ** 3 * (10 - 15 * t + 6 * t ** 2)
    df = 30 * t ** 2 * (1 - t) ** 2 / (x2 - x1)
    return f, df


def observer_integrals(L, vn, Ev_n=None):
    """Along an outgoing ray u = const (an infalling observer crossing the Cauchy horizon at this u moves along it up to a finite boost).
    Affine parameter of the ray: d lam = e^{2s} dv.  L: line array from the kernel (columns LINE_COLS).
    Returns affine length, radial tidal impulse Int K2 d lam and its second integral, angular (Ricci) frame component
    R_ll = 2 eps^2 T_vv e^{-4s} with its integrals, matter energy flux T_ll = T_vv e^{-4s} and fluence."""
    r, s, z, psi, K2 = L[:, 0], L[:, 1], L[:, 6], L[:, 10], L[:, 15]
    Tvv = z ** 2 + (Ev_n / r ** 2 if Ev_n is not None else 0.0)
    eps = 1 - psi
    e2 = np.exp(2 * s)
    dv = np.diff(vn)
    trap = lambda y: np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * dv)])
    lam = trap(e2)
    I1r = trap(K2 * e2)
    I2r = trap(I1r * e2)
    Rll = 2 * eps ** 2 * Tvv / e2 ** 2
    I1a = trap(2 * eps ** 2 * Tvv / e2)
    I2a = trap(I1a * e2)
    Tll = Tvv / e2 ** 2
    flu = trap(Tvv / e2)
    return dict(lam=lam, I1_radial=I1r, I2_radial=I2r, R_ll=Rll, I1_angular=I1a, I2_angular=I2a, T_ll=Tll, fluence=flu, K2=K2)
