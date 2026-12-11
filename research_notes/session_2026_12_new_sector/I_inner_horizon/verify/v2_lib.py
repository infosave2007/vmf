#!/usr/bin/env python3
"""V2 library: independent evolution of the spherically reduced GH tower with two crossing fluxes (null dust and/or massless scalar).
Formulation different from the builder's: the angular (s_uv) equation with the flux-flux term is NEVER used.
Units G = c = ell = 1; Eu = 4 pi G r^2 T_uu(dust), Ev = 4 pi G r^2 T_vv(dust); scalar: phi means sqrt(4 pi G) phi, w = phi_u, z = phi_v.
Metric ds^2 = -e^{2s} du dv + r^2 dOmega^2.  Variables: r, b = r_v, nu = ln N with N = -2 e^{-2s} r_u, alpha = ln(-r_u), z, w.
   psi = (1 - 2 N b)/r^2,  eps = 1 - psi,  fr = r psi (1 - 3 psi)   (= d f/d r at fixed M),   e^{2s} = 2 e^alpha / N
 u-ODEs (fixed v):  r_u = -e^alpha;  b_u = -e^alpha fr/(2N) [uv eq.];  nu_u = eps^2 (Eu + r^2 w^2) e^{-alpha}/r [uu constraint];  z_u = -(a z + b w)/r
 v-ODEs (fixed u):  alpha_v = fr/(2N) [uv eq.];  w_v = -(a z + b w)/r,   a = -e^alpha
 The vv constraint is used only on the first outgoing ray u = 0 (gauge N = 1): b_v = fr b/2 - eps^2 (Ev + r^2 z^2)/r.
 Initial ingoing ray v = v0: gauge r_u = -1/2 (alpha = ln 1/2).  Same coordinates as the builder's run, different equations and code.
Diagnostics: K2 by a mixed finite difference of s = (alpha + ln 2 - nu)/2 (tests the flux-flux term), K2 by the builder's formula;
 vv-constraint residual in the bulk (never imposed there); mass function M = r^3 psi/(2 eps)."""
import numpy as np
from scipy.integrate import solve_ivp

MSUN = 1.476625 / 2.2017


def horizons(M):
    rr = np.roots([1.0, -2 * M, 0.0, 2 * M])
    rr = sorted(x.real for x in rr if abs(x.imag) < 1e-12 and x.real > 0)
    return rr[0], rr[1]


def fstat(r, M):
    return 1 - 2 * M * r * r / (r ** 3 + 2 * M)


def dfstat(r, M, h=1e-6):
    den = r ** 3 + 2 * M
    return -(4 * M * r / den - 6 * M * r ** 4 / den ** 2)


def kappas(M):
    rm, rp = horizons(M)
    return abs(dfstat(rm, M)) / 2, abs(dfstat(rp, M)) / 2


def smooth(x, x1, x2):
    t = np.clip((np.asarray(x, float) - x1) / (x2 - x1), 0, 1)
    return t ** 3 * (10 - 15 * t + 6 * t * t), 30 * t * t * (1 - t) ** 2 / (x2 - x1)


def cumtrap(y, dv):
    out = np.empty_like(y)
    out[0] = 0.0
    np.cumsum(0.5 * (y[1:] + y[:-1]) * dv, out=out[1:])
    return out


def ugrid(U, n_log, u_min=1e-6, extra=()):
    """u nodes: 0, then geometric from u_min to U (n_log intervals), plus the requested line positions."""
    g = np.concatenate([[0.0], np.geomspace(u_min, U, n_log + 1), np.asarray(extra, float)])
    g = np.unique(np.round(g, 15))
    return g[g <= U + 1e-12]


def run(M0, r0, un, v0, Nv, dv, Eu_f, Ev_f, w_row=None, z_col=None, lines_u=(), nit=5, want_rows=True, nsamp=26):
    un = np.asarray(un, float)
    Nu = len(un) - 1
    vn = v0 + np.arange(Nv + 1) * dv
    Eu_n = Eu_f(un)
    Ev_n = Ev_f(vn)
    w_row_n = w_row(un) if w_row else np.zeros(Nu + 1)      # phi_u on v = v0
    zc = z_col if z_col else (lambda v: np.zeros_like(np.asarray(v, float)))
    z_col_n = zc(vn)
    # ---- first outgoing ray u = 0 (N = 1)
    def col(v, y):
        r, b, al, w = y
        psi = (1 - 2 * b) / r ** 2
        eps = 1 - psi
        fr = r * psi * (1 - 3 * psi)
        z = float(zc(np.array([v]))[0])
        Ev = float(Ev_f(np.array([v]))[0])
        return [b, fr * b / 2 - eps ** 2 * (Ev + r * r * z * z) / r, fr / 2, -(-np.exp(al) * z + b * w) / r]
    sol = solve_ivp(col, (vn[0], vn[-1]), [r0, fstat(r0, M0) / 2, np.log(0.5), float(w_row_n[0])], t_eval=vn, method="DOP853",
                    rtol=1e-12, atol=[1e-14, 1e-250, 1e-14, 1e-22], max_step=2 * dv)
    assert sol.success
    r, b, al, w = (np.array(x) for x in sol.y)
    nu = np.zeros(Nv + 1)
    z = z_col_n.copy()

    def derived(r, b, nu):
        N = np.exp(nu)
        psi = (1 - 2 * N * b) / r ** 2
        eps = 1 - psi
        fr = r * psi * (1 - 3 * psi)
        return N, psi, eps, fr

    def rhs_u(r, b, nu, z, al, w, Eu):
        N, psi, eps, fr = derived(r, b, nu)
        ea = np.exp(al)
        Y = -(-ea * z + b * w) / r
        return -ea, -ea * fr / (2 * N), eps ** 2 * (Eu + r * r * w * w) / (ea * r), Y, fr / (2 * N), Y

    def Kformula(r, b, nu, z, al, w, Eu, Ev):
        N, psi, eps, fr = derived(r, b, nu)
        e2 = 2 * np.exp(al) / N
        Tuu, Tvv = Eu / r ** 2 + w * w, Ev / r ** 2 + z * z
        X = psi * r * (3 * psi - 1) * e2 / 4
        S = e2 * psi * (1 - 9 * psi + 9 * psi ** 2) / 4 - eps ** 2 * w * z + 4 * eps ** 3 * Tuu * Tvv / e2
        K2 = 4 * S / e2
        SS = 8 * (r * r * eps ** 4 * Tuu * Tvv + X * X) / (e2 * e2 * r * r)
        return 4 * K2 ** 2 + 4 * psi ** 2 + 8 * SS, K2, psi

    lines_i = [int(np.argmin(np.abs(un - x))) for x in lines_u]
    lines = {i: None for i in lines_i}
    rowmaxK = np.zeros(Nv + 1); rowargK = np.zeros(Nv + 1)
    rowmaxKfd = np.zeros(Nv); rowargKfd = np.zeros(Nv)
    rowmaxpsi = np.full(Nv + 1, -1e300)
    maxCv = np.zeros(Nv); fd_vs_formula = []
    maxit = 0.0
    al_prev = None; w_prev = None
    Kf, K2f, psi_ = Kformula(r, b, nu, z, al, w, Eu_n[0], Ev_n)
    if 0 in lines:
        lines[0] = dict(r=r.copy(), b=b.copy(), nu=nu.copy(), al=al.copy(), K=Kf.copy(), K2=K2f.copy(), psi=psi_.copy(), z=z.copy(), w=w.copy())
    du_prev = None
    for i in range(Nu):
        du = un[i + 1] - un[i]
        k1 = rhs_u(r, b, nu, z, al, w, Eu_n[i])
        aln = al + (al - al_prev) * (du / du_prev) if al_prev is not None else al.copy()
        wn = w + (w - w_prev) * (du / du_prev) if w_prev is not None else w.copy()
        wn[0] = w_row_n[i + 1]
        rn, bn, nun, zn = r + du * k1[0], b + du * k1[1], nu + du * k1[2], z + du * k1[3]
        for it in range(nit):
            k2 = rhs_u(rn, bn, nun, zn, aln, wn, Eu_n[i + 1])
            rn2, bn2, nun2, zn2 = r + du / 2 * (k1[0] + k2[0]), b + du / 2 * (k1[1] + k2[1]), nu + du / 2 * (k1[2] + k2[2]), z + du / 2 * (k1[3] + k2[3])
            k2 = rhs_u(rn2, bn2, nun2, zn2, aln, wn, Eu_n[i + 1])
            aln2 = np.log(0.5) + cumtrap(k2[4], dv)
            wn2 = w_row_n[i + 1] + cumtrap(k2[5], dv)
            if it == nit - 1:
                maxit = max(maxit, float(np.max(np.abs(nun2 - nun))), float(np.max(np.abs(aln2 - aln))))
            rn, bn, nun, zn, aln, wn = rn2, bn2, nun2, zn2, aln2, wn2
        # diagnostics on the cell strip (i, i+1)
        if want_rows:
            s_o, s_n = 0.5 * (al - nu), 0.5 * (aln - nun)
            suv = ((s_n[1:] - s_n[:-1]) - (s_o[1:] - s_o[:-1])) / (du * dv)
            e2c = 0.25 * (np.exp(2 * s_o[1:]) + np.exp(2 * s_o[:-1]) + np.exp(2 * s_n[1:]) + np.exp(2 * s_n[:-1])) * 2   # e^{2s} = 2 e^{al}/N
            # centre values by geometric mean of e^{2s} (it varies exponentially in v)
            e2c = 2 * np.exp(0.5 * (s_o[1:] + s_o[:-1] + s_n[1:] + s_n[:-1]))
            K2fd = 4 * suv / e2c
            Kn, K2n, psin = Kformula(rn, bn, nun, zn, aln, wn, Eu_n[i + 1], Ev_n)
            # K at cell centre from formula pieces + FD K2
            Kc_other = 0.25 * ((Kf - 4 * K2f ** 2)[1:] + (Kf - 4 * K2f ** 2)[:-1] + (Kn - 4 * K2n ** 2)[1:] + (Kn - 4 * K2n ** 2)[:-1])
            Kfd = 4 * K2fd ** 2 + Kc_other
            K2c = 0.25 * (K2f[1:] + K2f[:-1] + K2n[1:] + K2n[:-1])
            m = Kn > rowmaxK
            rowmaxK[m] = Kn[m]; rowargK[m] = un[i + 1]
            m = Kfd > rowmaxKfd
            rowmaxKfd[m] = Kfd[m]; rowargKfd[m] = un[i] + du / 2
            rowmaxpsi = np.maximum(rowmaxpsi, psin)
            # vv constraint in the bulk at (i+1, j+1/2):  b_v - (al_v - nu_v) b + eps^2 (Ev + r^2 z^2)/r = 0
            N_, psi2, eps2, fr2 = derived(rn, bn, nun)
            bm = 0.5 * (bn[1:] + bn[:-1])
            t1 = (bn[1:] - bn[:-1]) / dv
            t2 = -((aln[1:] - aln[:-1]) - (nun[1:] - nun[:-1])) / dv * bm
            src = eps2 ** 2 * (Ev_n + rn * rn * zn * zn) / rn
            t3 = 0.5 * (src[1:] + src[:-1])
            Cv = np.abs(t1 + t2 + t3) / (np.abs(t1) + np.abs(t2) + np.abs(t3) + np.abs(bm) / rn[1:] + 1e-300)
            maxCv = np.maximum(maxCv, Cv)
            if (i + 1) % max(1, Nu // nsamp) == 0:
                big = np.abs(K2c) > 1e3
                if big.any():
                    rat = K2fd[big] / K2c[big]
                    fd_vs_formula.append((float(un[i] + du / 2), float(np.median(rat)), float(rat.min()), float(rat.max()), int(big.sum())))
            Kf, K2f = Kn, K2n
        al_prev, w_prev, du_prev = al, w, du
        r, b, nu, z, al, w = rn, bn, nun, zn, aln, wn
        if (i + 1) in lines:
            Kn, K2n, psin = Kformula(r, b, nu, z, al, w, Eu_n[i + 1], Ev_n)
            lines[i + 1] = dict(r=r.copy(), b=b.copy(), nu=nu.copy(), al=al.copy(), K=Kn.copy(), K2=K2n.copy(), psi=psin.copy(), z=z.copy(), w=w.copy())
            if not want_rows:
                Kf, K2f = Kn, K2n
    for L in lines.values():
        if L is not None:
            L["M"] = L["r"] ** 3 * L["psi"] / (2 * (1 - L["psi"]))
    return dict(un=un, vn=vn, lines=lines, lines_i=lines_i, rowmaxK=rowmaxK, rowargK=rowargK, rowmaxKfd=rowmaxKfd, rowargKfd=rowargKfd, rowmaxpsi=rowmaxpsi,
                maxCv=maxCv, fd_vs_formula=fd_vs_formula, maxit=maxit, Eu_n=Eu_n, Ev_n=Ev_n, dv=dv)
