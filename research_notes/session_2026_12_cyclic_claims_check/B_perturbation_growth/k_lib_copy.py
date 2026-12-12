#!/usr/bin/env python3
"""K library: spherical evolution of a closed universe on the GH tower with a perfect fluid, comoving gauge.

Units: ell = 1, rho_c = 1 (8 pi G rho_c ell^2/3 = 1).  x = rho/rho_c, y = p/rho_c = w x.
Metric: ds^2 = -N^2 dt^2 + Lambda^2 dchi^2 + r^2 dOmega^2, chi in (0, pi), fluid at rest in chi.
Fields (all even and smooth at chi = 0 and chi = pi):
    b = ln(r/sin chi),  lam = ln Lambda,  Hr = r_t/(N r),  Hp = Lambda_t/(N Lambda),  lnu = ln u,
    u = 2 G M ell^2/r^3 (Misner-Sharp mean density in units of rho_c),  eps = 1 - ell^2 psi = 1/(1+u),  s = u/(1+u).
Equations (derived in k1_derive.py; GH tower):
    b_t   = N Hr
    lam_t = N Hp
    lnu_t = -3 N Hr (1 + w x/u)
    Hr_t  = N [ (b' + cot chi) nu' e^{-2 lam} + s - (3/2) eps^2 (u + w x) - Hr^2 ]
    Hp_t  = N [ K2 - Hp^2 + e^{-2 lam} (nu'' + nu'^2 - nu' lam') ]
    K2    = s(1-9s+9s^2) + (3/2) eps^2 [(1-6s)(y-x) - 2y] + 9 eps^3 x y
    x     = [ft e^{-lam-2b}]^{1+w}   (exact conservation),   nu = ln N = (w/(1+w)) ln(C/x)
Constraints (monitored only):
    mass:        3 (x-u)(cos chi + b' sin chi) - sin chi u' = 0
    momentum:    Hr' sin chi + (Hr - Hp)(cos chi + b' sin chi) = 0
    Hamiltonian: Gamma^2 - 1 - r^2 (Hr^2 - s) = 0,  Gamma = e^{b-lam}(cos chi + b' sin chi)
Space: cosine pseudo-spectral on the staggered grid chi_j = (j+1/2) pi/Nc.  Time: DOP853 (order 8), adaptive.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import DOP853


class Grid:
    def __init__(self, Nc: int, filt: float = 0.0):
        self.Nc = Nc
        self.chi = (np.arange(Nc) + 0.5) * np.pi / Nc
        self.s = np.sin(self.chi)
        self.c = np.cos(self.chi)
        self.cot = self.c / self.s
        M = 2 * Nc
        k = np.fft.fftfreq(M, d=1.0 / M)
        ik = 1j * k
        ik[Nc] = 0.0
        eye = np.eye(Nc)
        ext = np.concatenate([eye, eye[::-1]], axis=0)          # even extension of each basis vector
        Fh = np.fft.fft(ext, axis=0)
        self.D1 = np.real(np.fft.ifft(ik[:, None] * Fh, axis=0))[:Nc]        # even -> odd (values on the grid)
        self.D2 = np.real(np.fft.ifft((-(k ** 2))[:, None] * Fh, axis=0))[:Nc]  # even -> even
        # cosine-mode filter (exponential, order 16), strength filt (0 = none)
        if filt > 0:
            sig = np.exp(-filt * (np.abs(k) / Nc) ** 16)
            self.Fm = np.real(np.fft.ifft(sig[:, None] * Fh, axis=0))[:Nc]
        else:
            self.Fm = None
        # cosine coefficients (for spectral tail diagnostics)
        self._ext = ext

    def fine(self, f, M=2048):
        """spectral (cosine) interpolation of an even field to M+1 points including both poles"""
        from scipy.fft import dct
        X = dct(f, type=2)
        a = X / self.Nc
        a[0] *= 0.5
        chi = np.linspace(0.0, np.pi, M + 1)
        k = np.arange(self.Nc)
        return chi, np.cos(np.outer(chi, k)) @ a

    def coeffs(self, f):
        fe = np.concatenate([f, f[::-1]])
        return np.abs(np.fft.rfft(fe))[: self.Nc] / self.Nc


def background(xb: float, w: float = 1.0 / 3.0):
    """closed FLRW on GH: x a^(3(1+w)) = C, bounce at a_b^2 = (1+xb)/xb; start where x = 1."""
    ab = np.sqrt((1.0 + xb) / xb)
    C = xb * ab ** (3 * (1 + w))
    a0 = C ** (1.0 / (3 * (1 + w)))
    H0 = -np.sqrt(0.5 - 1.0 / a0 ** 2)
    return {"xb": xb, "w": w, "ab": ab, "C": C, "a0": a0, "H0": H0, "efolds": np.log(a0 / ab)}


def profile(name: str, G: Grid):
    """returns g(chi) and T(chi) = tan(chi) g'(chi) (both regular)."""
    c, s = G.c, G.s
    if name == "P1":
        return c ** 2, -2 * s ** 2
    if name == "P2":
        return c ** 3, -3 * c * s ** 2
    if name == "P3":
        hh = (1 + c) / 2
        return c ** 2 * hh ** 6, -s ** 2 * (2 * hh ** 6 + 3 * c * hh ** 5)
    raise ValueError(name)


def initial_data(G: Grid, bgd: dict, prof: str, A: float):
    """exact algebraic solution of the three constraints on a comoving slice (see declared.json)."""
    w, a0, H0 = bgd["w"], bgd["a0"], bgd["H0"]
    Nc = G.Nc
    one = np.ones(Nc)
    if prof in ("P1", "P2", "P3"):
        g, T = profile(prof, G)
        u = 1.0 + A * g
        tan_up = A * T                       # tan(chi) u'
        kap = one / a0 ** 2
        tan_kp = np.zeros(Nc)                # tan(chi) kappa'
        Gf = one                             # Gamma = cos(chi) Gf
    elif prof == "V1":
        beta = 2 * A * a0 ** 2 * H0 ** 2
        u = one.copy()
        tan_up = np.zeros(Nc)
        kap = (1 - beta * G.c ** 2) / a0 ** 2
        tan_kp = 2 * beta * G.s ** 2 / a0 ** 2
        Gf = np.sqrt(1 + beta * G.s ** 2)
    elif prof == "H0":                       # homogeneous
        u = one.copy(); tan_up = np.zeros(Nc); kap = one / a0 ** 2; tan_kp = np.zeros(Nc); Gf = one
    else:
        raise ValueError(prof)
    x = u + tan_up / 3.0
    eps = 1 / (1 + u)
    s = u * eps
    Hr = -np.sqrt(s - kap)
    Hp = Hr + (eps ** 2 * tan_up - tan_kp) / (2 * Hr)
    b = np.log(a0) * one
    lam = np.log(a0) - np.log(Gf)
    lnft = np.log(x) / (1 + w) + lam + 2 * b
    Y = np.concatenate([b, lam, Hr, Hp, np.log(u)])
    return Y, lnft


class Model:
    def __init__(self, G: Grid, bgd: dict, lnft: np.ndarray):
        self.G = G
        self.w = bgd["w"]
        self.lnC = np.log(bgd["C"])
        self.lnft = lnft
        self.nfev = 0

    def split(self, Y):
        Nc = self.G.Nc
        return Y[:Nc], Y[Nc:2 * Nc], Y[2 * Nc:3 * Nc], Y[3 * Nc:4 * Nc], Y[4 * Nc:]

    def aux(self, Y):
        G, w = self.G, self.w
        b, lam, Hr, Hp, lnu = self.split(Y)
        lnx = (1 + w) * (self.lnft - lam - 2 * b)
        nu = (w / (1 + w)) * (self.lnC - lnx)
        x = np.exp(lnx)
        u = np.exp(lnu)
        eps = 1 / (1 + u)
        s = u * eps
        y = w * x
        K2 = s * (1 - 9 * s + 9 * s * s) + 1.5 * eps ** 2 * ((1 - 6 * s) * (y - x) - 2 * y) + 9 * eps ** 3 * x * y
        return b, lam, Hr, Hp, lnu, lnx, nu, x, u, eps, s, y, K2

    def rhs(self, t, Y):
        self.nfev += 1
        G, w = self.G, self.w
        b, lam, Hr, Hp, lnu, lnx, nu, x, u, eps, s, y, K2 = self.aux(Y)
        N = np.exp(nu)
        bp = G.D1 @ b
        lamp = G.D1 @ lam
        nup = G.D1 @ nu
        nupp = G.D2 @ nu
        e2 = np.exp(-2 * lam)
        db = N * Hr
        dlam = N * Hp
        dlnu = -3 * N * Hr * (1 + w * x / u)
        dHr = N * ((bp + G.cot) * nup * e2 + s - 1.5 * eps ** 2 * (u + w * x) - Hr ** 2)
        dHp = N * (K2 - Hp ** 2 + e2 * (nupp + nup ** 2 - nup * lamp))
        out = np.concatenate([db, dlam, dHr, dHp, dlnu])
        if G.Fm is not None:
            out = np.concatenate([G.Fm @ db, G.Fm @ dlam, G.Fm @ dHr, G.Fm @ dHp, G.Fm @ dlnu])
        return out

    def diag(self, Y):
        G, w = self.G, self.w
        b, lam, Hr, Hp, lnu, lnx, nu, x, u, eps, s, y, K2 = self.aux(Y)
        B = s * (3 * eps - 2) + 1.5 * eps ** 2 * (y - x)
        K = 4 * K2 ** 2 + 9 * eps ** 4 * (x + y) ** 2 + 4 * B ** 2 + 4 * s ** 2
        bp = G.D1 @ b
        rp_over_a = G.c + bp * G.s                     # r'/e^b
        Gam = np.exp(b - lam) * rp_over_a
        r = np.exp(b) * G.s
        q = u / x
        up = u * (G.D1 @ lnu)
        cM = (3 * (x - u) * rp_over_a - G.s * up) / (3 * x)
        Hs = np.max(np.abs(Hr)) + np.max(np.abs(Hp)) + 1e-300
        cP = ((G.D1 @ Hr) * G.s + (Hr - Hp) * rp_over_a) / Hs
        cH = (Gam ** 2 - 1 - r ** 2 * (Hr ** 2 - s)) / (1 + r ** 2 * (Hr ** 2 + s))
        lnxp = G.D1 @ lnx
        cf = G.coeffs(lnx - np.mean(lnx))
        top = np.max(cf[1: max(2, G.Nc // 8)]) + 1e-300
        tail = np.max(cf[(2 * G.Nc) // 3:]) / top
        vol = np.exp(lam + 2 * b) * G.s ** 2
        xm = np.sum(x * vol) / np.sum(vol)
        ic = 0
        iK = int(np.argmax(K))
        iq = int(np.argmin(q))
        return {
            "chi_K": float(G.chi[iK]), "x_K": float(x[iK]), "u_K": float(u[iK]), "K2_K": float(K2[iK]),
            "chi_q": float(G.chi[iq]), "x_q": float(x[iq]), "u_q": float(u[iq]), "Hr_q": float(Hr[iq]), "Hp_q": float(Hp[iq]),
            "Lam_min_rel": float(np.exp(np.min(lam) - np.mean(lam))),
            "Kmax": float(np.max(K)), "K2max": float(np.max(K2)), "K2min": float(np.min(K2)),
            "xmax": float(np.max(x)), "xmin": float(np.min(x)), "xmean": float(xm), "xc": float(x[ic]),
            "umin": float(np.min(u)), "umax": float(np.max(u)),
            "epsmax": float(np.max(eps)), "epsmin": float(np.min(eps)),
            "eps_ratio_max": float(np.max(eps * (1 + x))), "eps_ratio_min": float(np.min(eps * (1 + x))),
            "qmin": float(np.min(q)), "qmax": float(np.max(q)),
            "contrast": float((np.max(x) - np.min(x)) / xm),
            "grad_local": float(np.max(np.abs(lnxp) * np.exp(-lam))),
            "lam_spread": float(np.max(lam) - np.min(lam)),
            "Gam_sign_changes": int(np.sum(np.diff(np.sign(Gam)) != 0)),
            "Hr_c": float(Hr[ic]), "Hr_min": float(np.min(Hr)), "Hr_max": float(np.max(Hr)),
            "Hp_min": float(np.min(Hp)), "Hp_max": float(np.max(Hp)),
            "a_c": float(np.exp(b[ic])), "tail": float(tail),
            "cM": float(np.max(np.abs(cM))), "cP": float(np.max(np.abs(cP))), "cH": float(np.max(np.abs(cH))),
        }


def evolve(xb, prof, A, Nc=64, rtol=1e-11, w=1.0 / 3.0, filt=0.0, max_steps=400000, store_every=1,
           stop_lnx=0.0, snapshots=None, t_wall=None, verbose=False, max_step=0.01, nharm=6, nsub=3, probes=None):
    """evolve from x = 1 (contracting) until max x <= 1 on the expanding side.  Returns dict with time series."""
    import time as _time
    G = Grid(Nc, filt)
    bgd = background(xb, w)
    Y0, lnft = initial_data(G, bgd, prof, A)
    mod = Model(G, bgd, lnft)
    d0 = mod.diag(Y0)
    sol = DOP853(mod.rhs, 0.0, Y0, t_bound=np.inf, rtol=rtol, atol=rtol * 1e-2, max_step=max_step)
    keys = list(d0.keys())
    ser = {k: [d0[k]] for k in keys}
    ser["t"] = [0.0]
    # harmonic projections of ln x on S^3: Q_n = sin(n chi)/(n sin chi), weight sin^2 chi
    Qn = np.array([np.sin(n * G.chi) / (n * G.s) for n in range(1, nharm + 1)])
    Wn = G.s ** 2
    nrm = np.array([np.sum(q_ * q_ * Wn) for q_ in Qn])
    def harm(Y):
        lnx = mod.aux(Y)[5]
        return (Qn * Wn) @ lnx / nrm
    ser["Dn"] = [harm(Y0)]
    bounce = None
    def probe(Y):
        a_ = mod.aux(Y)
        return np.concatenate([a_[4][probes] - a_[5][probes], a_[5][probes], a_[0][probes]])   # ln q, ln x, b
    if probes is not None:
        probes = np.asarray(probes)
        ser["probe"] = [probe(Y0)]
    status = "running"
    t_bounce = None
    snaps = {}
    tw0 = _time.time()
    nstep = 0
    prev_Y, prev_t = Y0.copy(), 0.0
    while True:
        try:
            msg = sol.step()
        except Exception as ex:      # noqa
            status = f"exception: {ex}"
            break
        nstep += 1
        if sol.status == "failed" or not np.all(np.isfinite(sol.y)):
            status = "solver_failed"
            break
        d = mod.diag(sol.y)
        if not np.isfinite(d["Kmax"]):
            status = "nonfinite"
            break
        if nsub > 0:
            dn_ = sol.dense_output()
            for fr in np.arange(1, nsub + 1) / (nsub + 1.0):
                ds = mod.diag(dn_(sol.t_old + fr * (sol.t - sol.t_old)))
                if ds["Kmax"] > d["Kmax"]:
                    for kk in ("Kmax", "chi_K", "x_K", "u_K", "K2_K"):
                        d[kk] = ds[kk]
                d["qmin"] = min(d["qmin"], ds["qmin"])
        if nstep % store_every == 0:
            for k in keys:
                ser[k].append(d[k])
            ser["t"].append(sol.t)
            ser["Dn"].append(harm(sol.y))
            if probes is not None:
                ser["probe"].append(probe(sol.y))
        if t_bounce is None and d["Hr_c"] >= 0:
            dense = sol.dense_output()
            ta, tb = sol.t_old, sol.t
            for _ in range(50):
                tm = 0.5 * (ta + tb)
                if mod.diag(dense(tm))["Hr_c"] < 0:
                    ta = tm
                else:
                    tb = tm
            t_bounce = tb
            Yb = dense(tb)
            bounce = mod.diag(Yb)
            bounce["Dn"] = harm(Yb).tolist()
            bounce["Y"] = Yb
        if snapshots is not None:
            for nm, cond in snapshots.items():
                if nm not in snaps and cond(sol.t, d):
                    snaps[nm] = {"t": sol.t, "Y": sol.y.copy()}
        # stop: expanding everywhere and max ln x <= stop_lnx
        if d["Hr_min"] > 0 and np.log(d["xmax"]) <= stop_lnx:
            # refine the crossing by bisection on the dense output
            dense = sol.dense_output()
            ta, tb = sol.t_old, sol.t
            fa = np.log(mod.diag(dense(ta))["xmax"]) - stop_lnx
            if fa > 0:
                for _ in range(40):
                    tm = 0.5 * (ta + tb)
                    if np.log(mod.diag(dense(tm))["xmax"]) - stop_lnx > 0:
                        ta = tm
                    else:
                        tb = tm
                Yend, tend = dense(tb), tb
            else:
                Yend, tend = sol.y.copy(), sol.t
            status = "done"
            break
        if d["xmax"] > 1e6 * max(xb, 1.0) * (1 + abs(A)):
            status = "runaway_density"
            break
        if nstep >= max_steps:
            status = "max_steps"
            break
        if t_wall is not None and _time.time() - tw0 > t_wall:
            status = "wall_time"
            break
        prev_Y, prev_t = sol.y.copy(), sol.t
    if status != "done":
        Yend, tend = prev_Y, prev_t
    dend = mod.diag(Yend)
    out = {"xb": xb, "prof": prof, "A": A, "Nc": Nc, "rtol": rtol, "w": w, "filt": filt, "status": status,
           "nstep": nstep, "nfev": mod.nfev, "t_end": float(tend), "t_bounce": t_bounce, "bg": bgd,
           "end": dend, "series": {k: np.array(v) for k, v in ser.items()}, "Yend": Yend, "G": G, "mod": mod,
           "snaps": snaps, "wall": _time.time() - tw0, "bounce": bounce, "lnft": lnft}
    return out


def fine_measures(run, Y):
    """grid-independent contrast and q-deviation (spectral interpolation including the poles)"""
    mod, G = run["mod"], run["G"]
    b, lam, Hr, Hp, lnu, lnx, nu, x, u, eps, s, y, K2 = mod.aux(Y)
    _, lnxf = G.fine(lnx)
    _, lnqf = G.fine(lnu - lnx)
    vol = np.exp(lam + 2 * b) * G.s ** 2
    xm = np.sum(x * vol) / np.sum(vol)
    xf = np.exp(lnxf)
    qf = np.exp(lnqf)
    return {"contrast": float((xf.max() - xf.min()) / xm), "qdev": float(max(abs(qf.min() - 1), abs(qf.max() - 1))),
            "qmin": float(qf.min()), "qmax": float(qf.max())}


def summarize(run):
    """window maxima and key numbers of one run (JSON-serialisable)."""
    S = run["series"]
    t = S["t"]
    tb = run["t_bounce"]
    pre = t <= tb if tb is not None else np.ones_like(t, dtype=bool)
    post = ~pre
    def mx(k, m):
        return float(np.max(S[k][m])) if np.any(m) else None
    def mn(k, m):
        return float(np.min(S[k][m])) if np.any(m) else None
    qdev = np.maximum(np.abs(S["qmin"] - 1), np.abs(S["qmax"] - 1))
    ib = int(np.argmin(np.abs(t - tb))) if tb is not None else None
    bn = run.get("bounce")
    res = {
        "xb": run["xb"], "prof": run["prof"], "A": run["A"], "Nc": run["Nc"], "rtol": run["rtol"], "w": run["w"],
        "status": run["status"], "nstep": run["nstep"], "t_end": run["t_end"], "t_bounce": tb,
        "Kmax_window": float(np.max(S["Kmax"])), "Kmax_pre_bounce": mx("Kmax", pre), "Kmax_post_bounce": mx("Kmax", post),
        "contrast_initial": float(S["contrast"][0]), "contrast_at_bounce": float(bn["contrast"]) if bn else None,
        "contrast_max_pre": mx("contrast", pre), "contrast_max_post": mx("contrast", post), "contrast_end": float(run["end"]["contrast"]),
        "qdev_initial": float(qdev[0]), "qdev_at_bounce": float(max(abs(bn["qmin"] - 1), abs(bn["qmax"] - 1))) if bn else None,
        "qdev_min_pre": float(np.min(qdev[pre])) if np.any(pre) else None,
        "qdev_max_post": float(np.max(qdev[post])) if np.any(post) else None, "qdev_end": float(max(abs(run["end"]["qmin"] - 1), abs(run["end"]["qmax"] - 1))),
        "qmin_window": float(np.min(S["qmin"])), "qmax_window": float(np.max(S["qmax"])),
        "eps_ratio_min": float(np.min(S["eps_ratio_min"])), "eps_ratio_max": float(np.max(S["eps_ratio_max"])),
        "epsmin_window": float(np.min(S["epsmin"])), "umin_window": float(np.min(S["umin"])),
        "xmax_window": float(np.max(S["xmax"])), "x_c_at_bounce": float(bn["xc"]) if bn else None,
        "a_c_at_bounce": float(bn["a_c"]) if bn else None, "K_at_bounce": float(bn["Kmax"]) if bn else None,
        "grad_local_max": float(np.max(S["grad_local"])), "lam_spread_max": float(np.max(S["lam_spread"])),
        "Gam_sign_changes_max": int(np.max(S["Gam_sign_changes"])), "tail_max": float(np.max(S["tail"])),
        "cM_max": float(np.max(S["cM"])), "cP_max": float(np.max(S["cP"])), "cH_max": float(np.max(S["cH"])),
        "wall_s": round(run["wall"], 2),
    }
    if bn:
        fb = fine_measures(run, bn["Y"])
        res["contrast_at_bounce"], res["qdev_at_bounce"] = fb["contrast"], fb["qdev"]
    if run["status"] == "done":
        fe = fine_measures(run, run["Yend"])
        res["contrast_end"], res["qdev_end"], res["qmin_end"], res["qmax_end"] = fe["contrast"], fe["qdev"], fe["qmin"], fe["qmax"]
    return res
