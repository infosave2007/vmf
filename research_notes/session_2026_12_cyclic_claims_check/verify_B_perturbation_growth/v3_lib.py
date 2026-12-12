#!/usr/bin/env python3
"""Verifier's own evolution code for the task K model with p = w rho (written from scratch; imports neither k_lib nor the
checker's files).  Units l = 1, rho_c = 1.  Comoving gauge ds^2 = -N^2 dt^2 + Lam^2 dchi^2 + r^2 dOmega^2.

Equations used and where they come from (my derivation, see report):
  Tower Friedmann law per shell (Hamiltonian constraint):  Hr^2 = s(u) - kappa,  s = u/(1+u),  kappa = (1-Gamma^2)/r^2
  Mass equations:  M' = 4 pi rho r^2 r',  M_t = -4 pi p r^2 r_t   ->  (ln u)_t = -3 N Hr (1 + w x/u)
  Fluid:  (ln x)_t = -(1+w) N (Hp + 2 Hr)   (x EVOLVED, not taken from the conservation integral),  nu' = -(w/(1+w)) (ln x)'
  Momentum constraint:  (r Hr)' = Hp r'   ->   Gamma_t = N nu' r Hr / Lam
  d/dt of the Hamiltonian constraint with the above gives
      Hr_t = N [ (B' + cot chi) nu' e^{-2L} + s - (3/2) eps^2 (u + w x) - Hr^2 ]              (derived by me, no K2 needed)
  Hp_t = N [ K2 - Hp^2 + e^{-2L} (nu'' + nu'^2 - nu' L') ],  K2 = s(1-9s+9s^2) + (3/2) eps^2[(1-6s)(y-x) - 2y] + 9 eps^3 x y
      (K2 is the repo formula for general matter, verify/v1b_general_matter.py; I checked its homogeneous limit for any w
       analytically: K2 = s - (3/2) eps^2 (1+w) x = Hdot + H^2.  For w != 1/3 the momentum-constraint residual of the run is
       the independent test of this formula.)
Differences from k_lib: 6th-order finite differences (k_lib: cosine pseudo-spectral), x evolved by the energy equation,
lapse normalised to 1 at the first grid point (t = proper time of the centre), w may be switched at the centre bounce.
Fields (even at both poles) on chi_j = (j+1/2) pi/n:  B = ln(r/sin chi), L = ln Lam, Hr, Hp, lnu, lnx.
"""
import numpy as np
from scipy.integrate import DOP853


class Grid:
    def __init__(self, n):
        self.n = n; self.h = np.pi / n
        self.chi = (np.arange(n) + 0.5) * self.h
        self.s = np.sin(self.chi); self.c = np.cos(self.chi); self.cot = self.c / self.s

    def _ext(self, f):
        return np.concatenate([f, f[::-1]])          # 2 pi periodic even extension

    def d1(self, f):
        fe = self._ext(f)
        r = lambda k: np.roll(fe, -k) - np.roll(fe, k)
        return ((3 / 4) * r(1) - (3 / 20) * r(2) + (1 / 60) * r(3))[: self.n] / self.h

    def d2(self, f):
        fe = self._ext(f)
        r = lambda k: np.roll(fe, -k) + np.roll(fe, k)
        return (-(49 / 18) * fe + (3 / 2) * r(1) - (3 / 20) * r(2) + (1 / 90) * r(3))[: self.n] / self.h ** 2


def background(xb, w):
    ab = np.sqrt((1 + xb) / xb)                      # bounce: x_b/(1+x_b) = 1/a_b^2
    a0 = ab * xb ** (1.0 / (3 * (1 + w)))            # x = 1 on the contracting side
    H02 = 0.5 - 1.0 / a0 ** 2
    if H02 <= 0:
        raise ValueError("no contracting state with x = 1: need a0^2 > 2")
    return dict(xb=xb, w=w, ab=ab, a0=a0, H0=-np.sqrt(H02), efolds=float(np.log(a0 / ab)))


def initial(G, bg, kind, A):
    """exact solutions of the three constraints on the slice x_bg = 1 (derived in the report):
       'P1': u = 1 + A cos^2 chi, kappa untouched;  'V1': kappa = (1 - beta cos^2 chi)/a0^2 with beta = A (amplitude IS beta here)."""
    a0 = bg["a0"]; one = np.ones(G.n); c, s = G.c, G.s
    if kind == "P1":
        u = 1 + A * c ** 2; tan_up = -2 * A * s ** 2; kap = one / a0 ** 2; tan_kp = 0 * one; Gf = one
    elif kind == "V1":
        u = one.copy(); tan_up = 0 * one; kap = (1 - A * c ** 2) / a0 ** 2; tan_kp = 2 * A * s ** 2 / a0 ** 2; Gf = np.sqrt(1 + A * s ** 2)
    elif kind == "H":
        u = one.copy(); tan_up = 0 * one; kap = one / a0 ** 2; tan_kp = 0 * one; Gf = one
    else:
        raise ValueError(kind)
    x = u + tan_up / 3
    eps = 1 / (1 + u); ss = u * eps
    Hr = -np.sqrt(ss - kap)
    Hp = Hr + (eps ** 2 * tan_up - tan_kp) / (2 * Hr)
    return np.concatenate([np.log(a0) * one, np.log(a0 / Gf), Hr, Hp, np.log(u), np.log(x)])


class Model:
    def __init__(self, G, w):
        self.G = G; self.w = w

    def parts(self, Y):
        return np.split(Y, 6)

    def rhs(self, t, Y):
        G, w = self.G, self.w
        B, L, Hr, Hp, lnu, lnx = self.parts(Y)
        nu = -(w / (1 + w)) * (lnx - lnx[0])
        N = np.exp(nu)
        x = np.exp(lnx); u = np.exp(lnu); eps = 1 / (1 + u); s = u * eps; y = w * x
        nup = G.d1(nu); nupp = G.d2(nu); Bp = G.d1(B); Lp = G.d1(L)
        e2 = np.exp(-2 * L)
        K2 = s * (1 - 9 * s + 9 * s * s) + 1.5 * eps ** 2 * ((1 - 6 * s) * (y - x) - 2 * y) + 9 * eps ** 3 * x * y
        dB = N * Hr
        dL = N * Hp
        dHr = N * ((Bp + G.cot) * nup * e2 + s - 1.5 * eps ** 2 * (u + y) - Hr ** 2)
        dHp = N * (K2 - Hp ** 2 + e2 * (nupp + nup ** 2 - nup * Lp))
        dlnu = -3 * N * Hr * (1 + y / u)
        dlnx = -(1 + w) * N * (Hp + 2 * Hr)
        return np.concatenate([dB, dL, dHr, dHp, dlnu, dlnx])

    def diag(self, Y):
        G = self.G
        B, L, Hr, Hp, lnu, lnx = self.parts(Y)
        x = np.exp(lnx); u = np.exp(lnu); s = u / (1 + u)
        q = u / x
        rp = G.c + G.d1(B) * G.s
        Gam = np.exp(B - L) * rp
        r = np.exp(B) * G.s
        cM = (3 * (x - u) * rp - G.s * u * G.d1(lnu)) / (3 * x)
        Hs = np.max(np.abs(Hr)) + np.max(np.abs(Hp)) + 1e-300
        cP = (G.d1(Hr) * G.s + (Hr - Hp) * rp) / Hs
        cH = (Gam ** 2 - 1 - r ** 2 * (Hr ** 2 - s)) / (1 + r ** 2 * (Hr ** 2 + s))
        return dict(qdev=float(np.max(np.abs(q - 1))), qmin=float(q.min()), qmax=float(q.max()), a_c=float(np.exp(B[0])),
                    x_c=float(x[0]), xmax=float(x.max()), xmin=float(x.min()), Hr_c=float(Hr[0]), Hr_min=float(Hr.min()),
                    contrast=float((x.max() - x.min()) / np.mean(x)),
                    cM=float(np.abs(cM).max()), cP=float(np.abs(cP).max()), cH=float(np.abs(cH).max()))


def evolve(xb, kind, A, w_contr, w_post=None, n=64, rtol=1e-11, max_step=0.02, max_steps=400000):
    """from x = 1 (contracting) to xmax <= 1 (expanding).  If w_post is given, w is switched at the centre bounce
    (instantaneous, on the comoving slice; energy density continuous; the constraints contain no pressure)."""
    G = Grid(n); bg = background(xb, w_contr)
    Y = initial(G, bg, kind, A)
    mod = Model(G, w_contr)
    d0 = mod.diag(Y)
    ser = [dict(d0, t=0.0, phase="pre")]
    t = 0.0; bounce = None; status = "running"; nstep = 0
    cmax = {k: d0[k] for k in ("cM", "cP", "cH")}
    sol = DOP853(mod.rhs, t, Y, t_bound=np.inf, rtol=rtol, atol=rtol * 1e-3, max_step=max_step)
    while True:
        sol.step(); nstep += 1
        if sol.status == "failed" or not np.all(np.isfinite(sol.y)):
            status = "failed"; break
        d = mod.diag(sol.y)
        if bounce is None and d["Hr_c"] >= 0:
            dense = sol.dense_output(); ta, tb = sol.t_old, sol.t
            for _ in range(60):
                tm = 0.5 * (ta + tb)
                if mod.diag(dense(tm))["Hr_c"] < 0: ta = tm
                else: tb = tm
            Yb = dense(tb); bounce = dict(mod.diag(Yb), t=tb)
            ser.append(dict(bounce, phase="bounce"))
            if w_post is not None:
                mod = Model(G, w_post)
            sol = DOP853(mod.rhs, tb, Yb, t_bound=np.inf, rtol=rtol, atol=rtol * 1e-3, max_step=max_step)
            continue
        for k in cmax: cmax[k] = max(cmax[k], d[k])
        ser.append(dict(d, t=sol.t, phase="pre" if bounce is None else "post"))
        if bounce is not None and d["Hr_min"] > 0 and d["xmax"] <= 1.0:
            dense = sol.dense_output(); ta, tb = sol.t_old, sol.t
            if mod.diag(dense(ta))["xmax"] > 1.0:
                for _ in range(50):
                    tm = 0.5 * (ta + tb)
                    if mod.diag(dense(tm))["xmax"] > 1.0: ta = tm
                    else: tb = tm
            end = mod.diag(dense(tb)); status = "done"; break
        if nstep >= max_steps or d["qdev"] > 0.5:
            status = "max_steps" if nstep >= max_steps else "nonlinear"; end = d; break
    if status == "failed":
        end = ser[-1]
    return dict(bg=bg, d0=d0, bounce=bounce, end=end, ser=ser, status=status, nstep=nstep, cmax=cmax)
