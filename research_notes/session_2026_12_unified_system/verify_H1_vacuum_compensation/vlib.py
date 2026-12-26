#!/usr/bin/env python3
"""Verifier's own late universe, CLASS call and residual vector. No file of the builder is imported.

From the author's repository: data loaders and band powers of likelihood/fit_v8.py, CLASS built with his patch.
Background: variables phi, v=dphi/dt/H0 in ln a. Densities in units of x_0=3H0^2.
Screening law x + 2 d s (1-exp(-x/s)) = rho solved in closed form: y=x/s = b + W(2 d exp(-b)), b=rho/s-2d.
"""
import hashlib, math, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import lambertw

SCR = Path(os.environ.get("VSCR", "/tmp/uni"))
REPO = Path(os.environ.get("CUSCUTON_REPO", "/home/user/infosave2007/cuscuton-cycles")) / "verification"
CACHE = SCR / "work_verify_data"
sys.dont_write_bytecode = True
sys.path[:0] = [str(REPO / "likelihood"), str(REPO)]
import fit_v8 as F8  # noqa: E402

COMBOS = F8.COMBINATIONS
SN = ("pantheonplus", "union3", "desy5", "dovekie")
BLOCKS = ("plik", "low", "lens", "desi", "prior", *SN)
PF, PER, ORH2, MNU = 23.64604833, 40.0, 4.18e-5, 0.06
KP = 2 * math.pi / PER
AN = np.array([1, 0.45, 0.18, 0.05]); NN = np.arange(1, 5)


def g012(p):
    a = NN * KP * p
    return AN @ np.sin(a), KP * ((AN * NN) @ np.cos(a)), -KP**2 * ((AN * NN**2) @ np.sin(a))


GF = g012(PF)[0]


def ysol(rho, s, d):
    b = rho / s - 2 * d
    return b + lambertw(2 * d * np.exp(-np.minimum(b, 700.0))).real


class Late:
    """om, h, slope c, delta0 d, and either r (V_f tied to s) or s; v shooting to x(0)=1."""

    def __init__(self, om, h, c, d, r=None, s=None, n=1401, Ni=-7.0):
        self.om, self.h, self.c, self.d, self.r, self.sfix, self.Ni = om, h, c, d, r, s, Ni
        self.orr = ORH2 / h**2
        self.Ade = c * PER / (2 * math.pi)
        f = lambda lv: self._today(math.exp(lv)) - 1  # noqa: E731
        grid = np.linspace(math.log(0.3), math.log(80), 45)
        last = f(grid[0])
        for a, b in zip(grid, grid[1:]):
            new = f(b)
            if last < 0 <= new:
                break
            last = new
        else:
            raise ValueError("no closure")
        self.Vf = math.exp(brentq(f, a, b, xtol=1e-11))
        self.s = self._s(self.Vf)
        sol = self._run(self.Vf, True)
        N = self.N = np.linspace(Ni, 0, n)
        self.phi, self.v = sol.sol(N)
        G = np.array([g012(p) for p in self.phi])
        self.V = self.Vf * np.exp(self.Ade * (G[:, 0] - GF))
        self.V1 = self.V * self.Ade * G[:, 1]
        self.V2 = self.V * ((self.Ade * G[:, 1])**2 + self.Ade * G[:, 2])
        self.m, self.rad = om * np.exp(-3 * N), self.orr * np.exp(-4 * N)
        y = self.y = ysol(self.m + self.rad + self.V + self.v**2 / 6, self.s, d)
        self.x = y * self.s
        ey = np.exp(-np.minimum(y, 700.0))
        self.rho = self.v**2 / 6 + self.V - 2 * d * self.s * (1 - ey)
        self.scr = 2 * d * ey
        self.dx = -(3 * self.m + 4 * self.rad + self.v**2) / (1 + self.scr)
        self.p = -self.rho - (self.dx + 3 * self.m + 4 * self.rad) / 3
        self.w = self.p / self.rho

    def _s(self, Vf):
        return max(self.r * Vf / (2 * self.d), 1e-3) if self.r is not None else self.sfix

    def _run(self, Vf, dense=False):
        s, d, A = self._s(Vf), self.d, self.Ade

        def rhs(N, u):
            g, g1, _ = g012(u[0])
            V = Vf * math.exp(A * (g - GF))
            m = self.om * math.exp(-3 * N) + self.orr * math.exp(-4 * N)
            b = (m + V + min(u[1]**2, 1e8) / 6) / s - 2 * d
            y = b + (lambertw(2 * d * math.exp(-b)).real if b < 700 else 0.0)
            E = math.sqrt(y * s)
            return [u[1] / E, -3 * u[1] - 3 * V * A * g1 / E]
        return solve_ivp(rhs, (self.Ni, 0), [PF, 0.0], method="DOP853", rtol=1e-9, atol=[1e-11, 1e-13], dense_output=dense)

    def _today(self, Vf):
        p, v = self._run(Vf).y[:, -1]
        V = Vf * math.exp(self.Ade * (g012(p)[0] - GF))
        s = self._s(Vf)
        return float(ysol(self.om + self.orr + V + v * v / 6, s, self.d)) * s

    def table(self, name):
        r0 = self.rho[-1]
        dp = CubicSpline(self.N, self.p)(self.N, 1)
        rho, p = self.rho.copy(), self.p.copy()
        if abs(rho[0]) < 1e-6:
            rho[0], p[0] = 1e-9, -1e-9  # CLASS tests p/rho of the first row; both are rounding noise there
        C = np.column_stack([rho / r0, p / r0, dp / r0, self.v, 3 * self.V1, 3 * self.V2, self.scr * self.dx / 3])
        with open(name, "w") as f:
            f.write(f"{len(C)} {self.Ni}\n")
            np.savetxt(f, C, fmt="%.12e")


def omega_m(q, h):
    return (q[1] + q[2] + MNU / 93.14) / h**2


def angle(q, h, c, d, r):
    """100 r_s/D_M at a Hu-Sugiyama z*; only a coordinate, CLASS never sees it."""
    om, b = omega_m(q, h), q[1]
    wm = om * h * h
    g1, g2 = 0.0783 * b**-0.238 / (1 + 39.5 * b**0.763), 0.560 / (1 + 21.1 * b**1.81)
    zs = 1048 * (1 + 0.00124 * b**-0.738) * (1 + g1 * wm**g2)
    Ns = -math.log1p(zs)
    orr = ORH2 / h**2
    L = None if d is None else Late(om, h, c, d, r=r, n=401)
    N = np.linspace(Ns, 0, 1601)
    de = (1 - om - orr) if L is None else CubicSpline(L.N, L.rho)(N)
    D = np.trapezoid(np.exp(-N) / np.sqrt(om * np.exp(-3 * N) + orr * np.exp(-4 * N) + de), N)
    # sound horizon in closed form (matter+radiation+baryon loading)
    R = 31500 * b * (2.7255 / 2.7)**-4
    a = np.exp(np.linspace(-22, Ns, 4001))
    rs = np.trapezoid(1 / np.sqrt(3 * (1 + R * a) * (om * a + orr)) * a, np.log(a))
    return 100 * rs / D


def solve_h(q, c, d, r):
    f = lambda h: angle(q, h, c, d, r) - q[0]  # noqa: E731
    hs = np.arange(0.46, 0.96, 0.04)
    last = None
    for h in hs:
        try:
            new = f(h)
        except ValueError:
            new = None
        if last is not None and new is not None and last * new <= 0:
            return brentq(f, h - 0.04, h, xtol=1e-8)
        if new is None and last is not None:
            break
        last = new
    # closure may fail just above the wanted h: bisect the last interval
    lo, hi = h - 0.04, h
    for _ in range(14):
        m = 0.5 * (lo + hi)
        try:
            t = f(m)
        except ValueError:
            hi = m
            continue
        if last * t <= 0:
            return brentq(f, lo, m, xtol=1e-8)
        lo, last = m, t
    raise ValueError("no h")


def prepare():
    F8.load_planck(SCR / "data" / next(iter(F8.SOURCES)))
    F8.load_supernovae(SCR / "data")


def sizes():
    return np.array([613, 2, 9, len(F8.PLANCK["desi_val"]), 2] + [len(F8.SUPERNOVAE[n][0]) for n in SN])


def class_vector(q, h, L, tag, extra=None):
    from classy import Class
    P = F8.PLANCK
    S = {"h": h, "omega_b": q[1], "omega_cdm": q[2], "n_s": q[3], "A_s": q[4] * math.exp(2 * q[5]) * 1e-9, "tau_reio": q[5],
         "N_ur": 2.0308, "N_ncdm": 1, "m_ncdm": MNU, "T_ncdm": 0.71611, "output": "tCl,pCl,lCl,mPk", "lensing": "yes",
         "l_max_scalars": 2550, "non_linear": "hmcode", "P_k_max_h/Mpc": 5.0}
    if L is not None:
        name = CACHE / f"tab_{tag}_{os.getpid()}.dat"
        L.table(name)
        S.update({"Omega_Lambda": 0, "fluid_equation_of_state": "cuscuton", "cuscuton_file": str(name), "use_ppf": "no"})
    S.update(extra or {})
    c = Class(); c.set(S); c.compute()
    cal2 = q[6]**2
    cl = c.lensed_cl(2520); ell = cl["ell"].astype(float)
    T2 = (2.7255e6)**2
    f = ell * (ell + 1) / (2 * math.pi) * T2
    out = [P["W_plik"] @ (P["plik_X_data"] - F8.plik_bins(cl["tt"] * f, cl["te"] * f, cl["ee"] * f) / cal2)]
    ct = cl["tt"] * T2
    low = [(P["lowl_X_data"][i] - P["lowl_bweight"][P["lowl_blmin"][i]:P["lowl_blmax"][i] + 1] @ ct[2 + P["lowl_blmin"][i]:3 + P["lowl_blmax"][i]] / cal2)
           / P["lowl_X_sig"][i] for i in range(2)]
    out.append(np.array(low))
    raw = c.raw_cl(2520)["pp"]; l = np.arange(len(raw), dtype=float)
    pp = np.concatenate([raw * (l * (l + 1))**2 / (2 * math.pi), np.zeros(300)])
    lens = [P[f"lens_win_w_{i}"] @ pp[P[f"lens_win_ell_{i}"]] + P[f"lens_dwin_w_{i}"] @ pp[P[f"lens_dwin_ell_{i}"]] - P["lens_fid_corr"][i - 1] for i in range(1, 10)]
    out.append(P["W_lens"] @ (P["lens_bandpowers"] - np.array(lens)))
    # distances from my own background integral, not from the CLASS table, normalised by CLASS r_drag
    B = c.get_background(); z = B["z"][::-1]; k = z < 3
    dm = CubicSpline(z[k], B["comov. dist."][::-1][k]); H = CubicSpline(z[k], B["H [1/Mpc]"][::-1][k])
    rd = c.rs_drag(); bao = []
    for zz, kind in zip(P["desi_z"], P["desi_qty"]):
        a, b = float(dm(zz)), 1 / float(H(zz))
        bao.append({"DM_over_rs": a, "DH_over_rs": b, "DV_over_rs": (zz * a * a * b)**(1 / 3)}[str(kind)] / rd)
    out.append(P["W_desi"] @ (np.array(bao) - P["desi_val"]))
    out.append(np.array([(q[5] - 0.0544) / 0.0073, (q[6] - 1) / 0.0025]))
    out += [F8.sn_residual(n, dm) for n in SN]
    der = [h, omega_m(q, h), c.sigma8(), 0 if L is None else L.s, 0 if L is None else L.Vf, float((cl["tt"] * f)[2]), c.age()]
    c.struct_cleanup(); c.empty()
    return np.concatenate(out), np.array(der)


def exact(q, c=0.0, r=None, d=None):
    """q: 7 standard numbers; r=None and d=None is LCDM. Cached."""
    q = np.asarray(q, float)
    key = hashlib.sha1(repr(([f"{v:.10g}" for v in q], None if d is None else [f"{v:.10g}" for v in (c, r, d)])).encode()).hexdigest()[:20]
    f = CACHE / "c" / f"{key}.npz"
    if f.exists():
        z = np.load(f); return z["v"], z["der"]
    h = solve_h(q, c, d, r)
    L = None if d is None else Late(omega_m(q, h), h, c, d, r=r, n=2001)
    v, der = class_vector(q, h, L, "x")
    f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, v=v, der=der)
    return v, der


def mask(combo, sz):
    e = np.concatenate([[0], np.cumsum(sz)]); m = np.zeros(e[-1], bool); m[:e[5]] = True
    n = combo.replace("planck_desi", "").strip("_")
    if n:
        i = 5 + SN.index(n); m[e[i]:e[i + 1]] = True
    return m
