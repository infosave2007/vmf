#!/usr/bin/env python3
"""H1: late universe and exact CLASS residuals with r = 2 delta0 x_s / V_freeze as the parameter.

Everything about data, CLASS and the scalar equation is imported from the read-only
cuscuton-cycles clone. New here: x_s is tied to V_freeze, and h is found at fixed r.
Paths: H1_SCRATCH, CUSCUTON_REPO, H1_DATA, H1_WORK (environment variables).
Order: run_grid.py c0; grid; jac; fit.py; run_local.py; d4_frozen.py; fit_more.py; analyse.py; d5_*.py; posthoc_*.py; summary.py
"""
import hashlib, math, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

SCR = os.environ.get("H1_SCRATCH", "/tmp/uni")  # holds data/ (tables of fit_v8.SOURCES) and work_data/ (cache)
REPO = Path(os.environ.get("CUSCUTON_REPO", "/home/user/infosave2007/cuscuton-cycles")) / "verification"
DATA = Path(os.environ.get("H1_DATA", SCR + "/data"))
WORK = Path(os.environ.get("H1_WORK", SCR + "/work_data/h1"))
sys.path[:0] = [str(REPO), str(REPO / "likelihood")]
import mcmc_v9 as mc  # noqa: E402
import research_lqc_cuscuton_v4_hot_big_bang as v4  # noqa: E402
import research_lqc_cuscuton_v8_data_comparison as v8  # noqa: E402

COMBOS = mc.likelihood.COMBINATIONS
SHORT = ("P+DESI", "+Pantheon+", "+Union3", "+DESY5", "+Dovekie")
SMIN = 1e-3  # x_s/x_0 floor of mcmc_v9.exact; below it screening is absent today
CEN = np.array([1.03905, 0.02243, 0.1190, 0.967, 1.8791, 0.0596, 1.0007])
SIG = np.array([0.00025, 0.00012, 0.0008, 0.0035, 0.010, 0.006, 0.0022])


_write = mc.write_table


def write_table(path, columns):
    """At r=1 the early dark energy is zero to rounding, and CLASS tests p/rho of the first row: set w=-1 there."""
    if abs(columns[0, 0]) < 1e-3:
        columns = columns.copy()
        columns[0, 0] = 1e-9
        columns[0, 1] = -1e-9
    _write(path, columns)


mc.write_table = write_table


_solve = v8.solve_hubble


def x_of(source, kin, s, d):
    """kin is capped: only rejected trial steps of the integrator reach it."""
    return _solve(max(source, 1e-9), min(kin, 0.95), s, d)


v8.solve_hubble = x_of


def s_from(amp_f, r, d):
    return max(r * amp_f / (2 * d), SMIN)


def evolve(amp_f, om, h, c, r, d, phi_f=v8.PHI_FREEZE):
    """phi, phi_N at N=0 and dense solution for V_freeze=amp_f (units x_0)."""
    s = s_from(amp_f, r, d)
    shape = v4.make_periodic_hbb_potential(V_DE=1.0, c_de=c)
    A = amp_f / shape(phi_f)[0]
    ore = v8.OMEGA_R_H2 / h**2

    def rhs(N, y):
        V, Vp = shape(y[0])
        m, rad = om * math.exp(-3 * N), ore * math.exp(-4 * N)
        x = x_of(m + rad + A * V, y[1]**2 / 6, s, d)
        e = math.exp(-x / s) if x < 700 * s else 0.0
        return [y[1], -(3 - 0.5 * (3 * m + 4 * rad + y[1]**2 * x) / (x * (1 + 2 * d * e))) * y[1] - 3 * A * Vp / x]

    sol = solve_ivp(rhs, (-7, 0), [phi_f, 0], rtol=1e-8, atol=1e-11, dense_output=True)
    p, q = sol.y[:, -1]
    today = x_of(om + ore + A * shape(p)[0], q * q / 6, s, d)
    return today, s, A, sol.sol, shape, ore


def late(om, h, c, r, d, n=701):
    """Late universe at fixed r. rho_de is the density a standard Friedmann equation infers."""
    def f(lv):
        return evolve(math.exp(lv), om, h, c, r, d)[0] - 1
    # x(today) grows with V_freeze: V at fixed r adds rho - 2 delta0 s (1-exp(-x/s)) > 0
    lo, hi = math.log(0.3), math.log(1.2)
    while f(hi) < 0:
        lo, hi = hi, hi + 0.4
        if hi > 8:
            raise ValueError("no solution with 3H^2(0)=x_0")
    while f(lo) > 0:
        lo -= 0.5
    lv = brentq(f, lo, hi, xtol=1e-10)
    Vf = math.exp(lv)
    _, s, A, sol, shape, ore = evolve(Vf, om, h, c, r, d)
    N = np.linspace(-7, 0, n)
    y = sol(N)
    V = A * np.array([shape(p)[0] for p in y[0]])
    fl = om * np.exp(-3 * N) + ore * np.exp(-4 * N)
    x = np.array([x_of(a + b, q * q / 6, s, d) for a, b, q in zip(fl, V, y[1])])
    # direct form avoids the cancellation x - fluids at early times
    rho = y[1]**2 * x / 6 + V - 2 * d * s * (-np.expm1(-np.minimum(x / s, 700)))
    sc = 2 * d * np.exp(-np.minimum(x / s, 700))
    dx = -(3 * om * np.exp(-3 * N) + 4 * ore * np.exp(-4 * N) + y[1]**2 * x) / (1 + sc)
    drho = dx + 3 * om * np.exp(-3 * N) + 4 * ore * np.exp(-4 * N)
    return {"N": N, "x": x, "rho_de": rho, "drho": drho, "s": s, "Vf": Vf, "A": A, "V": V, "phi": y[0], "phiN": y[1],
            "omega_r": ore, "om": om, "h": h}


def om_of(q, h):
    return (q[1] + q[2] + mc.likelihood.M_NU / 93.14) / h**2


def theta(h, q, c, r, d, lcdm=False):
    """Copy of mcmc_v9.acoustic_angle with the tied background."""
    om, b = om_of(q, h), q[1]
    g1, g2 = 0.0783 * b**-0.238 / (1 + 39.5 * b**0.763), 0.560 / (1 + 21.1 * b**1.81)
    zs = 1048 * (1 + 0.00124 * b**-0.738) * (1 + g1 * (om * h * h)**g2)
    ore = v8.OMEGA_R_H2 / h**2
    N = np.linspace(-math.log1p(zs), 0, 1500)
    x = om * np.exp(-3 * N) + ore * np.exp(-4 * N)
    if lcdm:
        x = x + 1 - om - ore
    else:
        L = late(om, h, c, r, d, 301)
        x = x + np.interp(N, L["N"], L["rho_de"])
    D = np.trapezoid(np.exp(-N) / np.sqrt(x), N)
    R = 31500 * b * (2.7255 / 2.7)**-4
    la = np.linspace(-20, -math.log1p(zs), 3000)
    a = np.exp(la)
    snd = np.trapezoid(1 / (a * np.sqrt(3 * (1 + R * a)) * np.sqrt(om / a**3 + ore / a**4)), la)
    return 100 * snd / D


def find_h(q, c, r, d):
    f = lambda h: theta(h, q, c, r, d) - q[0]  # noqa: E731
    lo = 0.50
    while lo < 1.19:
        if f(lo + 0.05) > 0:
            return brentq(f, lo, lo + 0.05, xtol=1e-7)
        lo += 0.05
    raise ValueError("h outside range")


def key(q, c, r, d, tag):
    return hashlib.sha1((tag + ",".join(f"{v:.10g}" for v in [*q, c, r, d])).encode()).hexdigest()[:20]


def exact(q, c, r, d, lcdm=False, **kw):
    """Residual vectors (dict), derived (h, Om, sigma8), s, Vf. Cached on disk unless observables are asked."""
    tag = "lcdm" if lcdm else kw.get("perturbations", "cusc")
    f = WORK / "cache" / (key(q, 0 if lcdm else c, 0 if lcdm else r, 0 if lcdm else d, tag) + ".npz")
    if f.exists() and not kw.get("observables"):
        z = np.load(f)
        return z["v"], z["der"]
    p = np.empty(10)
    p[:7], p[7], p[8], p[9] = q, c, 0, d
    if lcdm:
        out = mc.exact(p, "lcdm", **kw)
        extra = [0.0, 0.0]
    else:
        h = find_h(q, c, r, d)
        L = late(om_of(q, h), h, c, r, d, 11)
        p[8] = L["s"]
        # h and the potential amplitude are already known; do not solve for them again
        saved = mc.hubble_parameter, v8.late_universe
        mc.hubble_parameter = lambda *_: h
        v8.late_universe = lambda *_: {"omega_r": L["omega_r"], "V_DE_over_x0": L["A"]}
        try:
            out = mc.exact(p, "strong_screening", **kw)
        finally:
            mc.hubble_parameter, v8.late_universe = saved
        extra = [L["s"], L["Vf"]]
    v = np.concatenate([out[0][b] for b in mc.BLOCKS])
    der = np.array([*out[1], *extra])
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, v=v, der=der)
    return (v, der, out[2]) if kw.get("observables") else (v, der)


SIZES = np.array([613, 2, 9, 13, 2])


def setup():
    mc.prepare(DATA, WORK)
    return sizes()


def sizes():
    lk = mc.likelihood
    n = [613, 2, 9, len(lk.PLANCK["desi_val"]), 2] + [len(lk.SUPERNOVAE[k][0]) for k in mc.SN_SETS]
    return np.array(n)


def mask(combo, sz):
    e = np.concatenate([[0], np.cumsum(sz)])
    use = mc.used_blocks(combo)
    m = np.zeros(e[-1], bool)
    for i, b in enumerate(mc.BLOCKS):
        if b in use:
            m[e[i]:e[i + 1]] = True
    return m


def parts(v, combo, sz):
    e = np.concatenate([[0], np.cumsum(sz)])
    return {b: float(v[e[i]:e[i + 1]] @ v[e[i]:e[i + 1]]) for i, b in enumerate(mc.BLOCKS) if b in mc.used_blocks(combo)}
