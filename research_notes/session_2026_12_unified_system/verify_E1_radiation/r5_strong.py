"""V8 strong screening fits (delta0=1) at the frozen phi of the new point, own late solver, CAMB, tables of V8 (Planck + DESI).
Four fits: published phi; new phi with all free; new phi with c_de held at the published value and the rest free; new phi with all nine published numbers held.
Also the modulation response dN/dln c today is not repeated here. Usage: r5_strong.py phi_new"""
import json, math, sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from r4_isocurvature import residual, SC, HERE, CC
WR = 4.18e-5


def shape(p, cde):
    t, A = 2 * math.pi * p / 40, cde * 40 / (2 * math.pi)
    g = math.sin(t) + .45 * math.sin(2 * t) + .18 * math.sin(3 * t) + .05 * math.sin(4 * t)
    d = math.cos(t) + .9 * math.cos(2 * t) + .54 * math.cos(3 * t) + .2 * math.cos(4 * t)
    V = math.exp(A * g)
    return V, cde * d * V


def invert(rho, s, d0):
    """x + 2 d0 s (1-exp(-x/s)) = rho"""
    x = max(rho - 2 * d0 * s, rho / (1 + 2 * d0))
    for _ in range(60):
        e = math.exp(-min(x / s, 700))
        dx = (x + 2 * d0 * s * (1 - e) - rho) / (1 + 2 * d0 * e)
        x -= dx
        if abs(dx) < 1e-14 * x: break
    return x


def w_table(om, h, cde, s, phi, d0=1.0):
    """field equation in e-folds with the velocity in cosmic time (units of sqrt(x0)); w of the inferred dark energy from its density"""
    wr = WR / h**2
    fl = lambda N: om * math.exp(-3 * N) + wr * math.exp(-4 * N)
    def run(lv, dense=False):
        A = math.exp(lv)
        def rhs(N, y):
            V, V1 = shape(y[0], cde)
            H = math.sqrt(invert(y[1]**2 / 2 + A * V + fl(N), s, d0) / 3)
            return [y[1] / H, -3 * y[1] - A * V1 / H]
        r = solve_ivp(rhs, (-7, 0), [phi, 0.0], rtol=1e-9, atol=1e-12, dense_output=dense)
        X = lambda N, y: invert(y[1]**2 / 2 + A * shape(y[0], cde)[0] + fl(N), s, d0)
        return (r.sol, X) if dense else X(0.0, r.y[:, -1]) - 1
    c = math.log((1 - om + 2 * d0 * s) / shape(phi, cde)[0])
    lv = brentq(run, c - 3, c + 1.5, xtol=1e-10)
    sol, X = run(lv, True)
    N = np.linspace(-3, 0, 601)
    r = np.array([X(n, sol(n)) - fl(n) for n in N])
    from scipy.interpolate import CubicSpline
    w = -1 - CubicSpline(N, r)(N, 1) / 3 / r
    return N, w


def table(p, phi):
    h = p[0] / 100
    N, w = w_table((p[1] + p[2] + 0.06 / 93.14) / h**2, h, p[7], math.exp(p[8]), phi)
    a = np.exp(N)
    return np.concatenate([[1e-6, 0.97 * a[0]], a]), np.concatenate([[-1, -1], w])


def fit(p, phi, free, J=None):
    sc = np.array([*SC, 0.07, 0.15])
    fun = lambda p: residual(p[:7], 0.0, 0, table(p, phi))
    r = fun(p)
    first = float(r @ r)
    for it in range(8):
        if it % 3 == 0: J = np.column_stack([(fun(p + 0.3 * sc * e) - fun(p - 0.3 * sc * e)) / 0.6 for e in np.eye(9)[free]])
        st = np.zeros(9)
        st[free] = -np.linalg.lstsq(J, r, rcond=None)[0]
        t = 1.0
        while t > 0.05:
            q = p + t * sc * st
            n = fun(q)
            if n @ n < r @ r: break
            t /= 2
        else: break
        gain = r @ r - n @ n
        p, r = q, n
        if gain < 0.01: break
    return first, float(r @ r), p


if __name__ == "__main__":
    new, old = float(sys.argv[1]), 23.64604833
    rec = json.loads((CC / "data/v8_likelihood_fits.json").read_text())["fits"]
    q = next(x for x in rec if x["data"] == "planck_desi" and x["model"] == "strong_screening" and x["delta0"] == 1.0)
    p = np.array([100 * q["h"], q["omega_b_h2"], q["omega_c_h2"], q["n_s"], q["A_s_1e9"], q["tau"], 1.001, q["c_de"], math.log(q["x_s_over_x0"])])
    N, w = w_table(0.310, 0.677, 1.3, 1e-3, old)
    print("w0 V4-like", w[-1])
    allp, noc = np.arange(9), np.array([0, 1, 2, 3, 4, 5, 6, 8])
    out = {"phi_new": new, "recorded_chi2": q["chi2"]}
    def put(name, f):
        out[name] = {"chi2_at_start": f[0], "chi2": f[1], "c_de": f[2][7], "x_s_over_x0": math.exp(f[2][8]), "h": f[2][0] / 100}
        print(name, out[name], flush=True)
        (HERE / "r5_strong.json").write_text(json.dumps(out, indent=1, default=float))
    a = fit(p, old, allp); put("published_phi", a)
    c = fit(a[2], new, noc); put("new_phi_old_c_de_rest_free", c)
    g = c[2].copy(); g[7] *= 1.057
    b = fit(g, new, allp); put("new_phi_all_free", b)
