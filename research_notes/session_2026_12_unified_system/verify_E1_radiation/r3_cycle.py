"""Rest of the cycle at a point: own late integration from the frozen phi through today, turnaround, contraction to the next bounce, weak screening of V4.
Densities in units of rho_today before the contraction. Gives V_DE, epochs, w0 and the phase of the next bounce. Usage: r3_cycle.py"""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from r2_region import Model, RDE, ODE, ZEQ, MPL, HERE
from r5_strong import shape, invert


def late(M, o):
    E = o["E"]
    U = RDE / E**4 / ODE                       # rho today in rho_c
    s = 1e-3 / (1 + 2e-3)                      # x_s in units of rho_today
    r0 = (1 - ODE) / (2 + ZEQ); m0 = r0 * (1 + ZEQ)
    lU = math.log(U)
    def Vs(p, A):
        g, d = shape(p, 1.3)
        q = M.w.a * math.sin(math.pi * p / 40)**2
        z = -lU - q
        e = -M.w.Ve * math.exp(z) if z < 690 else -1e300
        return A * g + e, A * d - e * M.w.a * math.pi / 40 * math.sin(math.pi * p / 20)
    def run(A, stop=None):
        def rhs(N, y):
            V, V1 = Vs(y[0], A)
            x = invert(max(y[1]**2 / 2 + V + r0 * math.exp(-4 * N) + m0 * math.exp(-3 * N), 1e-300), s, 1.0)
            H = math.sqrt(x / 3)
            return [y[1] / H, -3 * y[1] - V1 / H]
        ev = lambda N, y: (y[1]**2 / 2 + Vs(y[0], A)[0] * 1.1 + r0 * math.exp(-4 * N) + m0 * math.exp(-3 * N)) if Vs(y[0], A)[0] < 0 else 1.0
        ev.terminal = True
        return solve_ivp(rhs, (-15, 0 if stop is None else stop), [o["phi_frozen"], 0.0], method="DOP853", rtol=1e-10, atol=1e-14, events=ev, dense_output=True, max_step=0.1)
    rp = lambda y, A: y[1]**2 / 2 + Vs(y[0], A)[0]
    A = math.exp(brentq(lambda l: rp(run(math.exp(l)).y[:, -1], math.exp(l)) / ODE - 1, *(math.log(ODE / shape(o["phi_frozen"], 1.3)[0]) + d for d in (-1, 1)), xtol=1e-12))
    S = run(A, 60)
    y0 = S.sol(0.0)
    V0 = Vs(y0[0], A)[0]
    o["w0"] = (y0[1]**2 / 2 - V0) / (y0[1]**2 / 2 + V0)
    o["V_DE_over_rho_c"], o["phi_today"] = A * U, float(y0[0])
    N = np.linspace(-9, S.t[-1], 40001)
    Y = S.sol(N)
    K, V = Y[1]**2 / 2, np.array([Vs(p, A)[0] for p in Y[0]])
    fl = r0 * np.exp(-4 * N) + m0 * np.exp(-3 * N)
    dN = N[1] - N[0]
    o["N_matter"], o["N_DE"] = float(np.sum((fl > K + V) & (m0 * np.exp(-3 * N) > r0 * np.exp(-4 * N))) * dN), float(np.sum((fl < K + V) & (V > K)) * dN)
    # turnaround with Hdot
    y, N1 = S.y[:, -1], S.t[-1]
    fl = lambda N: (r0 * math.exp(-4 * N), m0 * math.exp(-3 * N))
    rho = lambda y, N: y[1]**2 / 2 + Vs(y[0], A)[0] + sum(fl(N))
    H1 = math.sqrt(invert(rho(y, N1), s, 1.0) / 3)
    def f(t, z):
        p, v, H, N = z
        r, m = fl(N)
        x = invert(max(rho(z, N), 0.0) + 1e-300, s, 1.0)
        return [v, -3 * H * v - Vs(p, A)[1], -0.5 * (v * v + 4 / 3 * r + m) / (1 + 2 * math.exp(-min(x / s, 700))), H]
    e = lambda t, z: z[2] + H1
    e.terminal = True
    T = solve_ivp(f, (0, 1e30), [y[0], y[1], H1, N1], method="DOP853", rtol=1e-11, atol=[1e-12, 1e-12 * abs(y[1]), 1e-13 * H1, 1e-12], events=e, first_step=1e-4 / abs(y[1]))
    z = T.y[:, -1]
    o["turnaround_H_error"] = abs(math.sqrt(invert(rho(z, z[3]), s, 1.0) / 3) / H1 - 1)
    o["N_total_expansion"] = o["N_today"] + float(T.y[3].max())
    # contraction in rho_c units, phi as clock, then the bounce
    P, lv, N = z[0], math.log(z[1]) + lU / 2, z[3]
    Vc = lambda p: tuple(q * U for q in Vs(p, A)) if M.w.a * math.sin(math.pi * p / 40)**2 > 80 else M.w.V(p)[:2]
    rc = lambda p, lv, N: math.exp(2 * lv) / 2 + Vc(p)[0] + U * sum(fl(N))
    def g(p, q):
        v = math.exp(q[0]); r = rc(p, *q)
        x = invert(max(r, 1e-300), s * U, 1.0)
        H = -math.sqrt(max(x * (1 - x), 0) / 3)
        return [-3 * H / v - Vc(p)[1] / v**2, H / v]
    e = lambda p, q: rc(p, *q) - 0.7
    e.terminal = True
    c = solve_ivp(g, (P, P + 30), [lv, N], method="DOP853", rtol=1e-11, atol=1e-13, events=e, max_step=0.05)
    p, q = c.t[-1], c.y[:, -1]
    def h(p, q):
        v = math.exp(q[0])
        return [-3 * q[2] / v - Vc(p)[1] / v**2, q[2] / v, -v / 2 * (1 - 2 * rc(p, q[0], q[1]))]
    e = lambda p, q: q[2]
    e.terminal = True
    b = solve_ivp(h, (p, p + 8), [*q, -math.sqrt(0.7 * 0.3 / 3)], method="DOP853", rtol=1e-11, atol=1e-13, events=e, max_step=0.05)
    o["phase_next"], o["phase_error"] = b.t[-1] % 40, abs(b.t[-1] % 40 - M.w.phase)
    o["dN_total"] = o["N_today"] + b.y[1, -1]
    return o


if __name__ == "__main__":
    A = json.load(open(HERE / "r1_quanta.json"))
    M = Model(C={"phi": A["phi_pair_180"]["charge"], "chi": A["chi_600"]["charge"], "grav": A["grav_900"]["charge"]})
    out = []
    for E, c in ((1.6e16, 1e-7), (2.2e16, 3e-8), (1.332e16, 6.45e-8), (1.332e16, 1.59e-7), (1.858e16, 6.46e-8), (1.858e16, 1.589e-7)):
        o = late(M, M.point(E, c))
        out.append(o)
        print({k: v for k, v in o.items() if k in ("E", "c", "w0", "V_DE_over_rho_c", "phi_today", "N_matter", "N_DE", "phase_next", "phase_error", "dN_total", "turnaround_H_error", "peak", "dNeff")}, flush=True)
        (HERE / "r3_cycle.json").write_text(json.dumps(out, indent=1, default=float))
