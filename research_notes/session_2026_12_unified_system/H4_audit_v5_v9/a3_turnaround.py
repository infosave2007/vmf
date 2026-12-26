"""A3. Curvature against canonical amplitude at the V4 turnaround (V5: zeta grows at most 1.55, V4 gain 29.8).
Two real solutions of the own system from x=10 x_s; random phase = equal weights of both canonical directions (declared basis changed once: the first try used (u, pi), which is not a canonical pair for the metric-coupled field)."""
import json
from pert import *
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
m, phi, _ = settled(X_S); segs, _ = m.cycle(phi)
N_seg, turn, con = segs[2][1], segs[3][1], segs[4][1]
xN = lambda N: m.point("N", N, N_seg.sol(N))["x"]
N_i = brentq(lambda N: math.log(xN(N) / (10 * X_S)), 66, N_seg.t[-1])
b0 = m.point("N", N_i, N_seg.sol(N_i)); Hin = b0["H"]
f6 = lambda H, sol, st: brentq(lambda f: m.point(st, f, sol.sol(f))["H"] / Hin + H, sol.t[0], sol.t[-1])
H_turn_end = m.point("turn", turn.t[-1], turn.y[:, -1])["H"] / Hin
def path():
    return [("N", N_seg, N_i, N_seg.t[-1]), ("turn", turn, turn.t[0], turn.t[-1]), ("contract", con, con.t[0], f6(12, con, "contract"))]
rows = []
for r in (0.1, 0.5, 0.9, 1, 2, 10, 100, 300, 1000):
    k = r * Hin * math.exp(N_i)
    def pt(st, sol, c):
        b = m.point(st, c, sol.sol(c)); K = (k * math.exp(-b["N"]))**2; return b, K
    def full(b, K, u, pi):
        z = (b["v"] * pi + b["V1"] * u) / (2 * K); dp = b["v"] * pi - b["V1"] * u
        return z, -(2 * K * z + 3 * dp) / (2 * K + 3 * b["v"]**2)
    def norm(b, K):
        """canonical pair (u, p), p=2a^3(K+3v^2/2)z/v, rescaled so that a short wave rotates"""
        g = math.exp(3 * b["N"]) * (K + 1.5 * b["v"]**2) / b["v"]; s_ = b["v"] / (2 * math.sqrt(K))
        return math.sqrt(g * s_), math.sqrt(g / s_)
    def obs(b, K, U, W2):
        """zeta and the action-normalised amplitude for scaled (u, pi/W)"""
        W = math.sqrt(W2); u, pi = U[0], U[1] * W
        z, _ = full(b, K, u, pi); c1, c2 = norm(b, K)
        return z - b["H"] * u / b["v"], c1 * u, c2 * z
    b, K = pt(*path()[0][:2], N_i); W0 = Hin                       # constant scale is enough: H changes by 12
    c1, c2 = norm(b, K)
    y = np.array([1 / c1, -b["V1"] / c1 / b["v"] / W0, 0.0, 2 * K / c2 / b["v"] / W0])
    y /= abs(y).max()
    z0 = [obs(b, K, y[:2], W0**2), obs(b, K, y[2:], W0**2)]
    rms = lambda q: math.hypot(q[0][0], q[1][0])
    M = lambda q: np.array([[q[0][1], q[1][1]], [q[0][2], q[1][2]]])
    Minv = np.linalg.inv(M(z0)); best = (1, 1); gains = {}
    for st, sol, c0, c1 in path():
        def f(c, s):
            b, K = pt(st, sol, c); rate = 1 / (b["H"] if st == "N" else b["v"]); out = []
            for j in (0, 2):
                u, pi = s[j], s[j + 1] * W0; _, al = full(b, K, u, pi)
                out += [(pi + b["v"] * al) * rate, (-(K + b["V2"]) * u - 3 * b["H"] * pi - (3 * b["H"] * b["v"] + b["V1"]) * al) * rate / W0]
            return out
        S = solve_ivp(f, (c0, c1), y, method="DOP853", rtol=1e-9, atol=1e-13, dense_output=True); y = S.y[:, -1]
        for c in np.linspace(c0, c1, 1500):
            b, K = pt(st, sol, c); q = S.sol(c); o = [obs(b, K, q[:2], W0**2), obs(b, K, q[2:], W0**2)]
            R = rms(o) / rms(z0)
            if R > best[0]: best = (R, b["H"] / Hin)
            for t in (0.0, -6.0, -12.0):
                if t not in gains and b["H"] / Hin <= t + 0.01: gains[t] = float(np.linalg.svd(M(o) @ Minv)[1][0])
        end = rms(o) / rms(z0)
    rows.append({"k_over_H_in": r, "zeta_exit_over_entry": end, "zeta_max_over_entry": best[0], "H_at_max": best[1], "canonical_gain_at_H0_-6_-12": [gains.get(t) for t in (0.0, -6.0, -12.0)]})
    print(rows[-1], flush=True)
json.dump({"rows": rows, "author": {"zeta_exit": {"0.1": 1.0492, "0.5": 1.4488, "0.9": 1.4518, "1": 1.4084, "2": .5841, "10": .0591, "100": .063, "300": .0503, "1000": .0271}, "zeta_max": 1.5511, "canonical_-6": {"100": 21.5, "300": 28.8, "1000": 29.5}}}, open("a3_turnaround.json", "w"), indent=1)
