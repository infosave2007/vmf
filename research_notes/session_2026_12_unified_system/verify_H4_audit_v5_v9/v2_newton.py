"""A2: linear cuscuton in the Newtonian gauge (builder and CLASS: synchronous; author V6: constant-Psi slices).

div n = 3H(Psi) gives -3(Phi'+H Phi)+K pi = 3 Hdot pi, momentum: Phi'+H Phi = (1/2)[Q_m+P_c pi], so
pi = (3/2) Q_m/(K+(3/2)P_m): positive denominator, no free initial datum. Clock ln a, units H0=1, 8piG=1 (rho=3 Omega).
Background: own (ds as in vb.py is not needed: H never vanishes here). Dust + perfect-fluid radiation + scalar.
"""
import json, math, sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
OR = 4.18e-5
def shape(f, cde):
    A = cde * 40 / (2 * math.pi); w = 2 * math.pi / 40; c = (1, .45, .18, .05)
    g = sum(q * math.sin((i + 1) * w * f) for i, q in enumerate(c)); g1 = sum((i + 1) * w * q * math.cos((i + 1) * w * f) for i, q in enumerate(c))
    g2 = -sum(((i + 1) * w)**2 * q * math.sin((i + 1) * w * f) for i, q in enumerate(c)); e = math.exp(A * g)
    return e, A * g1 * e, ((A * g1)**2 + A * g2) * e
class Late:
    def __init__(s, om, h, cde, xs, d0, or_h2):
        s.om, s.r, s.cde, s.xs, s.d0 = om, or_h2 / h**2, cde, xs, d0
        g = lambda lv: s.bg(lv).y[:, -1]
        f = lambda lv: s.x_of(s.om + s.r + (lambda y: y[1]**2 / 6 + math.exp(lv) * shape(y[0], cde)[0])(g(lv))) - 1
        c = math.log((1 - om + 2 * d0 * xs) / shape(23.646, cde)[0]); s.lv = brentq(f, c - 2, c + 1, xtol=1e-11); s.sol = s.bg(s.lv).sol
    def x_of(s, rho):
        lo, hi = 0, rho
        x = rho / (1 + 2 * s.d0) if rho < 50 * s.xs else rho
        for _ in range(80):
            e = math.exp(-min(x / s.xs, 700)); d = (x + 2 * s.d0 * s.xs * (1 - e) - rho) / (1 + 2 * s.d0 * e); x = max(x - d, 1e-12)
            if abs(d) < 1e-14 * x: break
        return x
    def at(s, n, y, lv):
        """y=(phi, phidot); returns dict, rho in units 3H0^2"""
        V, V1, V2 = (3 * math.exp(lv) * q for q in shape(y[0], s.cde)); rm, rr = 3 * s.om * math.exp(-3 * n), 3 * s.r * math.exp(-4 * n)
        x = s.x_of((y[1]**2 / 2 + V + rm + rr) / 3); H = math.sqrt(x); P = y[1]**2 + rm + 4 * rr / 3
        return dict(V1=V1, V2=V2, rm=rm, rr=rr, H=H, P=P, v=y[1], Hd=-.5 * P / (1 + 2 * s.d0 * math.exp(-min(x / s.xs, 700))), rhode=3 * x - rm - rr)
    def bg(s, lv):
        def f(n, y):
            b = s.at(n, y, lv); return [y[1] / b["H"], -3 * y[1] - b["V1"] / b["H"]]
        return solve_ivp(f, (-14, 0), [23.646, 0], method="DOP853", rtol=1e-10, atol=1e-13, dense_output=True)
def modes(L, k, cusc=True, u0=0.0):
    def f(n, Y):
        b = L.at(n, L.sol(n), L.lv); H = b["H"]; K = k * k * math.exp(-2 * n); Ph, u, ud, dr, Vr, dm, Vm = Y
        Qm = b["v"] * u + 4 * b["rr"] / 3 * Vr + b["rm"] * Vm; Pm = b["P"]
        Pc = -(2 * b["Hd"] + Pm)                      # (rho+p)_c = -2Hdot-P_m
        pi = 1.5 * Qm / (K + 1.5 * Pm) if cusc else 0.0
        Pd = -H * Ph + .5 * (Qm + Pc * pi)
        udd = -3 * H * ud - (K + b["V2"]) * u + 4 * b["v"] * Pd - 2 * b["V1"] * Ph
        return [q / H for q in (Pd, ud, udd, -4 / 3 * K * Vr + 4 * Pd, H * Vr + dr / 4 + Ph, -K * Vm + 3 * Pd, Ph)]
    n0 = {1.0: -9.0, 3.0: -10.0}.get(k, -11.5 if k < 100 else -13.0)       # superhorizon start; later start keeps the 00 cancellation accurate
    b = L.at(n0, L.sol(n0), L.lv); V = 2 * b["H"] / b["P"]; D = -(2 * k * k * math.exp(-2 * n0) + 6 * b["H"]**2) / b["P"]   # adiabatic, obeys 00 and 0i
    return solve_ivp(f, (n0, 0), [1, u0, 0, 4 * D / 3, V, D, V], method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
if __name__ == "__main__":
    c = json.load(open("/home/user/infosave2007/cuscuton-cycles/verification/data/v9_class_posteriors.json"))["class_check"]; p = c["parameters"]
    L = Late(p["omega_m"], p["h"], p["c_de"], p["x_s_over_x0"], 1.0, 4.183e-5); n3 = -math.log(4); rows = []
    for r in c["rows"]:
        k = r["k_over_k0"]; o = modes(L, k); g = []
        for n in (n3, 0.0):
            Y = o.sol(n); b = L.at(n, L.sol(n), L.lv); g.append((Y[5] + 3 * b["H"] * Y[6], Y[0], b["Hd"] / b["H"]**2, k * k * math.exp(-2 * n)))
        Y = o.sol(0.0); b = L.at(0, L.sol(0), L.lv)
        # check: Poisson constraint -K Phi = (1/2)(d rho + 3H Q) is not imposed, only monitored
        Qm = b["v"] * Y[1] + 4 * b["rr"] / 3 * Y[4] + b["rm"] * Y[6]; Pc = -(2 * b["Hd"] + b["P"]); pi = 1.5 * Qm / (k * k + 1.5 * b["P"])
        dphi = b["v"] * (Y[2] - b["v"] * Y[0]) + b["V1"] * Y[1]
        drc = -3 * b["H"] * Pc * pi; res = (-k * k * Y[0] - .5 * (dphi + b["rr"] * Y[3] + b["rm"] * Y[5] + drc + 3 * b["H"] * (Qm + Pc * pi))) / (k * k * Y[0])
        rows.append({"k_over_k0": k, "growth": g[1][0] / g[0][0], "class_growth": r["growth"], "potential": g[1][1] / g[0][1], "class_potential": r["potential_ratio"], "unused_00_residual": res,
                     "drho_c_over_drho_m_today": drc / (b["rm"] * Y[5]), "Pc_over_rho_m": Pc / b["rm"]}); print(rows[-1])
    json.dump({"rows": rows}, open("v2_newton.json", "w"), indent=1)
    # small scales against constant G on the same background; control: density contrast of the cuscuton against k
    def g2(n, y):
        b = L.at(n, L.sol(n), L.lv); return [y[1], -(2 + b["Hd"] / b["H"]**2) * y[1] + .5 * b["rm"] / b["H"]**2 * y[0]]
    s = solve_ivp(g2, (-6.0, 0), [1, 1], method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True); GG = s.sol(0.)[0] / s.sol(n3)[0]
    o = modes(L, 200.0); G = [o.sol(n)[5] + 3 * L.at(n, L.sol(n), L.lv)["H"] * o.sol(n)[6] for n in (n3, 0.)]
    e = {"constant_G": float(GG), "k30": rows[-1]["growth"], "k200": float(G[1] / G[0]), "note": "Newtonian gauge: drho_c/drho_m falls as k^-4 (in the synchronous gauge as k^-2)"}
    print(e); json.dump({"rows": rows, "small_scales": e}, open("v2_newton.json", "w"), indent=1)
