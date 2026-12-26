"""A4 gravitons (non-oscillating amplitude-phase form) and A6 chi spectrum (direct oscillating first-order pair Q=z chi, P=z chi').

The builder used the opposite choice of methods. Background from vb.py. Scan of the trough steepness alpha at exponent p=1.
"""
import json, warnings
from vb import *
from scipy.optimize import brentq
warnings.filterwarnings("ignore")

class Line:
    """contraction of one cycle, its bounce, and the kination of the next; a=1 at the bounce"""
    def __init__(s, c):
        s.c = c; s.fb, h = settle(c); o = c.run(s.fb); s.dN = float(h[-1][1]); s.Ne = o[-1][1].y[4, -1]; s.out = o
        T = o[-1][1].t[-1]; s.pc = []
        for i, sh in ((2, 0), (3, 0), (4, 0), (0, T), (1, T)):
            seg, q = o[i]; s.pc.append((seg, q, sh, s.Ne if sh == 0 else 0.0, q.t[0] + sh, q.t[-1] + sh))
    def b(s, i, t):
        seg, q, sh, N, _, _ = s.pc[i]; b = s.c.state(q.sol(t - sh), seg); b["N"] -= N; return b
    def reheat(s):
        """T at Omega_r=1/2 and a^4 rho_r after reheating"""
        y, b = find(s.c, s.out, lambda b: b["N"] - 30); ch = math.exp(y[2] + 120)
        y, b = find(s.c, s.out, lambda b: b["rr"] / b["rho"] - .5)
        return (30 * b["rr"] / (math.pi**2 * 106.75))**.25 * 2.2e16, ch

def grav(L, k, d0=100.0, d1=200.0):
    """h=R exp(-i th): L=ln R, w=Ldot, T=thdot; a^3 R^2 T=1/2. Variables scaled with E."""
    size = lambda b: math.exp(b["N"]) * SQ(2 * b["H"]**2 + abs(b["Hd"]))
    st = None
    for i in range(3):
        for t in np.linspace(L.pc[i][4], L.pc[i][5], 1500):
            if size(L.b(i, t)) > k / d0: break
            st = (i, t)
        else: continue
        break
    i0, t0 = st; b = L.b(i0, t0); a = math.exp(b["N"])
    # adiabatic: R=1/(a sqrt(2 om)), om^2=k^2-a''/a, neglecting om'
    y = [-math.log(a) - .5 * math.log(2 * k), -b["H"], 1.0 * k / a]
    for i in range(i0, 5):
        lo, hi = (t0 if i == i0 else L.pc[i][4]), L.pc[i][5]
        def f(t, q):
            b = L.b(i, t); e = 1 / b["E"]; K = (k * math.exp(-b["N"]))**2
            return [q[1] * e, (q[2]**2 - K - q[1]**2 - 3 * b["H"] * q[1]) * e, -q[2] * (3 * b["H"] + 2 * q[1]) * e]
        ev = lambda t, q: size(L.b(i, t)) - k / d1
        ev.terminal, ev.direction = i >= 3, -1
        if i == 4 and size(L.b(4, lo)) < k / d1: break
        s = solve_ivp(f, (lo, hi), y, method="DOP853", rtol=1e-9, atol=[1e-11, 1e-10 * max(abs(y[1]), y[2]), 1e-10 * y[2]], events=ev)
        y = s.y[:, -1]; tl, il = s.t[-1], i
        if i >= 3 and s.status == 1: break
    b = L.b(il, tl); a = math.exp(b["N"]); R = math.exp(y[0])
    v2 = (a * R)**2; vp2 = a * a * a * a * R * R * ((y[1] + b["H"])**2 + y[2]**2)
    om = SQ(k * k - a * a * (2 * b["H"]**2 + b["Hd"]))
    return (vp2 + om * om * v2) / (2 * om) - .5, abs(2 * a**3 * R * R * y[2] - 1)

def bfac(f, p):
    g = f % PER
    if g <= 24: return 0.0, 0.0
    if g < 31: return None, None
    l = p * 550 * AL[0] / 1100 * math.sin(W * g)**2; l1 = p * 550 * AL[0] / 1100 * W * math.sin(2 * W * g); r = (l / 130)**16
    return -l * (1 + r)**(-1 / 16), -l1 * (1 + r)**(-17 / 16)
AL = [1100.0]

def chi(L, k, p, depth=250.0):
    size = lambda b: math.exp(b["N"]) * (abs(b["H"]) + abs((bfac(b["f"], p)[1] or 0) * b["v"]))
    for i in range(3):
        for t in np.linspace(L.pc[i][4], L.pc[i][5], 2500):
            b = L.b(i, t)
            if bfac(b["f"], p)[0] is None: continue
            if size(b) > k / depth: break
            st = (i, t)
        else: continue
        break
    i0, t0 = st; b = L.b(i0, t0); h = math.exp(b["N"]) * (b["H"] + bfac(b["f"], p)[1] * b["v"]) / k
    y = [1.0, 0.0, -h, -1.0]                                      # Q sqrt(2k), P sqrt(2k)/k : P=(-ik-h)Q
    for i in range(i0, 3):
        def f(t, q):
            b = L.b(i, t); a = math.exp(b["N"]); e = 1 / (b["E"] * a); h = a * (b["H"] + bfac(b["f"], p)[1] * b["v"])
            return [(h * q[0] + k * q[2]) * e, (h * q[1] + k * q[3]) * e, (-h * q[2] - k * q[0]) * e, (-h * q[3] - k * q[1]) * e]
        s = solve_ivp(f, (t0 if i == i0 else L.pc[i][4], L.pc[i][5]), y, method="DOP853", rtol=1e-9, atol=1e-12); y = s.y[:, -1]
    wr = y[1] * y[2] - y[0] * y[3]
    return HB * k * k / (4 * math.pi**2) * (y[0]**2 + y[1]**2), abs(wr - 1)

if __name__ == "__main__":
    out = {}; L = Line(Cyc())
    T, ch = L.reheat(); DN = 8 / 7 * (11 / 4)**(4 / 3) * 106.75 / 2 * (3.91 / 106.75)**(4 / 3)
    lg = np.linspace(-1.6, .75, 48); n = []; wr = []
    for q in lg:
        a = grav(L, 10**q); n.append(a[0]); wr.append(a[1])
    n = np.array(n); sp = HB * 10**(4 * lg) * n / math.pi**2 / ch
    dN = DN * float(np.trapezoid(sp, lg)) * math.log(10)
    out["gravitons"] = {"dNeff": dN, "half_grid": DN * float(np.trapezoid(sp[::2], lg[::2])) * math.log(10), "T_reh": T, "peak_k": float(10**lg[sp.argmax()]), "wronskian": max(wr),
        "T_min_0.3": T * (dN / .3)**.75, "T_min_ACT": T * (dN / (2.86 + .26 - 3.044))**.75}
    rows = []
    for cr in (3e-10, 1e-9, 3e-9, 1e-8):
        cc = Cyc(cr=cr); o = cc.run(L.fb); l2 = Line.__new__(Line); l2.c, l2.out = cc, o; T2, c2 = l2.reheat()
        rows.append({"c_r": cr, "T_reh": T2, "dNeff": dN * ch / c2, "power_law_from_benchmark": dN * (T / T2)**(4 / 3)})
    out["gravitons"]["scan"] = rows
    out["gravitons"]["K_to_2.2e16"] = [1e10 * (2.2 / 3.2)**4, 1.5e10 * (2.2 / 3.2)**4]
    print(json.dumps(out, indent=1), flush=True)
    pivot = 221.49247659820057 * SQ(XT / 3) * math.exp(62.5865)
    y, b = find(L.c, L.out, lambda b: math.log(b["x"] / XT)); pivot = 221.49247659820057 * SQ(XT / 3) * math.exp(b["N"])
    def ns(L, p):
        a, m, b = (chi(L, pivot * math.exp(q), p) for q in (-1, 0, 1)); return {"n_s": 1 + math.log(b[0] / a[0]) / 2, "P": m[0], "wronskian": max(a[1], m[1], b[1])}
    sc = []
    for p in (.95, .99, 1.0, 1.01067240826303, 1.02):
        sc.append({"p": p, **ns(L, p)}); print(sc[-1], flush=True)
    out["chi_p"] = sc
    sa = []
    for al in (700., 900., 1100., 1300., 1500.):
        AL[0] = al
        try:
            l = Line(Cyc(al=al)); r = {"alpha": al, "dN": l.dN, "phi_b": float(l.fb), **ns(l, 1.0)}
        except Exception as e: r = {"alpha": al, "error": str(e)[:200]}
        sa.append(r); print(r, flush=True)
    AL[0] = 1100.; sv = []
    for Vek in (.15, .35):
        try:
            l = Line(Cyc(Vek=Vek)); r = {"V_ek": Vek, "dN": l.dN, **ns(l, 1.0)}
        except Exception as e: r = {"V_ek": Vek, "error": str(e)[:200]}
        sv.append(r); print(r, flush=True)
    out["alpha_scan_p1"], out["Vek_scan_p1"] = sa, sv
    json.dump(out, open("v46_modes.json", "w"), indent=1)
