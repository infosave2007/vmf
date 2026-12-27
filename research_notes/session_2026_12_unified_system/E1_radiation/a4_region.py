"""Edges of the region from re-solved cycles, largest box, benchmark. Stage 1: edges by root finding (cached), stage 2: box, stage 3: corners solved directly."""
from multiprocessing import Pool
from scipy.interpolate import CubicSpline
from e1lib import *

G = json.load(open(HERE / "a2_grid.json"))
C, PHASE = G["charges"], json.load(open(HERE / "a1_charges.json"))["phase"]
CAPS = (0.076, 0.17, 0.3)


def numbers(E, c, want_g=False):
    with point(E, c) as put:
        o, ref = solve(E, c, C, put, PHASE)
        if want_g:
            o.update(spectrum(ref, o)[0])
    return o


def root(f, x0, slope, tol=1e-6):
    """Secant for f(x)=0 with a known first slope; x is a logarithm."""
    y0 = f(x0)
    x1 = x0 - y0 / slope
    for _ in range(8):
        y1 = f(x1)
        if abs(y1) < tol:
            return x1
        x0, y0, x1 = x1, y1, x1 - y1 * (x1 - x0) / (y1 - y0)
    raise RuntimeError("root")


def edge(job):
    kind, a, cap = job
    if kind == "cmax":
        x = root(lambda x: math.log(numbers(a, math.exp(x))["T_peak_over_ceiling"]), math.log(8.2e-8 * (EB0 / a)**4), 0.25)
    elif kind == "cmin":
        x = root(lambda x: math.log(numbers(a, math.exp(x))["dNeff_total"] / cap), math.log(3e-8 * 0.32 / cap * (a / EB0)**4), -1.0)
    else:   # smallest E_b with g=1 at coupling a
        x = root(lambda x: math.log(numbers(math.exp(x), a, True)["g"]), math.log(1.34e16), -2.0, 1e-5)
    print(job, math.exp(x), flush=True)
    return {"kind": kind, "at": a, "cap": cap, "value": math.exp(x)}


def box(cmin, cmax, Eg, scale=1.0):
    """Largest s: box [E1, E1 1.5^s] x [c1, c1 3^s]. cmin, cmax: ln c against ln E; Eg: ln E against ln c."""
    best = (0, 0, 0)
    a, b = math.log(1.5), math.log(3)
    for lc in np.linspace(math.log(3e-9), math.log(1e-6), 3000):
        def ok(s):
            e1 = max(float(Eg(lc + q * b * s)) for q in (0, 0.25, 0.5, 0.75, 1))
            e2 = e1 + a * s
            return float(cmin(e2)) + math.log(scale) <= lc and lc + b * s <= float(cmax(e2))
        if not ok(0.0):
            continue
        lo, hi = 0.0, 4.0
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        if lo > best[0]:
            best = (lo, max(float(Eg(lc + q * b * lo)) for q in (0, 0.25, 0.5, 0.75, 1)), lc)
    s, e1, lc = best
    return {"s": s, "E_b_GeV": [math.exp(e1), math.exp(e1 + a * s)], "c_gam_r": [math.exp(lc), math.exp(lc + b * s)], "ratio_E": 1.5**s, "ratio_c": 3**s,
            "centre": [math.exp(e1 + a * s / 2), math.exp(lc + b * s / 2)]}


if __name__ == "__main__":
    Es = [1.0e16, 1.2e16, 1.35e16, 1.5e16, 1.7e16, 1.9e16, 2.1e16, 2.3e16, 2.5e16]
    jobs = [("cmax", E, None) for E in Es] + [("cmin", E, cap) for cap in CAPS for E in Es[1::2]] + [("Eg", c, None) for c in (1e-8, 3e-8, 1e-7, 3e-7, 1e-6)]
    with Pool(2) as p:
        ed = p.map(edge, jobs, 1)
    out = {"edges": ed}
    sp = lambda sel: CubicSpline(*np.log(np.array(sorted((r["at"], r["value"]) for r in ed if sel(r)))).T)  # noqa: E731
    cmax, Eg = sp(lambda r: r["kind"] == "cmax"), sp(lambda r: r["kind"] == "Eg")
    e = lambda f: float(f)  # noqa: E731
    for cap in CAPS:
        cmin = sp(lambda r: r["kind"] == "cmin" and r["cap"] == cap)
        lE = np.linspace(math.log(1.2e16), math.log(2.5e16), 4000)
        open_ = cmin(lE) <= cmax(lE)
        lc = np.linspace(math.log(1e-8), math.log(1e-6), 400)
        # tip of the region: cmin=cmax; foot: g=1
        r = {"tip_E_b": math.exp(brentq(lambda x: float(cmin(x) - cmax(x)), math.log(1.4e16), math.log(3e16))), "box": box(cmin, cmax, Eg),
             "box_if_quanta_charge_-3.0%": box(cmin, cmax, Eg, 0.97), "box_if_quanta_charge_+3.0%": box(cmin, cmax, Eg, 1.03)}
        r["tip_c"] = math.exp(float(cmax(math.log(r["tip_E_b"]))))
        # foot of the region at the g edge
        r["c_range_at_g_edge"] = []
        for f in (cmin, cmax):
            x = brentq(lambda x: float(f(Eg(x))) - x, math.log(3e-9), math.log(2e-6))
            r["c_range_at_g_edge"].append([math.exp(x), math.exp(float(Eg(x)))])
        # largest E ratio with c ratio 3, largest c ratio with E ratio 1.5
        best3, best15 = 0.0, 0.0
        for x in lc:
            e1 = max(float(Eg(x + q * math.log(3))) for q in (0, 0.5, 1))
            g3 = [t for t in lE if t > e1 and cmin(t) <= x and x + math.log(3) <= cmax(t)] if cmin(e1) <= x and x + math.log(3) <= cmax(e1) else []
            best3 = max(best3, math.exp(max(g3) - e1) if g3 else 0)
            e2 = float(Eg(x)) + math.log(1.5)
            best15 = max(best15, math.exp(float(cmax(e2)) - x) if cmin(e2) <= x else 0)
        r["max_E_ratio_at_c_ratio_3"], r["max_c_ratio_at_E_ratio_1.5"] = best3, best15
        out[f"cap_{cap}"] = r
        print(cap, json.dumps(r, indent=1), flush=True)
    b = out["cap_0.076"]["box"]
    corners = [(E, c) for E in b["E_b_GeV"] for c in b["c_gam_r"]] + [tuple(b["centre"])]
    with Pool(2) as p:
        cs = p.starmap(numbers, [(E, c, True) for E, c in corners])
    out["corners_and_centre_solved"] = [{k: o[k] for k in ("E_b_GeV", "c_gam_r", "T_peak_over_ceiling", "dNeff_total", "g", "delta", "N_matter", "N_DE", "Mstar_over_Hb", "phase_error", "V4_ok")} for o in cs]
    for o in out["corners_and_centre_solved"]:
        print(o)
    save("a4_region.json", out)
