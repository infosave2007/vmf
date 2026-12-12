#!/usr/bin/env python3
"""N2: independent recomputation of the spin-limit curve for the Kerr-Hayward metric
(Kerr in Boyer-Lindquist form with M -> m(r) = M r^3/(r^3 + 2 M ell^2)), ell = 2.2017 km.
Own code (closed-form metric derivatives, mpmath root finding); no repo code imported.
Units G = c = M = 1; L = ell / (G M / c^2).

Three definitions are tabulated:
 (i)   a_hor(M): horizon-existence threshold, a_hor^2 = max_r (2 r m(r) - r^2);
 (ii)  a_Kerr_eq_eta: Kerr spin with the same efficiency eta = 1 - E_ISCO as KH at a -> a_hor;
 (iii) a_Kerr_eq_r:  Kerr spin with the same Boyer-Lindquist r_ISCO/M as KH at a -> a_hor.
Also: the T2 pass criterion rerun for ell = 0 (GR) and the smallest ell giving one FAIL;
      eta of horizonless configurations a > a_hor (informational).
"""
import json, sys
from pathlib import Path
import mpmath as mp

mp.mp.dps = 30
OUT = Path(__file__).resolve().parent / "n2_kh_spin.json"
ELL_KM = mp.mpf("2.2016728785467903")
GM_KM = mp.mpf("1.476625038")

# ---------- metric pieces (M = 1) ----------
def m_of(r, L):      return r**3/(r**3 + 2*L*L)
def dm_of(r, L):     return 6*L*L*r**2/(r**3 + 2*L*L)**2

def metric(r, a, L):
    m, dm = m_of(r, L), dm_of(r, L)
    mu, dmu = m/r, (dm*r - m)/r**2          # mu = m/r
    gtt, gtp, gpp = -(1 - 2*mu), -2*a*mu, r*r + a*a + 2*a*a*mu
    dgtt, dgtp, dgpp = 2*dmu, -2*a*dmu, 2*r + 2*a*a*dmu
    return gtt, gtp, gpp, dgtt, dgtp, dgpp

def energy(r, a, L):
    """E of the prograde (Omega > 0 branch, corotating for a > 0) circular equatorial orbit; None if no orbit."""
    gtt, gtp, gpp, dgtt, dgtp, dgpp = metric(r, a, L)
    disc = dgtp*dgtp - dgtt*dgpp
    if disc < 0: return None
    Om = (-dgtp + mp.sqrt(disc))/dgpp
    N = -(gtt + 2*gtp*Om + gpp*Om*Om)
    if N <= 0: return None
    return -(gtt + gtp*Om)/mp.sqrt(N)

def a_hor(L):
    """sqrt(max_r(2 r m - r^2)); returns (a_hor, r_at_max). a_hor = None if max < 0 (no horizon even at a = 0)."""
    f = lambda r: 2*r*m_of(r, L) - r*r
    df = lambda r: mp.diff(f, r)
    # coarse scan
    best, rb = None, None
    for i in range(1, 4001):
        r = mp.mpf(i)/1000
        v = f(r)
        if best is None or v > best: best, rb = v, r
    lo, hi = max(rb - mp.mpf("0.002"), mp.mpf("1e-6")), rb + mp.mpf("0.002")
    try:
        rs = mp.findroot(df, (lo, hi), solver="anderson")
        if lo <= rs <= hi and f(rs) >= best: best, rb = f(rs), rs
    except Exception:
        pass
    if best < 0: return None, rb
    return mp.sqrt(best), rb

def outer_horizon(a, L):
    D = lambda r: r*r - 2*r*m_of(r, L) + a*a
    prev = D(mp.mpf(4))
    r = mp.mpf(4)
    step = mp.mpf("0.001")
    while r > step:
        r2 = r - step
        v = D(r2)
        if prev > 0 and v <= 0:
            return mp.findroot(D, (r2, r), solver="anderson")
        prev, r = v, r2
    return None

def dE_num(r, a, L):
    h = r*mp.mpf("1e-12")
    e1, e2 = energy(r + h, a, L), energy(r - h, a, L)
    if e1 is None or e2 is None: return None
    return (e1 - e2)/(2*h)

def isco(a, L, r_in=None, want_status=False):
    """Outermost zero of dE/dr scanning inward from r = 12 (retrograde handled by a < 0).
    Returns (r_isco, E_isco, eta). r_in: inner limit of the scan (horizon, or 1e-3 if horizonless).
    With want_status: returns (status, r, E, eta); status in {"isco", "orbits_cease", "stable_to_inner_limit"}."""
    if r_in is None:
        rh = outer_horizon(a, L)
        r_in = rh if rh is not None else mp.mpf("1e-3")
    n = 900
    xs = [r_in + (mp.mpf(12) - r_in)*mp.mpf(10)**(-mp.mpf(6)*i/n) for i in range(n + 1)]
    prev_r, prev_v, last = None, None, None
    for r in xs:
        v = dE_num(r, a, L)
        if v is None:
            # circular (timelike) orbits cease here; the disc edge is the last valid radius
            if want_status and last is not None: return ("orbits_cease",) + last
            return None
        if prev_v is not None and prev_v > 0 and v <= 0:
            lo, hi = r, prev_r
            for _ in range(90):
                mid = (lo + hi)/2
                vm = dE_num(mid, a, L)
                if vm is None or vm <= 0: lo = mid
                else: hi = mid
            rs = (lo + hi)/2
            Es = energy(rs, a, L)
            return (("isco", rs, Es, 1 - Es) if want_status else (rs, Es, 1 - Es))
        E = energy(r, a, L)
        last = (r, E, 1 - E)
        prev_r, prev_v = r, v
    if want_status: return ("stable_to_inner_limit",) + last
    return None

# ---------- Kerr closed forms ----------
def kerr_risco(a):
    a = mp.mpf(a)
    z1 = 1 + mp.cbrt(1 - a*a)*(mp.cbrt(1 + a) + mp.cbrt(1 - a))
    z2 = mp.sqrt(3*a*a + z1*z1)
    s = 1 if a >= 0 else -1
    return 3 + z2 - s*mp.sqrt((3 - z1)*(3 + z1 + 2*z2))
def kerr_eta(a): return 1 - mp.sqrt(1 - 2/(3*kerr_risco(a)))
def kerr_spin_from_eta(eta):
    if eta >= kerr_eta(1): return mp.mpf(1)
    return mp.findroot(lambda a: kerr_eta(a) - eta, (mp.mpf(-1), mp.mpf(1)), solver="bisect", tol=1e-20)
def kerr_spin_from_r(r):
    if r <= 1: return mp.mpf(1)
    return mp.findroot(lambda a: kerr_risco(a) - r, (mp.mpf(-1), mp.mpf(1)), solver="bisect", tol=1e-20)

def L_of(M_sun, ell_km=ELL_KM): return ell_km/(GM_KM*mp.mpf(M_sun))

def limit_point(M_sun, ell_km=ELL_KM, eps=mp.mpf("1e-10")):
    L = L_of(M_sun, ell_km)
    ah, rdeg = a_hor(L)
    if ah is None: return None
    res = isco(ah*(1 - eps), L)
    if res is None: return {"a_hor": ah, "r_deg": rdeg}
    r, E, eta = res
    return {"a_hor": ah, "r_deg": rdeg, "r_isco": r, "eta": eta,
            "a_Kerr_eq_eta": kerr_spin_from_eta(eta), "a_Kerr_eq_r": kerr_spin_from_r(r)}

f = lambda x: None if x is None else float(x)
out = {"inputs": {"ell_km": float(ELL_KM), "GM_sun_km": float(GM_KM), "mp_dps": mp.mp.dps}}

# ---------- validation: ell = 0 against BPT ----------
val = []
for a in ["-0.9", "0", "0.5", "0.9", "0.99", "0.998"]:
    r, E, eta = isco(mp.mpf(a), mp.mpf(0))
    val.append({"a": float(a), "rel_err_r": float(abs(r/kerr_risco(a) - 1)), "rel_err_E": float(abs(E/mp.sqrt(1 - 2/(3*kerr_risco(a))) - 1))})
out["validation_ell0_vs_BPT"] = val
print("validation max rel err r:", max(v["rel_err_r"] for v in val), "E:", max(v["rel_err_E"] for v in val))

# ---------- M_crit ----------
mcrit = 3*mp.sqrt(3)/4*ELL_KM/GM_KM
out["M_crit_Msun_static"] = float(mcrit)
print("M_crit =", mcrit)

# ---------- curve ----------
quoted = {2: 0.303, 3: 0.780, 5: 0.948, 6: 0.973, 10: 0.998}
curve = []
print("\n  M   a_hor     r_isco   eta      aK(eta)   aK(r)")
for M in [2, 2.5, 3, 4, 5, 5.4, 6, 7, 8, 10, 12.4, 15, 21.2, 30, 62]:
    p = limit_point(M)
    row = {"M_sun": M, **{k: f(v) for k, v in p.items()}}
    if M in quoted:
        row["quoted_in_claim"] = quoted[M]
        row["diff_vs_a_hor"] = row["a_hor"] - quoted[M]
        row["diff_vs_aK_eta"] = row["a_Kerr_eq_eta"] - quoted[M]
        row["diff_vs_aK_r"] = row["a_Kerr_eq_r"] - quoted[M]
    curve.append(row)
    print(f"{M:5} {row['a_hor']:.6f} {row['r_isco']:.5f} {row['eta']:.5f} {row['a_Kerr_eq_eta']:.6f} {row['a_Kerr_eq_r']:.6f}", row.get("quoted_in_claim", ""))
out["curve_ell_NVG"] = curve

# ---------- horizonless configurations a > a_hor (informational) ----------
print("\nhorizonless: M, a/a_hor, r_ms, eta, Kerr-eq spin by eta")
hl = []
for M in [3, 5, 10]:
    L = L_of(M)
    ah, _ = a_hor(L)
    for fac in ["1.0001", "1.001", "1.01", "1.05", "1.2", "1.5"]:
        a = ah*mp.mpf(fac)
        st, r, E, eta = isco(a, L, r_in=mp.mpf("1e-3"), want_status=True)
        ak = kerr_spin_from_eta(eta) if eta < kerr_eta(1) else None
        hl.append({"M_sun": M, "a_over_a_hor": float(fac), "a": f(a), "status": st, "r_edge": f(r), "E_edge": f(E), "eta_edge": f(eta),
                   "a_Kerr_eq_eta": f(ak), "eta_exceeds_extreme_Kerr_0p4226": bool(eta > kerr_eta(1))})
        print(M, fac, st, f(r), f(eta), f(ak))
out["horizonless_above_threshold"] = hl

# ---------- 9-source criterion (T2 declared.json), ell = 0 and ell scan ----------
objects = [
    ("Cyg X-1", [(21.2, 2.2, 2.2)], 0.9985, 1.0),
    ("GRS 1915+105", [(12.4, 1.8, 2.0)], 0.98, 1.0),
    ("GRO J1655-40", [(6.30, 0.27, 0.27), (5.4, 0.3, 0.3)], 0.65, 0.75),
    ("LMC X-1", [(10.91, 1.41, 1.41)], 0.85, 0.97),
    ("M33 X-7", [(15.65, 1.45, 1.45), (11.4, 1.7, 3.3)], 0.79, 0.89),
    ("4U 1543-47", [(9.4, 1.0, 1.0)], 0.70, 0.90),
    ("LMC X-3", [(6.98, 0.56, 0.56)], 0.09, 0.38),
    ("XTE J1550-564", [(9.10, 0.61, 0.61)], 0.06, 0.54),
    ("A0620-00", [(6.61, 0.25, 0.25), (5.86, 0.24, 0.24)], -0.07, 0.31),
]
def reach(M, ell_km):
    """KH-reachable (r_min, r_max, eta_min, eta_max) for |a| <= a_hor(M)."""
    L = L_of(M, ell_km) if ell_km > 0 else mp.mpf(0)
    if ell_km > 0:
        ah, _ = a_hor(L)
        if ah is None: return None
    else:
        ah = mp.mpf(1)
    eps = mp.mpf("1e-10")
    pro = isco(ah*(1 - eps), L); ret = isco(-ah*(1 - eps), L)
    if pro is None or ret is None: return None
    return pro[0], ret[0], ret[2], pro[2]
def passes(obj, ell_km, mass_mode="exists"):
    name, masses, alo, ahi = obj
    r_obs = (kerr_risco(ahi), kerr_risco(alo)); e_obs = (kerr_eta(alo), kerr_eta(ahi))
    ok_all = True
    for (Mc, dm, dp) in masses:
        ok = False
        for M in ([Mc - dm, Mc, Mc + dp]):   # monotone in M (checked by the T2 verifier); 3 points suffice
            rc = reach(M, ell_km)
            if rc is None: continue
            pr = (rc[0] <= r_obs[1]) and (rc[1] >= r_obs[0])
            pe = (rc[2] <= e_obs[1]) and (rc[3] >= e_obs[0])
            if pr and pe: ok = True
        ok_all = ok_all and ok
    return ok_all
census = {}
for label, ell in [("GR_ell0", mp.mpf(0)), ("ell_NVG", ELL_KM), ("ell_B_1p128", mp.mpf("1.128"))]:
    r = {o[0]: bool(passes(o, ell)) for o in objects}
    census[label] = {"n_pass": sum(r.values()), "n": len(r), "detail": r}
    print("\n", label, census[label]["n_pass"], "/", len(r))
out["nine_sources"] = census

# smallest ell with one FAIL: per object bisection on ell
print("\nell_fail per object (km), ratio to ell_NVG")
fails = {}
for o in objects:
    lo, hi = ELL_KM, ELL_KM*40
    if passes(o, hi):
        fails[o[0]] = {"ell_fail_km": None, "note": "still passes at 40 ell_NVG"}; print(o[0], "passes up to 40x"); continue
    for _ in range(34):
        mid = mp.sqrt(lo*hi)
        if passes(o, mid): lo = mid
        else: hi = mid
    fails[o[0]] = {"ell_fail_km": float(hi), "ratio_to_ell_NVG": float(hi/ELL_KM), "M_crit_at_ell_fail_Msun": float(3*mp.sqrt(3)/4*hi/GM_KM)}
    print(f"{o[0]:15s} {float(hi):8.4f} km  x{float(hi/ELL_KM):6.3f}")
out["ell_fail_per_object"] = fails
vals = [v["ell_fail_km"] for v in fails.values() if v["ell_fail_km"]]
out["smallest_ell_with_one_FAIL_km"] = min(vals) if vals else None
print("smallest ell with one FAIL:", out["smallest_ell_with_one_FAIL_km"])

# ---------- which sources sit in 2-6 Msun, and margin to the curve ----------
light = []
for name, masses, alo, ahi in objects:
    for (Mc, dm, dp) in masses:
        if Mc - dm < 6.0:
            p = limit_point(Mc)
            light.append({"name": name, "M_sun": Mc, "M_lo": Mc - dm, "M_hi": Mc + dp, "kerr_spin_interval": [alo, ahi],
                          "a_hor": f(p["a_hor"]), "aK_eta_limit": f(p["a_Kerr_eq_eta"]), "aK_r_limit": f(p["a_Kerr_eq_r"]),
                          "margin_limit_minus_upper_spin": f(p["a_Kerr_eq_eta"]) - ahi})
out["sources_below_6Msun"] = light
print("\nlight sources:", json.dumps(light, indent=1))
OUT.write_text(json.dumps(out, indent=1))
