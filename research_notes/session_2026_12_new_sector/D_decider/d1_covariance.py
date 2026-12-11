#!/usr/bin/env python3
"""D1: covariance step for candidate B.

(1) Gauge (slicing) test of the qOS/KSWE effective theory: the same polymerised Hamiltonian
    (K_phi -> sin(lam K_phi)/lam, K_x K_phi -> K_x sin(2 lam K_phi)/(2 lam), lam = ell/x) admits the
    static slicing K_x = K_phi = 0, where every polymer function and its first derivatives reduce to
    the classical ones -> exact Schwarzschild; in Painleve-Gullstrand slicing the same theory gives
    qOS f = 1 - 2M/x + 4 ell^2 M^2/x^4. Compare invariants at the same areal radius.
(2) Exteriors of the anomaly-free (covariant) holonomy models, written as
        ds^2 = -A dt^2 + B dr^2 + r^2 dOmega^2
    qOS (non-covariant reference)  A = f_q,            B = 1/f_q
    ABBV 2022 (lambda const)       A = 1-2M/r,         1/B = (1-2M/r)(1 - r0/r), r0 = 2M lam^2/(1+lam^2)
    ZLMY 2024 model 1 (zeta)       A = (1-2M/r) g,     B = 1/A,  g = 1 + zeta^2/r^2 (1-2M/r)
    ZLMY 2024 model 2 (zeta)       A = 1-2M/r,         1/B = (1-2M/r) g
    (metrics recalled from the literature, arXiv not reachable; zeta = ell is forced because the
    minimal surface / inner root g = 0 then sits at the LQC density rho_c for large M.)
    Observables computed directly from A, B (no PPN shortcut): Mercury perihelion, LAGEOS-II
    perigee, Gravity Probe B geodetic precession, Cassini Shapiro gamma_eff, static acceleration
    at the Earth's surface, plus formal PPN gamma, beta for the Sun.
Units: km, G = c = 1.
"""
import json
from pathlib import Path
import mpmath as mp
import sympy as sp

mp.mp.dps = 40
HERE = Path(__file__).resolve().parent
ELL = mp.mpf("2.2016728785467903")          # km
MSUN = mp.mpf("1.476625038050125")          # km
MEARTH = mp.mpf("4.435028e-6")              # km  (GM_E/c^2 = 4.435 mm)
RSUN = mp.mpf("695700")
REARTH = mp.mpf("6371.0")
AU = mp.mpf("1.495978707e8")
C2 = mp.mpf("8.987551787e16")              # m^2/s^2


def models(M, ell=ELL):
    def fq(r):
        return 1 - 2*M/r + 4*ell**2*M**2/r**4
    def g(r):
        return 1 + ell**2/r**2*(1 - 2*M/r)
    out = {
        "Schwarzschild": (lambda r: 1 - 2*M/r, lambda r: 1/(1 - 2*M/r)),
        "qOS": (fq, lambda r: 1/fq(r)),
        "ZLMY1_zeta=ell": (lambda r: (1 - 2*M/r)*g(r), lambda r: 1/((1 - 2*M/r)*g(r))),
        "ZLMY2_zeta=ell": (lambda r: 1 - 2*M/r, lambda r: 1/((1 - 2*M/r)*g(r))),
    }
    for tag, r0 in (("ABBV_r0=ell", ell), ("ABBV_r0=R_b(M)", (2*M*ell**2)**(mp.mpf(1)/3))):
        out[tag] = (lambda r: 1 - 2*M/r, (lambda r0: (lambda r: 1/((1 - 2*M/r)*(1 - r0/r))))(r0))
    return out


def perihelion_shift(A, B, a, e):
    """Advance of periapsis per orbit (rad) for a bound timelike geodesic with r_p, r_a."""
    rp, ra = a*(1 - e), a*(1 + e)
    # E^2/A(r) - 1 - L^2/r^2 = 0 at rp and ra -> linear in (E^2, L^2)
    M_ = mp.matrix([[1/A(rp), -1/rp**2], [1/A(ra), -1/ra**2]])
    E2, L2 = mp.lu_solve(M_, mp.matrix([1, 1]))
    if L2 <= 0:
        return None   # no bound orbit exists
    up, ua = 1/rp, 1/ra
    um, d = (up + ua)/2, (up - ua)/2

    def integrand(chi):
        sc = mp.sin(chi)
        if sc == 0:
            sc = mp.mpf("1e-30")
        u = um + d*mp.cos(chi)
        r = 1/u
        G = (E2/(A(r)*B(r)) - 1/B(r))/L2 - u**2/B(r)
        return 1/mp.sqrt(G/(d*sc)**2)
    phi = 2*mp.quad(integrand, [0, mp.pi/2, mp.pi], method='gauss-legendre')
    return phi - 2*mp.pi


def geodetic_per_orbit(A, B, r):
    h = mp.mpf("1e-6")*r
    Ap = (A(r + h) - A(r - h))/(2*h)
    w = mp.sqrt((A(r) - r*Ap/2)/(A(r)*B(r)))
    return 2*mp.pi*(1 - w)


def shapiro_gamma_eff(A, B, b, M, r1=AU, r2=mp.mpf("1.43e9")):
    """one-way light time from r1 to r2 past closest approach b; gamma_eff from d(Dt)/db
    relative to Schwarzschild, Dt_GR' = -2(1+gamma)M/b."""
    def T(b0, Af, Bf):
        # closest approach r0 with impact parameter b0: b0^2 = r0^2/A(r0)
        r0 = mp.findroot(lambda r: r**2/Af(r) - b0**2, b0)
        def leg(R):
            def f(u):  # r = r0 + u^2
                r = r0 + u**2
                den = 1 - Af(r)*r0**2/(Af(r0)*r**2)
                if den == 0:
                    return mp.mpf(0)
                return mp.sqrt(Bf(r)/Af(r))/mp.sqrt(abs(den))*2*u
            return mp.quad(f, [0, mp.sqrt(10*r0), mp.sqrt(R - r0)])
        return leg(r1) + leg(r2)
    db = b*mp.mpf("1e-4")
    d_mod = (T(b + db, A, B) - T(b - db, A, B))/(2*db)
    As, Bs = (lambda r: 1 - 2*M/r), (lambda r: 1/(1 - 2*M/r))
    d_gr = (T(b + db, As, Bs) - T(b - db, As, Bs))/(2*db)
    # d_mod - d_gr = -2 (gamma_eff - 1) M / b
    return -(d_mod - d_gr)*b/(2*M)


def static_accel(A, B, r):
    h = mp.mpf("1e-6")*r
    Ap = (A(r + h) - A(r - h))/(2*h)
    return -Ap/(2*mp.sqrt(B(r))*A(r))   # 1/km units, times c^2 -> proper acceleration (negative = attractive)


def ppn_formal(name, M, ell=ELL):
    """gamma from 1/r term of B, beta-gamma from 1/r^2 term of A (areal-coordinate standard form)."""
    r, m, l = sp.symbols("r M ell", positive=True)
    u = sp.symbols("u", positive=True)
    gg = 1 + l**2*u**2*(1 - 2*m*u)
    if name == "qOS":
        A_ = 1 - 2*m*u + 4*l**2*m**2*u**4; B_ = 1/A_
    elif name == "ZLMY1_zeta=ell":
        A_ = (1 - 2*m*u)*gg; B_ = 1/A_
    elif name == "ZLMY2_zeta=ell":
        A_ = 1 - 2*m*u; B_ = 1/((1 - 2*m*u)*gg)
    elif name.startswith("ABBV"):
        r0 = sp.Symbol("r0", positive=True)
        A_ = 1 - 2*m*u; B_ = 1/((1 - 2*m*u)*(1 - r0*u))
    else:
        A_ = 1 - 2*m*u; B_ = 1/A_
    sA = sp.series(A_, u, 0, 3).removeO()
    sB = sp.series(B_, u, 0, 2).removeO()
    gam = sp.simplify(sB.coeff(u, 1)/(2*m))
    beta = sp.simplify(gam + sA.coeff(u, 2)/(2*m**2))
    subs = {m: float(M), l: float(ell)}
    if name.startswith("ABBV"):
        r0v = float(ell) if "r0=ell" in name else float((2*M*ell**2)**(mp.mpf(1)/3))
        subs[sp.Symbol("r0", positive=True)] = r0v
    return {"gamma_symbolic": str(gam), "beta_symbolic": str(beta),
            "gamma_minus_1_Sun": float(gam.subs(subs) - 1), "beta_minus_1_Sun": float(beta.subs(subs) - 1)}


def kretschmann_f(fexpr, r):
    fp, fpp = sp.diff(fexpr, r), sp.diff(fexpr, r, 2)
    return sp.simplify(fpp**2 + 4*fp**2/r**2 + 4*(1 - fexpr)**2/r**4)


def main():
    res = {}
    # ---------------- (1) gauge test ----------------
    r, M, l = sp.symbols("r M ell", positive=True)
    lam, K, Kx = sp.symbols("lam K_phi K_x")
    polys = [sp.sin(lam*K)**2/lam**2, Kx*sp.sin(2*lam*K)/(2*lam)]
    zero_check = []
    for p in polys:
        for var in (K, Kx, lam):
            zero_check.append(sp.simplify(sp.limit(sp.diff(p, var).subs(Kx, 0), K, 0)))
    Ks = kretschmann_f(1 - 2*M/r, r)
    Kq = kretschmann_f(1 - 2*M/r + 4*l**2*M**2/r**4, r)
    gauge = {"polymer_terms_and_first_derivatives_at_K=0": [str(z) for z in zero_check],
             "statement": "static slicing K_x=K_phi=0 solves the polymerised equations with classical lapse -> Schwarzschild; PG slicing of the same Hamiltonian -> qOS. Two different geometries in the same region x > r_+.",
             "Kretschmann_Schw": str(Ks), "Kretschmann_qOS": str(sp.factor(Kq))}
    rows = []
    for Msun in (3, 10, 1e6):
        Mk = float(Msun*MSUN); Lk = float(ELL)
        for xr in (3.0, 10.0):
            x = xr*Mk
            ks = float(Ks.subs({M: Mk, r: x})); kq = float(Kq.subs({M: Mk, l: Lk, r: x}))
            rows.append({"M_Msun": Msun, "x_over_M": xr, "K_qOS/K_Schw - 1": kq/ks - 1})
    gauge["invariant_mismatch"] = rows
    res["gauge_test_qOS"] = gauge

    # ---------------- (2) covariant exteriors, solar system ----------------
    tests = {}
    mods_sun = models(MSUN)
    mods_earth = models(MEARTH)
    GR = {}
    a_me, e_me = mp.mpf("5.790905e7"), mp.mpf("0.205630")
    a_lg, e_lg = mp.mpf("12162.0"), mp.mpf("0.0137")          # LAGEOS-II
    r_gpb = mp.mpf("7027.4")
    GR["mercury"] = perihelion_shift(*mods_sun["Schwarzschild"], a_me, e_me)
    GR["lageos2"] = perihelion_shift(*mods_earth["Schwarzschild"], a_lg, e_lg)
    GR["gpb"] = geodetic_per_orbit(*mods_earth["Schwarzschild"], r_gpb)
    GR["g_earth"] = static_accel(*mods_earth["Schwarzschild"], REARTH)
    for name in mods_sun:
        if name == "Schwarzschild":
            continue
        As, Bs = mods_sun[name]; Ae, Be = mods_earth[name]
        t = {}
        t["PPN_formal_Sun"] = ppn_formal(name, MSUN)
        pm = perihelion_shift(As, Bs, a_me, e_me)
        t["mercury_perihelion_rel_change"] = None if pm is None else float(pm/GR["mercury"] - 1)
        t["cassini_gamma_eff_minus_1_b=1.6Rsun"] = float(shapiro_gamma_eff(As, Bs, 1.6*RSUN, MSUN))
        pl = perihelion_shift(Ae, Be, a_lg, e_lg)
        t["lageos2_perigee_rel_change"] = "no bound orbit (L^2 < 0)" if pl is None else float(pl/GR["lageos2"] - 1)
        t["gpb_geodetic_rel_change"] = float(geodetic_per_orbit(Ae, Be, r_gpb)/GR["gpb"] - 1)
        ga = static_accel(Ae, Be, REARTH)
        t["earth_surface_accel_m_s2"] = float(ga*C2/1000)
        t["earth_surface_accel_GR_m_s2"] = float(GR["g_earth"]*C2/1000)
        tests[name] = t
    res["solar_system"] = tests
    res["GR_reference"] = {"mercury_rad_per_orbit": float(GR["mercury"]), "lageos2_rad_per_orbit": float(GR["lageos2"]),
                           "gpb_rad_per_orbit": float(GR["gpb"])}
    res["bounds_used"] = {"cassini_gamma": 2.3e-5, "mercury_beta": 8e-5,
                          "mercury_perihelion_relative": "about 1e-4 (planetary ephemerides)",
                          "gpb_geodetic_relative": 2.8e-3, "lageos2_perigee_relative": "about 2e-3 to 2e-2",
                          "earth_surface_g": "|delta g/g| << 1e-8 (gravimetry/free fall)"}
    # ABBV with lambda a free constant: Cassini bound
    lam2_max = 2.3e-5/(1 - 2.3e-5)
    res["ABBV_lambda_free_number"] = {"gamma-1": "lam^2/(1+lam^2)", "Cassini_lam2_max": lam2_max,
                                      "needs_new_number": True}
    # ZLMY bounds on zeta from the tests (zeta^2 scaling)
    z1 = tests["ZLMY1_zeta=ell"]; z2 = tests["ZLMY2_zeta=ell"]
    res["zeta_bounds_km"] = {
        "ZLMY1_Mercury_1e-4": float(ELL*mp.sqrt(1e-4/abs(z1["mercury_perihelion_rel_change"]))),
        "ZLMY2_GPB_2.8e-3": float(ELL*mp.sqrt(2.8e-3/abs(z2["gpb_geodetic_rel_change"]))),
        "ZLMY2_LAGEOS_2e-2": float(ELL*mp.sqrt(2e-2/abs(z2["lageos2_perigee_rel_change"]))),
        "note": "zeta^2 scaling assumed (linear regime); ZLMY1 has no bound Earth orbit at zeta = ell",
    }
    # minimal surface / inner root of g at large M: density there vs rho_c
    rows = []
    for Msun in (3, 10, 1e6):
        Mk = Msun*MSUN
        rT = mp.findroot(lambda x: x**3 + ELL**2*x - 2*Mk*ELL**2, (2*Mk*ELL**2)**(mp.mpf(1)/3))
        rho_ratio = 2*Mk*ELL**2/rT**3   # (3M/(4 pi r^3))/rho_c with rho_c = 3/(8 pi ell^2)
        rows.append({"M_Msun": Msun, "r_T_km": float(rT), "rho(r_T)/rho_c": float(rho_ratio)})
    res["ZLMY_inner_root_density"] = rows
    # M = 0 limit: not flat
    rr = sp.symbols("r", positive=True)
    res["ZLMY1_M0_Kretschmann"] = str(kretschmann_f(1 + l**2/rr**2, rr))
    (HERE/"d1_covariance_results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
