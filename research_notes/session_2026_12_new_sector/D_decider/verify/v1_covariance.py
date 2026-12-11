#!/usr/bin/env python3
"""Verifier V1 (independent of d1_covariance.py).

Methods deliberately different from the builder:
  * PPN gamma, beta by transforming to isotropic coordinates (series), not areal-coefficient shortcut.
  * Periapsis advance: (i) quadrature in r with r = a - a e cos(chi) (builder used u = 1/r),
    (ii) epicyclic frequency of the circular orbit (analytic second derivative), as a cross-check.
  * Geodetic precession: explicit Fermi-Walker (parallel) transport of a spin vector along a circular
    geodesic, integrated numerically (builder used a closed formula).
  * Static acceleration at the Earth's surface.
Units km, G = c = 1.
"""
import json
from pathlib import Path
import mpmath as mp
import sympy as sp

mp.mp.dps = 50
HERE = Path(__file__).resolve().parent
ELL = mp.mpf("2.2016728785467903")
MSUN = mp.mpf("1.476625038050125")
MEARTH = mp.mpf("4.435028e-6")
REARTH = mp.mpf("6371.0")
C2 = mp.mpf("8.987551787e16")


def metric(name, M, z=ELL):
    S = lambda r: 1 - 2*M/r
    g = lambda r: 1 + z**2/r**2*S(r)
    if name == "Schw":
        return S, lambda r: 1/S(r)
    if name == "qOS":
        f = lambda r: S(r) + 4*z**2*M**2/r**4
        return f, lambda r: 1/f(r)
    if name == "ZLMY1":
        return (lambda r: S(r)*g(r)), (lambda r: 1/(S(r)*g(r)))
    if name == "ZLMY2":
        return S, (lambda r: 1/(S(r)*g(r)))
    if name.startswith("ABBV"):
        r0 = z if name == "ABBV_r0=ell" else (2*M*z**2)**(mp.mpf(1)/3)
        return S, (lambda r: 1/(S(r)*(1 - r0/r)))
    raise ValueError(name)


def ppn_isotropic():
    """gamma, beta from the isotropic form: r = rho (1 + a1 M/rho + ...) with B dr^2 + r^2 dOmega = psi (drho^2 + rho^2 dOmega)."""
    u, M, z, r0 = sp.symbols("u M zeta r0", positive=True)   # u = 1/r
    out = {}
    forms = {
        "qOS": (1 - 2*M*u + 4*z**2*M**2*u**4, 1/(1 - 2*M*u + 4*z**2*M**2*u**4)),
        "ZLMY1": ((1 - 2*M*u)*(1 + z**2*u**2*(1 - 2*M*u)), 1/((1 - 2*M*u)*(1 + z**2*u**2*(1 - 2*M*u)))),
        "ZLMY2": (1 - 2*M*u, 1/((1 - 2*M*u)*(1 + z**2*u**2*(1 - 2*M*u)))),
        "ABBV": (1 - 2*M*u, 1/((1 - 2*M*u)*(1 - r0*u))),
    }
    w = sp.symbols("w", positive=True)      # w = 1/rho
    for k, (A, B) in forms.items():
        # isotropic: dr/r * sqrt(B) = drho/rho  -> ln rho = int sqrt(B) dr / r ; expand r = rho(1 + c1 w + c2 w^2)
        c1, c2 = sp.symbols("c1 c2")
        r_of = (1/w)*(1 + c1*w + c2*w**2)
        uu = 1/r_of
        drdrho = sp.diff(r_of, w)*(-w**2)         # dr/drho with drho = -dw/w^2
        eq = sp.series(sp.sqrt(B.subs(u, uu))*drdrho*(1/w)/r_of - 1, w, 0, 3).removeO()
        sol = sp.solve([sp.expand(eq).coeff(w, 1), sp.expand(eq).coeff(w, 2)], [c1, c2], dict=True)
        sol = sol[0] if sol else {}
        psi = sp.series(((r_of*w)**2).subs(sol), w, 0, 2).removeO()     # spatial conformal factor
        Aiso = sp.series(A.subs(u, uu).subs(sol), w, 0, 3).removeO()
        gam = sp.simplify(sp.expand(psi).coeff(w, 1)/(2*M))
        beta = sp.simplify(sp.expand(Aiso).coeff(w, 2)/(2*M**2))
        out[k] = {"gamma": str(gam), "beta": str(beta), "A_iso_w1": str(sp.simplify(sp.expand(Aiso).coeff(w, 1)))}
    return out


def periapsis_r(A, B, a, e):
    rp, ra = a*(1 - e), a*(1 + e)
    Mx = mp.matrix([[1/A(rp), -1/rp**2], [1/A(ra), -1/ra**2]])
    E2, L2 = mp.lu_solve(Mx, mp.matrix([1, 1]))
    if L2 <= 0:
        return None
    L = mp.sqrt(L2)

    def integ(chi):
        r = a - a*e*mp.cos(chi)
        drdchi = a*e*mp.sin(chi)
        rad = E2/A(r) - 1 - L2/r**2
        if rad <= 0:
            return mp.mpf(0)
        return mp.sqrt(B(r))*L/r**2/mp.sqrt(rad)*drdchi
    return 2*mp.quad(integ, mp.linspace(0, mp.pi, 9)) - 2*mp.pi


def periapsis_epicyclic(A, B, r0):
    """near-circular: u'' = G'(u)/2 with G(u) = (E^2/A - 1 - L^2 u^2)/(B L^2); omega^2 = -G''(u0)/2."""
    # circular orbit conditions: V = (1 + L^2/r^2) A,  E^2 = V, V'(r0) = 0
    Ap = mp.diff(A, r0)
    if Ap <= 0:
        return None
    L2 = r0**3*Ap/(2*A(r0) - r0*Ap)
    E2 = A(r0)*(1 + L2/r0**2)
    G = lambda u: (E2/A(1/u) - 1 - L2*u**2)/(B(1/u)*L2)
    om2 = -mp.diff(G, 1/r0, 2)/2
    return 2*mp.pi*(1/mp.sqrt(om2) - 1)


def geodetic_transport(A, B, r0, nsteps=4000):
    """Parallel-transport spin along a circular equatorial geodesic for one orbit (phi: 0 -> 2 pi);
    return rotation angle of the spin in the comoving frame relative to (e_r, e_phi) minus 2 pi
    i.e. the precession relative to distant stars per orbit (sign: positive = prograde)."""
    Ap = mp.diff(A, r0)
    if Ap <= 0:
        return None
    Om = mp.sqrt(Ap/(2*r0))                   # dphi/dt for a circular geodesic
    ut = 1/mp.sqrt(A(r0) - r0**2*Om**2)
    uphi = Om*ut
    Bp = mp.diff(B, r0)
    # Christoffels at (r0, theta = pi/2) for -A dt^2 + B dr^2 + r^2 dphi^2 (equatorial)
    G_r_tt = Ap/(2*B(r0)); G_r_pp = -r0/B(r0); G_t_tr = Ap/(2*A(r0)); G_p_rp = 1/r0
    # dS/dtau: S^t' = -G_t_tr u^t S^r ; S^r' = -(G_r_tt u^t S^t + G_r_pp u^phi S^phi) ; S^phi' = -G_p_rp u^phi S^r
    # (dS^r also gets G_r_rr u^r S^r = 0 since u^r = 0)
    Mm = mp.matrix([[0, -G_t_tr*ut, 0], [-G_r_tt*ut, 0, -G_r_pp*uphi], [0, -G_p_rp*uphi, 0]])
    tau_orbit = 2*mp.pi/uphi
    U = mp.expm(Mm*tau_orbit)
    S0 = mp.matrix([0, 1/mp.sqrt(B(r0)), 0])          # unit radial spin at phi = 0
    S1 = U*S0
    S1 = mp.matrix([mp.re(S1[i]) for i in range(3)])
    # comoving-frame components: radial e_r = sqrt(B) S^r ; tangential: boost back from static frame
    v = r0*Om/mp.sqrt(A(r0))                          # orbital speed measured by static observer
    gam = 1/mp.sqrt(1 - v**2)
    Sr = mp.sqrt(B(r0))*S1[0+1]
    Sphi_static = r0*S1[2]
    Sphi_com = Sphi_static/gam
    ang = mp.atan2(Sphi_com, Sr)       # angle of spin relative to e_r after one orbit (frame back at phi=2pi)
    return ang                          # spin initially along e_r: angle = -(geodetic precession) mod 2pi


def static_accel(A, B, r):
    return -mp.diff(A, r)/(2*A(r)*mp.sqrt(B(r)))


def main():
    res = {"ppn_isotropic_symbolic": ppn_isotropic()}
    # numeric gamma-1, beta-1 for the Sun
    num = {}
    for k, gstr in (("ABBV_r0=ell", ELL), ("ABBV_r0=R_b", (2*MSUN*ELL**2)**(mp.mpf(1)/3))):
        num[k] = {"gamma-1": float(gstr/(2*MSUN)), "beta-1": float(gstr/(2*MSUN))}
    num["ZLMY1"] = {"gamma-1": 0.0, "beta-1": float(ELL**2/(2*MSUN**2))}
    res["ppn_numeric_Sun"] = num
    a_me, e_me = mp.mpf("5.790905e7"), mp.mpf("0.205630")
    a_lg, e_lg = mp.mpf("12162.0"), mp.mpf("0.0137")
    r_gpb = mp.mpf("7027.4")
    ref = {
        "merc": periapsis_r(*metric("Schw", MSUN), a_me, e_me),
        "lag": periapsis_r(*metric("Schw", MEARTH), a_lg, e_lg),
        "lag_epi": periapsis_epicyclic(*metric("Schw", MEARTH), a_lg),
        "gpb": geodetic_transport(*metric("Schw", MEARTH), r_gpb),
        "g": static_accel(*metric("Schw", MEARTH), REARTH),
    }
    res["GR_reference"] = {k: float(v) for k, v in ref.items()}
    rows = {}
    for name in ("qOS", "ZLMY1", "ZLMY2", "ABBV_r0=ell", "ABBV_r0=R_b"):
        As, Bs = metric(name, MSUN); Ae, Be = metric(name, MEARTH)
        row = {}
        pm = periapsis_r(As, Bs, a_me, e_me)
        row["mercury_rel"] = None if pm is None else float(pm/ref["merc"] - 1)
        pl = periapsis_r(Ae, Be, a_lg, e_lg)
        row["lageos2_rel_quadrature"] = "no bound orbit" if pl is None else float(pl/ref["lag"] - 1)
        try:
            pe = periapsis_epicyclic(Ae, Be, a_lg)
            row["lageos2_rel_epicyclic_circular"] = "no circular orbit" if pe is None else float(pe/ref["lag_epi"] - 1)
        except Exception as ex:   # noqa
            row["lageos2_rel_epicyclic_circular"] = str(ex)
        gp = geodetic_transport(Ae, Be, r_gpb)
        row["gpb_geodetic_rel"] = "no circular orbit (repulsive)" if gp is None else float(gp/ref["gpb"] - 1)
        row["g_earth_m_s2"] = float(static_accel(Ae, Be, REARTH)*C2/1000)
        rows[name] = row
    res["tests"] = rows
    # GP-B geodetic GR value in mas/yr as sanity: precession per orbit * orbits per year
    Tor = 2*mp.pi*mp.sqrt(r_gpb**3/MEARTH)/mp.mpf("299792.458")     # s
    res["GPB_GR_mas_per_yr"] = float(abs(ref["gpb"])*(365.25*86400/Tor)*206264806.2)
    # qOS invariant (Kretschmann) check
    r, M, l = sp.symbols("r M ell", positive=True)
    f = 1 - 2*M/r + 4*l**2*M**2/r**4
    K = sp.factor(sp.simplify(sp.diff(f, r, 2)**2 + 4*sp.diff(f, r)**2/r**2 + 4*(1 - f)**2/r**4))
    res["K_qOS"] = str(K)
    ratio = sp.lambdify((M, l, r), K/(48*M**2/r**6) - 1)
    res["K_ratio_minus1_at_3M"] = {str(m): ratio(m*1.476625, 2.20167, 3*m*1.476625) for m in (3, 10, 1e6)}
    (HERE/"v1_results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
