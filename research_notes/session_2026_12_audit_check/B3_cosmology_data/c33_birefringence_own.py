#!/usr/bin/env python3
"""Claim 3.3: own computation of |beta_reio / beta_rec|.

beta(z_emit) = (c/2) [phi(z_emit) - phi(0)] / M_Pl  (Paper15 line 129), so
ratio = [phi(z_reio) - phi(0)] / [phi(z_rec) - phi(0)].

Part 1: the repo model (Ricci trigger, V = V0 (1-exp(-u^2))^3, u = phi/f, mass term xi R phi^2/2),
        integrated with my own code (LSODA, dense output), not the repo solver.
Part 2: generic fields that stop rolling before reionisation:
        axion-like EDE V ~ (1-cos theta)^n, n = 2, 3 (test field on a LCDM background),
        and a plain mass term (n=1) via the WKB envelope.
Part 3: late thawing quintessence V = m^2 phi^2 / 2 for several m/H0.
"""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

OG_H2 = 2.4728e-5; NEFF = 3.046; MNU = 0.058678
out = {}

def bg(H0, ombh2, omch2):
    h = H0 / 100
    om = (ombh2 + omch2 + MNU / 93.14) / h**2
    orad = OG_H2 * (1 + 0.2271073 * NEFF) / h**2
    return om, orad, max(1 - om - orad, 1e-4)

# ---------------- Part 1: repo model, own integrator ----------------
def ricci_model(H0, ombh2, omch2, v0_fac, xi=0.70, f=0.25, phi_i_fac=2.62):
    om, orad, ode = bg(H0, ombh2, omch2)
    zeq = om / orad - 1
    v0 = v0_fac * (om * (1 + zeq)**3 + orad * (1 + zeq)**4)
    def rhs(N, y):
        phi, dphi = y
        a = math.exp(N); rm = om * a**-3; rr = orad * a**-4
        u = phi / f; eu = math.exp(-min(u * u, 50.0)); one = 1 - eu
        V = v0 * one**3; dV = v0 * 3 * one**2 * eu * 2 * u / f
        E2 = (rm + rr + ode + V) / max(0.05, 1 - dphi**2 / 6)
        rk = E2 * dphi**2 / 6
        R_H2 = 3 * (rm + 4 * ode) / E2
        dlnH = -1.5 * (rm + 4 / 3 * rr + 2 * rk) / E2
        return [dphi, -(3 + dlnH) * dphi - 3 * dV / E2 - xi * R_H2 * phi]
    s = solve_ivp(rhs, (math.log(1e-6), 0.0), [phi_i_fac * f, 0.0], method="LSODA", rtol=1e-10, atol=1e-13, dense_output=True)
    phi = lambda z: float(s.sol(-math.log1p(z))[0])
    return phi, zeq

def ratio(phi, z_reio=8.0, z_rec=1090.0):
    return (phi(z_reio) - phi(0.0)) / (phi(z_rec) - phi(0.0))

f27e = json.load(open("../../../verification/nvg_frontier27e_dim6_scale_and_s8_triprobe_audit_results.json"))["part_a_dim6_scale"]
specs = {"27D_free_V0": f27e["nvg_ricci_free_v0_ref"], "27E_c6_2pi": f27e["fixed_c6_models"]["c6_2pi_one_loop"]}
p1 = {}
for name, sp in specs.items():
    v0 = sp["extra_model_info"]["v0_fac"]
    phi, zeq = ricci_model(sp["H0"], sp["ombh2"], sp["omch2"], v0)
    row = {"v0_fac": v0, "z_eq": zeq, "phi_z1090": phi(1090), "phi_z8": phi(8), "phi_z0": phi(0),
           "Dphi_rec_MPl": phi(1090) - phi(0), "ratio_zreio8": ratio(phi),
           "c_phi_gamma_for_0.30deg": 2 * math.radians(0.30) / (phi(1090) - phi(0)),
           "ratio_vs_zreio": {f"z={z}": ratio(phi, z) for z in (6, 7, 8, 10, 12, 15, 20)},
           "ratio_vs_zrec": {f"z={z}": ratio(phi, 8.0, z) for z in (900, 1000, 1090, 1200, 1400)},
           "envelope_(a_rec/a_reio)^0.75": (9 / 1091)**0.75,
           "phi_over_phi1090": {f"z={z}": phi(z) / phi(1090) for z in (3000, 2000, 1090, 600, 300, 100, 50, 20, 8, 3, 1, 0)}}
    p1[name] = row
# sensitivity to xi and to the initial field value at fixed c6=2pi background (not refitted)
sp = specs["27E_c6_2pi"]; v0 = sp["extra_model_info"]["v0_fac"]
sens = {}
for xi in (0.3, 0.5, 0.7, 0.9, 1.2, 2.0):
    phi, _ = ricci_model(sp["H0"], sp["ombh2"], sp["omch2"], v0, xi=xi)
    sens[f"xi={xi}"] = {"ratio": ratio(phi), "Dphi_rec": phi(1090) - phi(0)}
for pf in (2.2, 2.62, 3.0):
    phi, _ = ricci_model(sp["H0"], sp["ombh2"], sp["omch2"], v0, phi_i_fac=pf)
    sens[f"phi_i_fac={pf}"] = {"ratio": ratio(phi), "Dphi_rec": phi(1090) - phi(0)}
p1["sensitivity_c6_2pi_background_not_refitted"] = sens
out["part1_repo_model_own_integrator"] = p1

# ---------------- Part 2: generic early fields (test field, LCDM background) ----------------
OM, ORAD = 0.3111, 9.2e-5; ODE = 1 - OM - ORAD
def E2bg(N):
    a = math.exp(N); return OM * a**-3 + ORAD * a**-4 + ODE
def dlnH(N):
    a = math.exp(N); return -1.5 * (OM * a**-3 + 4 / 3 * ORAD * a**-4) / E2bg(N)

def axion_ede(n, mu2, theta_i=2.72):
    """theta'' + (3 + dlnH) theta' + mu2/E^2 dU/dtheta = 0, U = (1-cos theta)^n; mu2 = m^2/H0^2."""
    def rhs(N, y):
        th, d = y
        dU = n * (1 - math.cos(th))**(n - 1) * math.sin(th)
        return [d, -(3 + dlnH(N)) * d - mu2 / E2bg(N) * dU]
    s = solve_ivp(rhs, (math.log(1e-6), 0.0), [theta_i, 0.0], method="LSODA", rtol=1e-10, atol=1e-13, dense_output=True)
    return s

def z_c_of(s, n, mu2):
    """redshift where the field first drops to half of the initial value (proxy of thawing redshift)."""
    Ns = np.linspace(math.log(1e-6), 0.0, 20001); th = s.sol(Ns)[0]
    i = int(np.argmax(th < 0.5 * th[0])); return math.exp(-Ns[i]) - 1

p2 = {}
for n in (3, 2):
    for zc_target in (3500.0, 5000.0, 2000.0):
        f = lambda lm: math.log(z_c_of(axion_ede(n, 10**lm), n, 10**lm) + 1) - math.log(zc_target + 1)
        lm = brentq(f, 6.0, 14.0, xtol=1e-4)
        s = axion_ede(n, 10**lm)
        th = lambda z: float(s.sol(-math.log1p(z))[0])
        # oscillation phase makes single-z values jump; also give the amplitude envelope near each epoch
        def env(zc):
            Ns = np.linspace(-math.log1p(zc * 1.6), -math.log1p(zc / 1.6), 4000)
            return float(np.max(np.abs(s.sol(Ns)[0])))
        p2[f"axion_EDE_n={n}_zhalf={zc_target:g}"] = {
            "log10_m2_over_H0sq": lm, "theta(1090)": th(1090), "theta(8)": th(8), "theta(0)": th(0),
            "ratio_zreio8": (th(8) - th(0)) / (th(1090) - th(0)),
            "envelope_ratio_reio_over_rec": env(8.0) / env(1090.0),
            "analytic_envelope_(9/1091)^(3/(n+1))": (9 / 1091)**(3 / (n + 1))}
p2["mass_term_n=1_WKB_envelope_(9/1091)^1.5"] = (9 / 1091)**1.5
p2["kination_like_phi_dot~a^-3_(9/1091)^1.5"] = (9 / 1091)**1.5
out["part2_generic_early_fields"] = p2

# ---------------- Part 3: late thawing quintessence, V = m^2 phi^2/2 (test field) ----------------
p3 = {}
for m_over_H0 in (0.3, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0):
    mu2 = m_over_H0**2
    def rhs(N, y):
        return [y[1], -(3 + dlnH(N)) * y[1] - mu2 / E2bg(N) * y[0]]
    s = solve_ivp(rhs, (math.log(1e-6), 0.0), [1.0, 0.0], method="LSODA", rtol=1e-10, atol=1e-13, dense_output=True)
    ph = lambda z: float(s.sol(-math.log1p(z))[0])
    z_roll = None
    Ns = np.linspace(math.log(1e-6), 0, 20001); v = s.sol(Ns)[0]
    i = int(np.argmax(v < 0.5)); z_roll = (math.exp(-Ns[i]) - 1) if v.min() < 0.5 else None
    p3[f"m/H0={m_over_H0}"] = {"m_eV": m_over_H0 * 1.44e-33, "z_where_phi_halved": z_roll,
                               "ratio_zreio8": (ph(8) - ph(0)) / (ph(1090) - ph(0)),
                               "ratio_zreio6": (ph(6) - ph(0)) / (ph(1090) - ph(0)),
                               "ratio_zreio10": (ph(10) - ph(0)) / (ph(1090) - ph(0))}
out["part3_late_quintessence_mass_term"] = p3
json.dump(out, open("c33_birefringence_own.json", "w"), indent=1)
for k, v in p1.items():
    if k.startswith("27"): print(k, {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ("phi_over_phi1090",)}); print("   ", {a: round(b, 4) for a, b in v["phi_over_phi1090"].items()})
for k, v in sens.items(): print(k, {a: round(b, 5) for a, b in v.items()})
for k, v in p2.items(): print(k, ({a: round(b, 5) for a, b in v.items()} if isinstance(v, dict) else v))
for k, v in p3.items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
