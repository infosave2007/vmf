#!/usr/bin/env python3
"""Task L, check 3 (COMPUTED_HERE): numbers for the null-shell (DHBI) estimate of arXiv:2601.01861 (Frolov-Zelnikov)
with the NVG scale l = 2.2017 km instead of the Planck length.  D = 4, Hayward: f = 1 - m r^2/(r^3 + l^2 m), m = r_g.

Paper formulas used (typed by hand): DHBI relation f_A = f_C f_D / f_B (eq. label ABCD);
m_C = m/(1 - mu_C), m_D = m/(1 - mu_D) (eq. DDMM); leading estimate f_A ~ -beta^2 mu_C mu_D/(2 x) (eq. f_A),
beta = (l/r_g)^(D-3), x = (r_i - r_*)/l; criterion |f_A| ~ 1 gives r - r_* ~ mu_C mu_D (l/r_g)^(2(D-3)) l (eq. rr_*).

Derived here (not in the paper): for the Hayward family f_A = 1 - r^2 p_A with p_A = m_A/(r^3 + l^2 m_A) < 1/l^2 for any
m_A > 0, so the DHBI value of f_A can be matched by a positive mass only if f_A >= 1 - r_i^2/l^2.  Below the critical
separation x_crit the mass m_A is negative and p_A > 1/l^2: the curvature in region A exceeds the vacuum bound.
No fitting; l fixed; mu values are illustrative inputs (listed), not tuned."""
import json

import mpmath as mp

mp.mp.dps = 40
GM_SUN_KM = mp.mpf("1.476625")
L = mp.mpf("2.2017")
out = {"l_km": float(L), "rows": []}


def f(r, m):
    return 1 - m * r ** 2 / (r ** 3 + L ** 2 * m)


def inner_horizon(m):
    # smallest positive root of r^3 - m r^2 + l^2 m = 0
    roots = mp.polyroots([1, -m, 0, L ** 2 * m], maxsteps=200, extraprec=200)
    pos = sorted(mp.re(z) for z in roots if abs(mp.im(z)) < mp.mpf(10) ** -25 and mp.re(z) > 0)
    return pos[0], pos[-1]


def fA_exact(m, mu, x):
    rs, rp = inner_horizon(m)
    ri = rs + x * L
    mC = m / (1 - mu)
    fB, fC = f(ri, m), f(ri, mC)
    fA = fC * fC / fB
    pA = (1 - fA) / ri ** 2
    mA = pA * ri ** 3 / (1 - L ** 2 * pA)
    return fA, pA, mA, ri


for Msun in (3, 10, 62, 1e6):
    m = 2 * GM_SUN_KM * Msun  # r_g in km
    beta = L / m
    rs, rp = inner_horizon(m)
    row = {"M_sun": Msun, "r_g_km": float(m), "beta": float(beta), "r_inner_km": float(rs), "r_outer_km": float(rp),
           "rho_star_expansion_1+beta/2+5beta^2/8": float(1 + beta / 2 + mp.mpf(5) / 8 * beta ** 2), "rho_star_exact": float(rs / L),
           "FZ_dr_over_mu2_km (|f_A|~1): beta^2 l/2": float(beta ** 2 * L / 2),
           "here_dr_crit_over_mu2_km (m_A -> infinity): beta l/2": float(beta * L / 2), "cases": []}
    for mu in (mp.mpf("1e-1"), mp.mpf("1e-2"), mp.mpf("1e-4")):
        # exact critical separation: 1 - l^2 p_A = 0
        g = lambda x: 1 - L ** 2 * fA_exact(m, mu, x)[1]
        x0 = beta * mu * mu / 2
        try:
            xc = mp.findroot(g, (x0 * mp.mpf("0.2"), x0 * 5), solver="anderson", tol=1e-25, maxsteps=200)
        except Exception as e:  # noqa
            xc = None
        case = {"mu_C=mu_D": float(mu), "x_crit_estimate=beta mu^2/2": float(x0),
                "x_crit_exact": (float(xc) if xc is not None else None),
                "dr_crit_exact_m": (float(xc * L * 1000) if xc is not None else None), "samples": []}
        if xc is not None:
            for fac in (10, 2, mp.mpf("0.5"), mp.mpf("0.1"), mp.mpf("0.01")):
                fA, pA, mA, ri = fA_exact(m, mu, xc * fac)
                # Kretschmann of f = 1 - r^2 p(r) with Hayward p(r; m_A) at r = ri
                r = mp.mpf(ri)
                fr = lambda rr: 1 - mA * rr ** 2 / (rr ** 3 + L ** 2 * mA)
                d1, d2 = mp.diff(fr, r), mp.diff(fr, r, 2)
                K = d2 ** 2 + 4 * d1 ** 2 / r ** 2 + 4 * (1 - fr(r)) ** 2 / r ** 4
                case["samples"].append({"x/x_crit": float(fac), "f_A": float(fA), "l^2 p_A": float(L ** 2 * pA),
                                        "m_A/m": float(mA / m), "l^4 K_A at r_i": float(L ** 4 * K)})
        row["cases"].append(case)
    out["rows"].append(row)

with open(__file__.replace(".py", ".json"), "w") as fh:
    json.dump(out, fh, indent=1)
for row in out["rows"]:
    print({k: v for k, v in row.items() if k != "cases"})
    for c in row["cases"]:
        print("   ", {k: v for k, v in c.items() if k != "samples"})
        for s in c["samples"]:
            print("       ", s)
