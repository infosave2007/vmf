#!/usr/bin/env python3
"""Independent check of N3 (closed form of the law), N4 (core scale, slices, sign of K), N5 (remnants), N6 (clock, entropy)."""
import json, math
from pathlib import Path
from mpmath import mp, mpf, lambertw, exp, log, sqrt, pi, quad, findroot
mp.dps = 90
EB, MPL = mpf("2.2e16"), mpf("2.435e18"); RC = mpf("1.05")*mpf(".859")**4/4; L = RC/EB**4; DE = mpf("2.25e-12")**4/EB**4; X0 = DE/mpf(".69"); XS = X0*mpf("1e-3")/(1+mpf("2e-3"))
o = {}; f = lambda z: float(z)
# N3: y=x/xs solves y-2d e^-y = r-2d  ->  y = (r-2d)+W(2d e^{-(r-2d)})
def x_of(rho, d, xs):
    c = rho/xs-2*d; return xs*(c+(lambertw(2*d*exp(-c)).real if c < 5000 else 0))
n3 = {"Lambda/DE": f(L/DE), "1/H_us": f(sqrt(3)*MPL/sqrt(RC)*mpf("6.582119569e-25")*10**6)}
for d in (mpf(".3"), mpf(".5"), mpf(1), mpf(2)):
    x1 = x_of(L+DE, d, XS); x2 = x_of(L+DE, d, DE/2/d); x3 = x_of(L+DE, d, (L+DE)/2/d)
    n3[str(float(d))] = {"removed_V4": f((L+DE-x1)/L), "removed_H1": f((L+DE-x2)/L), "retuned_x/Lambda": f(x3/L), "W(2d)/2d": f(lambertw(2*d).real/2/d), "3H2/rho_low": f(1/(1+2*d))}
# law for ANY smooth monotone U: x=f(rho_total). To hide Lambda today (rho=L+DE -> x=DE) and keep f'=1 above: slope needed
n3["any_U"] = "x depends on rho+Lambda only. Hiding Lambda today needs the zero of f(rho) placed at rho=Lambda with relative precision"; n3["precision"] = f(DE/L); o["N3"] = n3
# N4
hc = mpf("1.973269804e-14"); gg = mpf("1.78266192e-24"); G = 1/(8*pi*MPL**2); Ms = mpf("1.98841e33")
def core(r): l = sqrt(3)*MPL/sqrt(r); return l, l*hc, 3*sqrt(3)/4*l/G*gg
lb, lbc, mb = core(EB**4); ln, lnc, mn = core(RC)
# direct check of M_crit: Hayward f=1-2Gm r^2/(r^3+2Gm l^2) double root
m = findroot(lambda M, r: (1-2*M*r*r/(r**3+2*M), (3*r*r-4*M*r)), (mpf("1.3"), mpf("1.7"))) if False else (3*sqrt(3)/4, sqrt(3))
chk = 1-2*m[0]*m[1]**2/(m[1]**3+2*m[0]); dchk = 3*m[1]**2-4*m[0]*m[1]
o["N4"] = {"l_b_cm": f(lbc), "M_crit_g": f(mb), "l_NVG_km": f(lnc/10**5), "M_NVG_sun": f(mn/Ms), "density_ratio": f(EB**4/RC), "length_ratio": f(ln/lb), "Hayward_double_root_residuals": [f(chk), f(dchk)]}
def slices(Mg, l):
    M = Mg/gg*G; K = 3/(2*l); r1 = findroot(lambda s: 2*log(3*M-2*exp(s))-3*s-log(2*M-exp(s))-2*log(K), log(2*M*l*l)/3); r1 = exp(r1)
    e = findroot(lambda s: 2*log(M*(1-2*exp(s)))-3*log(M*(2-exp(s)))-log(M*exp(s))-2*log(K), log(1/(8*M*M*K*K)))   # r=2M-M e^s, beyond 3M/2
    return {"contracting_branch_r/(2GMl^2)^(1/3)": f(r1/(2*M*l*l)**(mpf(1)/3)), "mean_density_there/rho_c": f(Mg/gg/(4*pi/3*r1**3)*l*l*8*pi*G/3), "expanding_branch_1-r/r_s": f(exp(e)/2)}
o["N4"]["slices_10Msun_bounce_density"] = slices(10*Ms, lb); o["N4"]["slices_1e15g"] = slices(mpf("1e15"), lb)
o["N4"]["sign_rule"] = "inside the horizon the 3-volume element r^{3/2}(2M-r)^{1/2} grows as r falls to 1.5GM and shrinks below it: K>0 slices stop at r>1.5GM, K<0 slices at r<1.5GM"
o["N4"]["P_chi_if_NVG_density"] = f(mpf("2.64e-7")*RC/EB**4)
# N5
rdm = mpf("0.12")*mpf("1.05371e-5"); Mr = mb/gg; n = rdm/Mr; Y = n/2891; RR = mpf("4.427002323967924e-22"); g = mpf("106.75"); a30 = pi**2/30*g
rows = []
for lm in range(1, 10):
    M = mpf(10)**lm/gg; H = mpf(".2")*4*pi*MPL**2/M; r = 3*H*H*MPL**2/EB**4       # total density at formation
    u = findroot(lambda s: log(RR*(exp(-4*s)+exp(-6*s)))-log(r), -log(r/RR)/6 if r > RR else -log(r/RR)/4)   # u=ln a/a_eq
    T = (RR*EB**4*exp(-4*u)/a30)**mpf(".25"); s = 2*pi**2/45*g*T**3; beta = Y*M*s/(r*EB**4)
    w = 1/(1+exp(2*u))*mpf(2)/3+mpf(1)/3                      # effective w between 1 and 1/3
    dc = 3*(1+w)/(5+3*w)*mp.sin(pi*sqrt(w)/(1+3*w))**2; conv = 2*(1+w)/(5+3*w)
    q = findroot(lambda z: log(mp.erfc(z))-log(beta), sqrt(-log(beta)))
    sig = dc/sqrt(2)/q; rows.append({"M_g": 10.**lm, "w": f(w), "dc": f(dc), "log10_beta": f(log(beta, 10)), "sigma": f(sig), "P_needed_consistent_w": f((sig/conv)**2), "log10_beta_available_P2.1e-9": f(-(dc/conv)**2/2/mpf("2.1e-9")/log(10))})
kH = mpf(299792.458)/mpf("67.7"); VH = 4*pi/3*kH**3; dN = mpf("72.67700743"); gam = exp(-3*dN)
o["N5"] = {"n_cm-3": f(n), "n_local": f(mpf(".4")/Mr), "flux_km2_yr": f(mpf(".4")/Mr*mpf("2.2e7")*10**10*mpf("3.156e7")), "rows": rows, "old_holes_now": f(5*10**6*VH*gam), "gamma": f(gam),
  "thermal_production_log10_exp(-M/T_peak)": f(-Mr/mpf("1.2015e14")/log(10)), "remnants_at_kT_free": "none"}
# N6 clock for other parameters: dPsi=|dU|/(3H) twice over x in (0,1)
def adv(d, xs): 
    h = lambda t: (2*mp.sin(t)**2+2*d*exp(-mp.sin(t)**2/xs))*2/sqrt(3)
    c = mp.asin(min(1, sqrt(40*xs))); return 2*quad(h, [0, c/8, c, pi/2])
mp.dps = 25
o["N6"] = {"2pi/sqrt3": f(2*pi/sqrt(3)), "advance": {f"d={d},xs={x}": f(adv(mpf(d), mpf(x))) for d in ("0.3", "1", "2") for x in ("1e-12", "1e-3")}, "small_xs_correction_formula_d=1_xs=1e-3": f(2*pi/sqrt(3)+4/sqrt(3)*sqrt(pi*mpf("1e-3"))),
  "entropy_Hubble": f(2891*VH*mpf("3.0857e24")**3), "old_part_kB": f(2891*VH*mpf("3.0857e24")**3*gam)}
print(json.dumps(o, indent=1)); json.dump(o, open(Path(__file__).with_suffix(".json"), "w"), indent=1)
