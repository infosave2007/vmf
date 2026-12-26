"""Noise put into chi when its mass is switched off near phi=33 with the REAL mass (about 1e45 H0; the builder tested 300 and 600 H0).

Vacuum part: heavy vacuum, WKB start where m is 300 times the rate of change, then the exact linear equation to the next bounce.
Thermal part: the decay friction Gamma=alpha m couples chi to the relic radiation of temperature T; dn/dt=-Gamma (m/w)(n-n_eq).
P(k)=P_vac(k)(1+2n). Not declared in advance as a separate test (F7 of declared.json asks for noise estimates).
"""
import sys, json; sys.dont_write_bytecode = True
from vmod import *
S = fits(); st = S["pd_dovekie_d1"]; EV = lambda h: 2.1332e-33*h; out = {}
def setup(lab):
    kw, E, dl = {"A": (dict(chi0=.5, m=7.336e-11), 5.777e15, .010248), "B": (dict(chi0=.6, f=.2, m=2.714e-11), 2.474e15, .010075), "A 2.2e16": (dict(chi0=.5, m=7.336e-11), 2.2e16, .01043)}[lab]
    U, I = tune(st, Eb=E, **kw); o = U.cyc(I["phase"], U.chi0, trace=True); return U, I, o, dl
def lowcost(x2):
    PL = (225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658); a = (968, 942, 930, 915, 903, 896, 892, 891, 892); c = 0   # adiabatic D_l of v5_class (rounded)
    for l, (o, d) in enumerate(zip(PL, a), 2):
        f = 1+2/math.expm1(x2*l/2); c += .86*(2*l+1)*(o/d*(1/f-1)+math.log(f))
    return c
def region(U, I, o):
    """state at phi=33 and dphi/dt there"""
    n = o["late"].t[-1]; p, pi = o["late"].y[:, -1]; v = pi*math.exp(-3*n); return n, p, v, U.H(v*v/2+U.V(p)[0]+o["R"]*math.exp(-4*n)+o["M"]*math.exp(-3*n))
def thermal(U, I, o, dl, al, coupled=True):
    n, p, v, H = region(U, I, o); H0 = I["H0"]; m0 = U.m; w = 1.5; T = 2.348e-4/EV(I["h"])*H0*math.exp(-(n-I["N0"]))
    ks = 10.**np.arange(12, 31, 1.)*H0; nk = []
    for k in ks:
        def f(s, y):
            z = math.exp(-s); m = m0*z**3*(10-15*z+6*z*z); om = math.hypot(m, k); g = al*m*m/om; q = om/T; eq = 1/math.expm1(q) if q < 700 else 0.
            return [-g*(y[0]-eq)*w*z/v]
        r = solve_ivp(f, (1e-3, 60), [0.], method="Radau", rtol=1e-8, atol=1e-12); nk.append(float(r.y[0, -1]))
    nb = o["n_end"]; P = [chi_power(U, I, o, k*math.exp(n-nb), dl) for k in ks]
    kobs = 1.43e-4/PIV*I["H0"]*math.exp(I["N0"])*PIV/(I["h"]/2997.92458)*math.exp(nb-n)      # k of l=2 of the NEXT universe, physical at this release
    use = ks < kobs; Pt = np.array(P)*(1+2*np.array(nk)); var = float(np.trapezoid(Pt[use], np.log(ks[use])))
    nob = float(np.exp(np.interp(math.log(kobs), np.log(ks), np.log(np.array(nk)+1e-300))))
    return {"alpha": al, "m0_over_H0": m0/H0, "T_over_H0_at_release": T/H0, "k_l2_over_T": kobs/T, "power_factor_at_l2": 1+2/math.expm1(kobs/T), "l2_10_cost_if_D_l_scales_with_coth": lowcost(kobs/T), "log10_k_over_H0": np.log10(ks/H0).tolist(), "n_k": nk, "P_vac": P, "rms_chi_from_k_below_l2": math.sqrt(var), "chi0": U.chi0}
def quench(U, I, o, dl, m0, kk, kind="quintic"):
    """exact linear mode from the heavy vacuum to the end of the turnaround branch and on to the bounce; k=kk*H0*a at release"""
    n, p, v, H = region(U, I, o); H0 = I["H0"]; w = 1.5/v; k = kk*H0
    S = {"quintic": lambda z: z**3*(10-15*z+6*z*z), "septic": lambda z: z**4*(35-84*z+70*z*z-20*z**3)}[kind]
    z = brentq(lambda l: math.log(max(m0*S(math.exp(l)), 1e-300)*w*math.exp(l)/900), math.log(1e-14), 0); z0 = min(math.exp(z), .3); mm = math.hypot(m0*S(z0), k)
    l0, lp = U.lnF(p, dl)   # F at release; F'/F is kept as friction. Units: chi in 1/sqrt(2 mm F), pdot in mm
    dm = (m0*S(z0*(1+1e-6))-m0*S(z0*(1-1e-6)))/(2e-6*z0*w)       # -dm/dt
    y = [1., 0., (dm*m0*S(z0)/mm**2/2-(3*H+lp*v)/2)/mm, -1.]
    def f(x, y):
        m2 = (m0*S(z0-x*z0))**2+k*k; c = w*z0; g = 3*H+lp*v
        return [c*mm*y[2], c*mm*y[3], -c*m2/mm*y[0]-c*g*y[2], -c*m2/mm*y[1]-c*g*y[3]]
    y = solve_ivp(f, (0, 1), y, method="DOP853", rtol=1e-10, atol=1e-13).y[:, -1]
    t = o["turn"]; x1 = U.X((v*v/2+U.V(p)[0])+o["R"]*math.exp(-4*n)+o["M"]*math.exp(-3*n)); c1 = math.sqrt(x1)
    def g2(s, Y):
        q, vv, c, nn = t.sol(s); l = U.lnF(q, dl)[0]; e = math.exp(nn-n); F = math.exp(l-l0)
        return [mm/c1/e**3/F*Y[2], mm/c1/e**3/F*Y[3], -k*k/mm/c1*e*F*Y[0], -k*k/mm/c1*e*F*Y[1]]   # clock unit 1/c1
    return y, mm, l0, t, g2, c1, n
def finish(U, I, o, dl, m0, kk, kind="quintic"):
    y, mm, l0, t, g2, c1, n = quench(U, I, o, dl, m0, kk, kind); T1 = t.t[-1]; k = kk*I["H0"]
    y = solve_ivp(g2, (0, T1), y, method="DOP853", rtol=1e-9, atol=[1e-12]*4).y[:, -1]; r = o["contr"]
    def f(p, Y):
        lv, nn = r.sol(p); v = math.exp(lv); F = math.exp(U.lnF(p, dl)[0]-l0); e = math.exp(nn-n)
        return [mm/e**3/F*Y[2]/v, mm/e**3/F*Y[3]/v, -k*k/mm*e*F*Y[0]/v, -k*k/mm*e*F*Y[1]/v]
    y = solve_ivp(f, (r.t[0], r.t[-1]), y, method="LSODA", rtol=1e-9, atol=1e-12).y[:, -1]
    return (I["Eb"]/MPL)**4*k**3/(2*math.pi**2)*(y[0]**2+y[1]**2)/(2*mm*math.exp(l0))
if __name__ == "__main__":
    for lab in ("A", "B"):
        U, I, o, dl = setup(lab)
        for al in (1e-6, 1e-14):
            r = thermal(U, I, o, dl, al); out[f"thermal:{lab}:{al}"] = r; print(lab, {k: v for k, v in r.items() if k not in ("log10_k_over_H0",)}, flush=True)
        if lab == "A":
            for m0 in (3e2, 1e4, 1e8, 1e20, U.m/I["H0"]):
                for kind in ("quintic", "septic"):
                    q = [finish(U, I, o, dl, m0*I["H0"], kk, kind) for kk in (.01, .1, 1., 10., 100.)]; out[f"quench:{lab}:{m0:.3g}:{kind}"] = q; print(lab, "m0/H0 %.3g" % m0, kind, ["%.3g" % x for x in q], flush=True)
        json.dump(out, open("v7_release.json", "w"), indent=1, default=float)
