"""delta N, chi spectrum, tensor production on the own background."""
from vbg import *
def slices(I):
    x0, om, orr = I["x0"], I["om"], I["orr"]; h = lambda z: math.sqrt(x0*(om*(1+z)**3+orr*(1+z)**4)/3)
    return {"radiation": h(1e9), "matter": h(30.), "today": I["H0"]}
def dN(U, I, step=.03, names=("radiation", "matter", "today")):
    """five-point stencil in chi_0 itself (the builder uses ln chi_0)"""
    c = U.chi0; hh = step*c if U.f is None else min(step*c, .15*(math.pi*U.f-c)); H = slices(I); out = {}; g = [c+j*hh for j in (-2, -1, 0, 1, 2)]
    d1 = lambda q: (q[0]-8*q[1]+8*q[3]-q[4])/12/hh; d2 = lambda q: (-q[0]+16*q[1]-30*q[2]+16*q[3]-q[4])/12/hh**2
    for n in names:
        r = [U.cyc(I["phase"], x, stopH=H[n]) for x in g]; q = [z["N"] for z in r]; out[n] = (d1(q), d2(q))
    z = out["radiation"][0]; T = [math.log(o["R"]) for o in r]; M = [math.log(o["M"]) for o in r]
    res = {"N1": z, "R_matter": out["matter"][0]/z if "matter" in out else None, "R_today": out["today"][0]/z if "today" in out else None,
           "fNL_rad": 5/6*out["radiation"][1]/z**2, "dphi_dzeta": d1([o["phi_freeze"] for o in r])/z, "S_over_zeta": (d1(M)-.75*d1(T))/z}
    if "today" in out: res["fNL_today"] = 5/6*out["today"][1]/out["today"][0]**2
    return res
def chi_power(U, I, cyc, k, dl=0., depth=300.):
    """k in units of 1/a at the bounce that ends cyc; linear complex equation with phi as the clock"""
    r = cyc["contr"]; b = cyc["last"]; nb = cyc["n_end"]; k = k*math.exp(nb)
    def zz(p):
        lv, n = r.sol(p); v = math.exp(lv); K = v*v/2; H = -U.H(K+U.V(p)[0]); l, lp = U.lnF(p, dl); return v, n, H, l, H+lp*v/2
    ps = np.linspace(r.t[0], r.t[-1], 4000); i = 0
    for p in ps:
        v, n, H, l, g = zz(p)
        if k*math.exp(-n) < depth*max(abs(g), abs(H)): break
    p0 = p; v, n0, H, l0, g = zz(p0)
    def f(p, y):
        v, n, H, l, g = zz(p); q = math.exp(l-l0); e = math.exp(n-n0); kk = k*math.exp(-n0)/v
        return [kk/e**3/q*y[2], kk/e**3/q*y[3], -kk*e*q*y[0], -kk*e*q*y[1]]
    s = solve_ivp(f, (p0, r.t[-1]), [1., 0., -g/(k*math.exp(-n0)), -1.], method="DOP853", rtol=1e-10, atol=1e-13)
    y = s.y[:, -1]; l1 = l0
    def h(t, y):
        p, v, q, n = b.sol(t); l, _ = U.lnF(p, dl); q = math.exp(l-l0); e = math.exp(n-n0); kk = k*math.exp(-n0)
        return [kk/e**3/q*y[2], kk/e**3/q*y[3], -kk*e*q*y[0], -kk*e*q*y[1]]
    y = solve_ivp(h, (b.t[0], b.t[-1]), y, method="DOP853", rtol=1e-10, atol=1e-13).y[:, -1]
    hb = (I["Eb"]/MPL)**4
    return hb*k**3/(2*math.pi**2)*(y[0]**2+y[1]**2)/(2*k*math.exp(2*n0+l0))
def spectrum(U, I, cyc, ns=.965):
    kp = I["H0"]*math.exp(I["N0"])*PIV/(I["h"]/2997.92458)
    t = lambda d: 1+math.log(chi_power(U, I, cyc, kp*math.e, d)/chi_power(U, I, cyc, kp/math.e, d))/2
    n0 = t(0.); d = brentq(lambda q: t(q)-ns, 0, .03, xtol=1e-6); return dict(kp=kp, P0=chi_power(U, I, cyc, kp), ns0=n0, delta=d, P=chi_power(U, I, cyc, kp, d), start_test=chi_power(U, I, cyc, kp, d, 1000.)/chi_power(U, I, cyc, kp, d)-1)
