"""Langevin equation at the real alpha and the real mass, long waves (k=0).

Near the end of the window m=c0 m0 z^p, scaled time s=w_n W z, w_n=(c0 m0/W^p)^(1/(p+1)): u''+a s^p u'+s^(2p) u=xi, <xi xi>=a s^(2p) coth(s^p/2theta) delta, a=alpha, theta=T/w_n.
Solution without steps in time: <uu>,<vv> at s=0 = integral of noise times the exact Green function (Bessel functions of order +-1/(2p+2)),
damping exp(-int friction) (corrections are of relative order alpha). The fast phase is resolved for s<s1 and averaged above it.
"""
from vn import *
from scipy.special import jv
def langevin(p, a, th, s1=None):
    nu = 1/(2*p+2); W = -2*(p+1)*math.sin(math.pi*nu)/math.pi; cp = (1/(2*(p+1)))**nu/Gf(1+nu); cm = (1/(2*(p+1)))**(-nu)/Gf(1-nu); s1 = s1 or (4000.*(p+1))**(1/(p+1))
    D = lambda s: a*s**(2*p)/np.tanh(np.minimum(s**p/2/th, 50.))*np.exp(-a*s**(p+1)/(p+1))
    s = np.linspace(1e-6, s1, 400001); x = s**(p+1)/(p+1); j1 = np.sqrt(s)*jv(nu, x); j2 = np.sqrt(s)*jv(-nu, x)
    uu = np.trapezoid(D(s)*(j1*cm/W)**2, s); vv = np.trapezoid(D(s)*(j2*cp/W)**2, s)
    t = np.linspace(math.log(s1), math.log(max((60/a*(p+1))**(1/(p+1)), 2*s1)), 40001); s = np.exp(t); av = (p+1)/math.pi/s**p      # mean of s J^2
    return uu+np.trapezoid(D(s)*av*s, t)*(cm/W)**2, vv+np.trapezoid(D(s)*av*s, t)*(cp/W)**2
def closed(p, a, th):
    """classical closed form n=theta a^(p/(p+1)) (p+1)^(-p/(p+1)) Gamma(1/(p+1)), valid for theta >> mass at the freeze"""
    q = 1/(p+1); return th*(a*q)**(p*q)*Gf(q)
if __name__ == "__main__":
    out = {"quench_exact": {k: dict(zip(("uu", "vv"), bessel0(p)[:2])) for k, (c, p) in LAW.items()}}
    for k, (c, p) in LAW.items(): out["quench_exact"][k]["numerical"] = quench_num(p, 1e-4)[:2]
    out["finite_k_uu_vv"] = {str(q): quench_num(3, q)[:2] for q in (.01, .1, .3, 1., 3.)}; rows = []
    pts = json.load(open("w1_background.json"))["m=1e-14,alpha=1e-20"]; W = 1.5*pts["P"]/40/pts["v_release_over_H0"]; T = pts["T_over_H0"]
    for kind in ("quintic", "septic"):
        c, p = LAW[kind]; u0, v0, _ = bessel0(p)
        for m0H in (1.3838e39, 1.3838e42, 1.3838e45):
            for a in (1e-2, 1e-3, 1e-6, 1e-10, 1e-14, 1e-20, 1e-22, 1e-24):
                wn = (c*m0H/W**p)**(1/(p+1)); th = T/wn; uu, vv = langevin(p, a, th); n = occ(0., m0H, W, T, a, "m", kind)
                rows.append(dict(kind=kind, m0_over_H0=m0H, alpha=a, w_n_over_H0=wn, n_quadrature=n, n_closed_form=closed(p, a, th), langevin_uu_over_product=uu/((1+2*n)*u0), langevin_vv_over_product=vv/((1+2*n)*v0)))
    out["langevin"] = rows; r = [x for x in rows if x["alpha"] <= 1e-6]; out["largest_deviation_alpha<=1e-6"] = max(max(abs(x["langevin_uu_over_product"]-1), abs(x["langevin_vv_over_product"]-1)) for x in r)
    print(out["quench_exact"], out["finite_k_uu_vv"], out["largest_deviation_alpha<=1e-6"]); json.dump(out, open("w2_langevin.json", "w"), indent=0, default=float)
