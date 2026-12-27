from hnl import *
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
def best(ch, lo, hi, n=250):
    """largest branching for equal mixing, neutral channels summed over flavours: comparison with table 5"""
    r = 0
    for M in np.linspace(lo, hi, n):
        M = float(M); t = sum(width(M, f) for f in ML); s = 0
        for f in ML:
            for k, v in parts(M, f).items(): s += v if ch(k, f) else 0
        r = max(r, s/t)
    return 100*r
if __name__ == "__main__":
    T = {"nu pi0": (best(lambda k, f: k == "nu pi0", .136, .99), 57.3), "e pi+": (best(lambda k, f: k == "l pi+" and f == "e", .15, .99), 33.5), "mu pi+": (best(lambda k, f: k == "l pi+" and f == "mu", .25, .99), 19.7), "nu ee": (best(lambda k, f: k == "nu ee", .05, .99), 21.8), "nu mumu": (best(lambda k, f: k == "nu mumu", .22, 4.9), 4.21),
         "e nu_mu mu": (best(lambda k, f: k == "l mu nu" and f == "e", .11, 4.9), 5.15), "nu eta": (best(lambda k, f: k == "nu eta", .55, .99), 3.50), "e rho+ (e pi pi0)": (best(lambda k, f: k == "l rho+" and f == "e", .8, .99), 10.4), "mu rho+": (best(lambda k, f: k == "l rho+" and f == "mu", .9, .99), 10.2), "nu omega": (best(lambda k, f: k == "nu omega", .79, .99), 1.40)}
    print("max branching %, here and table 5:", {k: (round(a, 2), b) for k, (a, b) in T.items()}); print("1+QCD at m_tau", 1+qcd(1.777), "text 1.18; alpha_s", alpha_s(1.777)); rows = []
    mu3 = GF**2*ML["mu"]**5/192/math.pi**3
    for M in (.15, .2, .3, .45, .6, .9, .999, 1.001, 1.5, 2, 3, 4.5, 7, 10, 15, 20, 30, 45, 70, 90, 150, 200):
        r = dict(M_GeV=M)
        for f in ML:
            p = parts(M, f); w = sum(p.values()); r[f] = dict(tau_s_U2_1=HS/w, had=sum(v for k, v in p.items() if isq(k))/w, inv=p["3nu"]/w, over_inv=w/p["3nu"], c_eff=w/(GF**2*M**5/192/math.pi**3), b_quark=sum(v for k, v in p.items() if k[-1] == "b" and isq(k))/w)
        r["U2_for_Gamma_4.77e-23"] = {f: 4.77e-23/width(M, f) for f in ML}; r["tau_s_seesaw_U2_0.05eV/M"] = {f: r[f]["tau_s_U2_1"]/(5e-11/M) for f in ML}; rows.append(r)
        print("%7.3f" % M, *["%s tau=%.3g had=%.2f inv=%.3f c=%.2f b=%.3f |" % (f, r[f]["tau_s_U2_1"], r[f]["had"], r[f]["inv"], r[f]["c_eff"], r[f]["b_quark"]) for f in ML], "U2min", *["%.2g" % r["U2_for_Gamma_4.77e-23"][f] for f in ML])
    json.dump(dict(check_table5={k: dict(here=a, paper=b) for k, (a, b) in T.items()}, qcd_tau=qcd(1.777), rows=rows), open(os.path.join(HERE, "l1_lifetime.json"), "w"), indent=0)
