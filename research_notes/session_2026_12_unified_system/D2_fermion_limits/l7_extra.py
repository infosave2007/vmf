"""Seesaw line, thermal mass of delta from relic neutrinos, own proton-neutron estimate of the hadronic limit, b quarks for baryons, derivative channel, protected residual friction, effect of the chain on the reheating temperature."""
import json, os
from edges import *
from chain import run, ratio, GMIN, ref, passes, GN_min
HERE = os.path.dirname(os.path.abspath(__file__)); o = {}
if __name__ == "__main__":
    # 1 mass above which the seesaw line 0.05 eV/M already gives a fast enough decay (rest width = GMIN), and U^2 M/m_nu needed below
    o["seesaw_is_enough_above_GeV"] = {f: brentq(lambda M: math.log(float(W(M, f))*5e-11/M/GMIN), .3, 20) for f in ML}
    o["tuning_U2min_over_seesaw"] = {f: {str(M): GMIN/float(W(M, f))/(5e-11/M) for M in (.5, .7, 1., 1.35, 2.25, 5., 11.7)} for f in ML}
    # 2 relic neutrinos: potential delta^2 y_nu^2 T^2/24 for one massless Majorana state -> mass y_nu T/sqrt(12); y_nu=y U^2
    r = []; N = json.load(open(os.path.join(HERE, "l5_noise.json")))
    for m, al, U2 in ((2., 1e-21, 1e-6), (10., 1e-21, 1e-5), (26., 1e-19, 1e-5)):
        q = min((x for x in N if "fail" not in x and x["fit"] == "pd_pantheonplus_d1"), key=lambda x: abs(math.log(x["m_GeV"]/m))); y = math.sqrt(8*math.pi*al/.6); T = .7138*q["T_release_eV"]; mt = y*U2*T/math.sqrt(12)
        r.append(dict(m=m, alpha=al, U2=U2, mass_eV=mt, over_H0=mt/(q["T_release_eV"]/q["T_release_over_H0"]), over_k_l2=mt/(515*q["T_release_eV"]), protected_over_H0=mt/U2*5e-11/(.4*m)/(q["T_release_eV"]/q["T_release_over_H0"]))); 
        r[-1]["residual_rate_over_H0_at_m_eq_T"] = al*U2**2*q["T_release_over_H0"]; r[-1]["protected_rate"] = al*(5e-11/(.4*m))**2*q["T_release_over_H0"]
    o["thermal_mass_from_relic_neutrinos"] = r
    # 3 conversions per nucleon after T0=1.5 MeV: n_N/n_b * Br * P, P=0.1, one charged meson per decay in the hadronic share 0.7, energy per N m/2 (2008.00749 eqs. 5 to 7)
    def conv(G, m): z = run(G, 1., 1., inst=True); T = 1.5e-3; return float(ratio(z, T))*math.pi**2/30*10.75*T/(.2436)/(m/2)/6.1e-10*(.7*.1)
    o["pn_conversions_at_1.5MeV_for_T_RH_5.96"] = {str(m): conv(GMIN, m) for m in (1., 2., 10., 26.)}
    o["T_RH_3H_MeV_where_one_conversion"] = {str(m): 5.96*math.sqrt(math.exp(brentq(lambda l: math.log(conv(GMIN*math.exp(l), m)), -2.5, 0))) for m in (1., 2., 10., 26.)}
    # 4 b quarks
    b = []
    for M in (7., 9., 10.5, 11.7, 15., 20., 35.):
        p = parts(M, "tau"); w = sum(p.values()); br = sum(v*(2 if k == "nu bb" else 1) for k, v in p.items() if k[-1] == "b" and isq(k))/w; m = M/.45
        b.append(dict(M_N=M, m=m, b_hadrons_per_N=br, per_entropy_at_20MeV=.75*.02/m*2*br, asymmetry_needed_per_b=8.7e-11/(.75*.02/m*2*br))); print(b[-1])
    o["baryons_from_b"] = b
    # 5 derivative channel: y=2 M_N/f
    o["f_GeV_channel_D"] = {f"m={m},alpha={a}": .4*m*math.sqrt(beta(m, .4*m)/2/math.pi/a) for m, a in ((2., 1e-22), (10., 1e-21), (26., 1e-20))}
    # 6 effective reheating temperature of the chain for slow N: single-decay Gamma with the same tail
    e = []
    for gx, gn, bo in ((10., 1.1, 1.25), (10., 3., 1.25), (10., 30., 1.25), (2., 2., 3.), (100., 5., 1.25)):
        z = run(gx*GMIN, gn*GMIN, bo); R = math.log(float(ratio(z, 2e-3)))
        f = lambda l: math.log(float(ratio(run(math.exp(l)*GMIN, 1., 1., inst=True), 2e-3)))-R; g = math.exp(brentq(f, -.5, 3.4, xtol=.005)); e.append(dict(Gx=gx, GN=gn, boost=bo, equal_single_decay_G=g, T_RH_MeV_3H=5.96*math.sqrt(g)))
    o["effective_reheating"] = e; json.dump(o, open(os.path.join(HERE, "l7_extra.json"), "w"), indent=0, default=float); print(json.dumps(o, indent=1, default=float))
