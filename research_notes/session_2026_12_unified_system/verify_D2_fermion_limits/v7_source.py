"""After v4_noise.json: (a) thermal mass of delta from relic neutrinos in units of H_0 at the release, massless and massive neutrinos, worst case y U^2 and protected y m_nu/M_N; (b) largest scalar (CP-odd admixture) coupling y_s of delta to relic matter that keeps the shift of chi_0 below 5 percent. J=y_s n, chi=c J/H_0^2 e^{-lnF/2}."""
import json, math, os
HERE = os.path.dirname(os.path.abspath(__file__)); R = [r for r in json.load(open(HERE+"/v4_noise.json")) if "vacuum" in r]; out = []
for r in R:
    if r["fit"] != "pd_pantheonplus_d1" or r["m_GeV"] not in (2., 26.) or r["alpha"] != 1e-22: continue
    m, H = r["m_GeV"], r["H0_eV"]; T = .7138*r["T_rel_H0"]*H; n = .1827*T**3; nb = 6.1e-10*.2436*(T/.7138)**3; y = math.sqrt(8*math.pi*1e-22/math.sqrt(1-.64)); MN = .4*m
    amp = lambda n: abs(r["source_response"])*n/H**2*math.exp(-r["lnF_release"]/2)/2.435e27/.5      # shift of chi over chi_0 for y_s=1, free field
    d = dict(m_GeV=m, y=y, T_nu_eV=T, critical_ys_neutrinos=.05/amp(n), critical_ys_baryons=.05/amp(nb))
    for lab, g in (("worst U2=1e-6", y*1e-6), ("protected 0.05 eV", y*5e-11/MN)):
        a, b = g*T/math.sqrt(12), g*math.sqrt(n/.05); d[lab] = dict(coupling=g, mass_over_H0_massless=a/H, mass_over_H0_mnu_0p05eV=b/H, critical_ys_with_this_mass=.05*(b**2)/n*2.435e27*.5*math.exp(r["lnF_release"]/2), critical_CP_admixture_free=.05/amp(n)/g)
    out.append(d); print(json.dumps(d, indent=1))
json.dump(out, open(HERE+"/v7_source.json", "w"), indent=0)
