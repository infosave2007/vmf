"""Check of p1_bbn against arXiv:2501.01369: N_eff after a matter era that ends at T_RH = 5, 6, 7, 10 MeV, decay into plasma only. Published: 2.889, 2.980, 3.017, 3.042."""
from p1_bbn import *
o = []
for T, p in ((5., 2.889), (6., 2.980), (7., 3.017), (10., 3.042)):
    r = []
    for d in (1., 3.): G = d*math.sqrt(math.pi**2/90*10.75)*T**2/MPm/HB; r.append(float(run(1000., 1/G, 1., T0=30.)[0]))
    o.append(dict(T_RH=T, published=p, Gamma_H=r[0], Gamma_3H=r[1])); print(o[-1])
json.dump(o, open(os.path.join(OUT, "p1b_check.json"), "w"))
