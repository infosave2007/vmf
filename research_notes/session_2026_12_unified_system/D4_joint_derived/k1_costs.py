"""Costs and conditions over the rectangle of items (1)-(9): residual mass and precision of its counterterm, vacuum energy, limits on a lepton-number breaking mass of N_L; and stars of rare early halos against the critical mass."""
from g2_late_map import *
from c1_map import mu_of, bet
H0 = .68*H100; out = {}; rows = []
for m, al in ((1e-14, 2.4e-23), (1e-14, 1.9e-20), (3e-13, 6.5e-22), (1e-11, 2.5e-23), (1e-11, 1.7e-20)):
    mG = m*UNIT
    for M in (.65, min(1.5, .45*mG), .45*mG):
        y = sqrt(8*pi*al/bet(M/mG)); mr = y*M/2/pi; rows.append(dict(m_GeV=mG, alpha=al, M_N=M, y=y, m_res_GeV=mr, m_res_over_m=mr/mG, m_res_over_H0=mr/H0, precision_if_leftover_positive=min(1., (8e28*sqrt(mG/2)*H0/mr)**2), precision_if_leftover_negative=(.0145*H0/mr)**2, precision_against_neutrino_mass_U2_1e_8=float((mu_of(m, al, M, 1e-8, "tau", 4.)*H0/mr)**2)))
out["residual_mass"] = rows; q = [r["m_res_over_H0"] for r in rows]; print("m_res/H0", min(q), max(q), "over m", min(r["m_res_over_m"] for r in rows), max(r["m_res_over_m"] for r in rows)); print("precision +", min(r["precision_if_leftover_positive"] for r in rows), "-", min(r["precision_if_leftover_negative"] for r in rows), max(r["precision_if_leftover_negative"] for r in rows))
rde = .69*3*(H0*MP)**2; out["vacuum_energy_over_dark_energy"] = {"%.3g" % (m*UNIT): (m*UNIT)**4/64/pi**2/rde for m in (1e-14, 3e-13, 1e-11)}; print(out["vacuum_energy_over_dark_energy"])
# neutrino mass of delta against k of the quadrupole and against H at the release
out["mu_H0_examples"] = {"%s m=%g al=%g M=%g U2=%g" % (f, m*UNIT, al, M, U): float(mu_of(m, al, M, U, f, 4.32)) for f, m, al, M, U in (("tau", 1e-14, 2.4e-23, .7, 1e-7), ("tau", 1e-14, 1.9e-20, .7, 1e-7), ("e", 1e-14, 2.4e-23, .7, 1e-7), ("tau", 1e-11, 2.5e-23, 1.5, 1e-6), ("tau", 1e-11, 1.7e-20, 1.5, 1e-7))}; print(out["mu_H0_examples"])
# stars: peaks nu times higher than typical collapse earlier: H~nu^1.5, v~nu^.5, relaxation over time ~nu^-1.5, core share ~ nu^.5, star over critical ~ nu^.5
def star_nu(mG, al, nu, cut=1.):
    h, R, v = first(mG); e, s = SOL(mG); e *= nu**.5; s *= nu**.5; tau = h/al*nu**1.5/(RLX(mG)*nu**-1.5)*cut
    return s/e*brentq(lambda q: 3*log(1+q**3/e**2)-5*log(1-q)-log((tau+.1)/1.1), 1e-9, .99) if tau > 1.01 else s
S = []
for mG, al in ((2., 4e-21), (2., 2.4e-23), (25.8, 5e-20), (60., 1e-19), (100., 2e-19), (200., 2e-20), (200., 2e-19), (800., 2e-19), (2000., 2e-19), (2000., 4e-18)):
    r = dict(m_GeV=mG, alpha=al, typical=star_nu(mG, al, 1.), typical_star_lost_10_times_earlier=star_nu(mG, al, 1., .1)); 
    r["nu_critical"] = None if star_nu(mG, al, 30.) < 1 else brentq(lambda n: star_nu(mG, al, n)-1, .1, 30.); r["mass_share_of_such_halos"] = math.erfc(max(r["nu_critical"] or 40., 0)/sqrt(2)); n2 = brentq(lambda n: star_nu(mG, al, n, .1)-1, .1, 60.); r["nu_critical_early"] = n2; r["mass_share_early"] = math.erfc(n2/sqrt(2)); r["critical_mass_g"] = .633*8*pi*MP**2/mG*1.7827e-24; S.append(r); print({k: float("%.3g" % v) for k, v in r.items()})
out["stars"] = S; save("k1_costs.json", out)
