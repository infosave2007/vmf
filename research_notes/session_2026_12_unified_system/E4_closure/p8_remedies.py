"""Changes of the set-up that would remove item (10): sizes only, estimates, not part of the verdict."""
from p0_lib import *
o = []; aT = lambda m: float(np.exp(np.interp(math.log(m/3), [math.log(T_dec(m, a)) for a in np.geomspace(1e-26, 1e-8, 200)], np.log(np.geomspace(1e-26, 1e-8, 200)))))
for m in (2., 60., 200., 2000.):
    h = Halo(m); loop = 1.9e-20*m/2; dl = .0143*m/MP
    for al in (max(4.77e-23/m, 1e-25)*1.02, math.sqrt(4.77e-23/m*loop), loop):
        N = 2/3*math.log(h.Hdom/al); nf = 2/3*math.log(h.Hdom/h.H1); want = nf-1.7          # rms contrast 0.3 at the decay
        c0 = .5*math.exp(-3/8*(N-want)); eb = 2.2e16*math.sqrt(c0/.5); need = h.Hdom*math.exp(-1.5*want)
        o.append(dict(m_GeV=m, alpha=al, efolds_of_chi_era=N, efolds_to_first_halos=nf, chi0_needed=c0, E_b_needed_GeV=eb, change_of_ln_hbar_eff=4*math.log(eb/2.2e16), alpha_needed_at_chi0_half=need, alpha_loop=loop, alpha_T_dec_m_over_3=aT(m), T_dec_at_needed_alpha_over_m=T_dec(m, need)/m)); print({k: float("%.3g" % v) for k, v in o[-1].items()})
b = []
for m in (2., 60., 2000.):
    al = 1e-21*m/2; h = Halo(m); X = lambda H: g_of(al, m, H, 1.)**2/H; T0 = (90/math.pi**2/106.75)**.25*math.sqrt(m*MP); n = math.log(T0/m); lam = .8; b.append(dict(m_GeV=m, alpha=al, stimulated_decay_exponent_smooth_chi_at_first_halos=float(X(h.H1)), H_over_m_where_it_is_1=float(h.H1/X(h.H1)), efolds_from_oscillation_until_relic_T_below_m=n, colpi_Lambda_at_10_percent_of_W=.8*8*math.pi/4/math.pi)); print(b[-1])
# spectrum cut: linear contrast at the decay without cut
c = [dict(m_GeV=m, linear_contrast_at_decay_lower_alpha=float(DC*(Halo(m).H1/(4.77e-23/m))**(2/3)), upper_alpha=float(DC*(Halo(m).H1/(1.9e-20*m/2))**(2/3))) for m in (2., 60., 2000.)]; print(c)
json.dump(dict(shorter_era=o, bosons_and_repulsion=b, cut_of_spectrum=c), open(os.path.join(OUT, "p8_remedies.json"), "w"), indent=0, default=float)
D = json.load(open(os.path.join(BASE, "D3_clumps", "d3_halos.json")))["points"]; E = json.load(open(os.path.join(BASE, "E2_remnants", "s1_spectrum.json")))
print("background without phi quanta (D3) and with them (E2): H/m, M in g, R m of the first halos", [(round(p["m_GeV"], 1), "%.3g %.3g %.3g" % tuple(p["generations"][0][k] for k in ("H_over_m", "M_g", "R_m"))) for p in D[::3]], [(round(p["m_GeV"], 1), "%.3g %.3g %.3g" % tuple(p["generations"][0][k] for k in ("H_over_m", "M_g", "R_m"))) for p in E])
