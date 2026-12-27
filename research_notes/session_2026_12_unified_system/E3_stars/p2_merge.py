"""Second channel: stars of the first halos sink in a larger halo that stays unmerged, and merge. Star energies add; each pair keeps 70 percent of the mass (gain=1) or only the energy (gain=0).
Also: decay inside a star, loop self-interaction at the critical mass, swallowing of the halo by a black hole."""
from p1_map import *
def merged(M, al, c, slow, q, Ec, gain, nuh=(1., 1.5, 2., 2.5, 3., 4., 5., 6., 8.)):
    best = (0., None); lt, lx, F = XE[c]; H1, R1, v1, z1, tau1 = M.halo(M.mu1, 1.); y = math.sqrt(8*math.pi*al/.87)
    for x in (.05, .1, .2, .4, .6, .8):
        if x > math.exp(lx.max()): continue
        e = x*F*.5*M.mu1*v1*v1; t1 = 2/3/H1+math.exp(np.interp(math.log(x), lx, lt))*slow*tau1; m1 = (e/.0543)**(1/3); N = Ec/e if gain == 0 else (Ec/e)**(1/(1+math.log2(1.372)))          # stars needed
        if m1 >= MUC or N < 2: N = max(N, 1.)
        for nu in nuh:
            H, R, v, z, tau = M.halo(M.mu1*N, nu); tf = .5/6*(N*M.mu1/m1)*(R/v)/max(math.log(N), 1.); t = max(t1, 2/3/H)+tf          # friction time (1/12)(M/m) R/v/ln N, from memory of the textbook formula, order of magnitude
            g = y*2*(m1/2.062)**2*MP/M.mG; rate = max(q*math.sqrt(g), 1.)*al if q > 0 else al
            if t > .3/rate or t > 2/3/al: continue
            P = M.iso(M.mu1*N, H, 2/3/t); s = erfc(nu/math.sqrt(2))*P*MUC/(M.mu1*N)
            if s > best[0]: best = (s, dict(stars_needed=N, star_over_critical=m1/MUC, nu=nu, P_unmerged=P, t_over_decay=t*1.5*al, halo_over_first=N))
    return best
if __name__ == "__main__":
    D = json.load(open(os.path.join(HERE, "p1_map.json"))); S4 = json.load(open(os.path.join(HERE, "..", "D3_clumps", "d4_self.json"))); out = []; f = lambda d: d and {k: float("%.3g" % x) for k, x in d.items()}
    for r in D:
        M = Mod(r["m_GeV"]); al = r["alpha"]; o = dict(m_GeV=r["m_GeV"], alpha=al, limit=r["share_limit"])
        for nm, a in (("low", (5, 40., 1., .02, 0)), ("central", (10, 20., .3, .017, 0)), ("central_70", (10, 20., .3, .017, 1))): o[nm], o[nm+"_d"] = merged(M, al, *a)
        y = math.sqrt(8*math.pi*al/.87); g = y*2*(MUC/2.062)**2*MP/M.mG; H, R, v, z, tau = M.halo(M.mu1, 1.); o["y_delta_over_m_critical"] = g; o["decay_rate_in_critical_star_over_Gamma"] = .3*math.sqrt(g); o["black_hole_growth_efolds_in_first_halo"] = 12*MUC*v/R**2*2/3/al
        o["loop_over_mass_term_at_critical"] = -.069*(al/(1.7e-20*M.mG/2))**2*(2*(MUC/2.062)**2/.5)**2          # d4: ratio at delta=0.5 M_Pl on the upper edge; grows as y^4 delta^2/m^2
        out.append(o); print("m %g al %.2g limit %.1e | low %.1e %s | central %.1e %s | 70%% %.1e %s | g %.1e rate %.0f loop %.1e BH efolds %.1e" % (o["m_GeV"], al, o["limit"], o["low"], f(o["low_d"]), o["central"], f(o["central_d"]), o["central_70"], f(o["central_70_d"]), g, .3*math.sqrt(g), o["loop_over_mass_term_at_critical"], o["black_hole_growth_efolds_in_first_halo"]), flush=True)
    json.dump(out, open(os.path.join(HERE, "p2_merge.json"), "w"), indent=0, default=float)
