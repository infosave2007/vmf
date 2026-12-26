"""Rate laws when m(phi) passes the relic temperature; start near the top of a periodic W (own stencil, other mass and distances than the builder)."""
from p0 import *
sys.path.insert(0, os.path.join(ROOT, "verify_H2_one_action_cycle"))
from p1_background import solve, S
from vmod import tune, Uni, FRZ
if __name__ == "__main__":
    o = {"release": [], "hilltop": []}
    for mG, al in ((2., 1e-20), (200., 1e-21), (5e3, 1e-21), (5e3, 1e-16)):
        U, I = solve(S["pd_dovekie_d1"], mG, al); c = U.cyc(I["phase"], .5, trace=True); L = c["late"]; x = np.linspace(I["N0"], L.t[-1], 20001); p = L.sol(x)[0]; T = 2.3482e-13*np.exp(I["N0"]-x); mm = np.array([U.mass(q)[0]*UNIT for q in p]); i = min(int(np.where(mm > T)[0][-1])+1, len(x)-1); bad = int((~np.isfinite(mm)).sum())
        pi = L.sol(x[i])[1]*math.exp(-3*x[i]); H = U.H(pi*pi/2+U.V(p[i])[0]+c["M"]*math.exp(-3*x[i]))*UNIT
        # late neutrinos through active-sterile mixing: Gamma=alpha U^4 m; photons: alpha m (T/m)^2; both with one Bose or thermal factor of order 1
        o["release"].append(dict(m_GeV=mG, alpha=al, points_not_finite=bad, efolds_after_today=x[i]-I["N0"], T=T[i], H=H, law_alpha_m=al*T[i]/H, two_photon=al*T[i]*(T[i]/mG)**2/H, mixing_U2_that_gives_rate_eq_H=(H/al/T[i])**.5)); print(o["release"][-1])
    # scalar coupling of chi to its own dark matter, y_X sqrt(F)(chi-A) XX: ambient source J=y_X rho_X/m_X at phi/q=33, static shift e^127 J/m^2 at full mass
    o["dark_matter_source"] = []
    for mG, al, br, mX in ((2., 2.4e-21, 6e-5, 1.1e-4), (2e3, 2.4e-24, 5e-5, .1)):
        J = math.sqrt(8*math.pi*br*al)*.26*3*(.6734*2.1332e-42)**2*MP**2*math.exp(-12)/mX; s = J/mG**2*math.exp(127.24)/CH0; o["dark_matter_source"].append(dict(m_GeV=mG, alpha=al, shift_over_chi0_full_mass=s, growth_by_release_from_p4_fit=3678*(mG/1.436e-42/30)**1.5)); print(o["dark_matter_source"][-1])
    f = .16
    for d in (3e-2, 3e-4):
        a, b = 43., 42.; mk = lambda P, c: tune(S["pd_dovekie_d1"], chi0=c, m=20/UNIT, al=1e-20, R0=R0C, P=P, C=249., fitm=False, f=f); c0 = math.pi*f-d*f
        g = lambda P: (lambda z: z[0].cyc(z[1]["phase"], c0, stopH=1e6*z[1]["H0"])["phi_freeze"]*40/P-FRZ)(mk(P, c0)); fa, fb = g(a), g(b)
        for _ in range(12):
            c = b-fb*(b-a)/(fb-fa); a, fa, b = b, fb, c; fb = g(b)
            if abs(fb) < 1e-8: break
        U, I = mk(b, c0); e = .05*d*f; q = [U.cyc(I["phase"], c0+j*e, stopH=1e14*I["H0"])["N"] for j in (-2, -1, 1, 2)]; n = (q[0]-8*q[1]+8*q[2]-q[3])/12/e; o["hilltop"].append(dict(delta_over_f=d, N1=n, N1_times_distance=n*d*f, distance_over_noise=n*d*f/4.58e-5)); print(o["hilltop"][-1])
    save("p7_release_hilltop.json", o)
