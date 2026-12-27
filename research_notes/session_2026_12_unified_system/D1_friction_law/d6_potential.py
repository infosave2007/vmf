"""Q4. One-loop potential in P and D, residual mass of delta after m(phi)=0, its effect on the spectrum and on the scatter of chi_0, needed precision of the counterterm, jump of A at phi=P."""
from dlib import *
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "verify_C4_joint_point"))
import own, pickle
from own import Joint, Mod, expand, st, LEAD
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from math import exp, log, sqrt
def V1(d, al, mp, bM=.25, maj=False, mu=1.):
    """one-loop potential over m^2 d^2/2 at delta=d (M_Pl); quadratic term removed at 0, quartic coupling zero at the scale mu*m; units of m"""
    g = 2 if maj else 4; x = (yuk(al, maj)*d/mp)**2; M2 = bM**2; L = lambda z: math.log(z/mu**2); full = (M2+x)**2*L(M2+x)-M2**2*L(M2)-x*(2*M2*L(M2)+M2)
    return -g/64/PI**2*full/(d*d/mp**2/2)*1.
def amax_loop(mp, lim=.1, **k): return 10**brentq(lambda q: math.log(max(-V1(.5, 10**q, mp, **k), 1e-300)/lim), -30, -10)
class ModL(Mod):
    lam = None
    def U(s, c):
        if s.lam is None: return super().U(c)
        al, mp, maj = s.lam; h = 1e-4*c+1e-30; f = lambda z: z*z/2*(1+V1(z, al, mp, maj=maj)); return f(c), (f(c+h)-f(c-h))/2/h
def loop_effect(mc, al, fit="pd_d1", hh=.02, maj=False):
    import d5_cosmology as d5; stt = own.FITS[fit]; x0 = 3*(stt["h"]*own.H100/UNIT)**2; o = {}
    for on in (0, 1):
        M = ModL(m=mc, al=al, d0=stt["delta0"], xs=stt["x_s_over_x0"]*x0, cde=stt["c_de"], C=185., dl=.0095, R0=.1*UPL**2, P=d5.PM[mc]); M.lam = (al, MPLU(mc), maj) if on else None; Hs = sqrt(x0*4.18e-5/stt["h"]**2)*1e18/sqrt(3); h = hh/2
        q = [d5.avg(M, expand(M, 1.3091, .5+j*h, rtol=1e-11), "local", al, mc, 1., Hs) for j in (-2, -1, 0, 1, 2)]; f = [z["N"] for z in q]; g = [z["phi"] for z in q]; D1 = lambda u: (u[0]-8*u[1]+8*u[3]-u[4])/12/h; N1 = D1(f); o[on] = dict(N1=N1, fNL=5/6*(-f[0]+16*f[1]-30*f[2]+16*f[3]-f[4])/12/h/h/N1**2, r=-D1(g)/N1/2/sqrt(6))
    return dict(m=mc, alpha=al, correction_at_delta0=V1(.5, al, MPLU(mc), maj=maj), without=o[0], with_loop=o[1])
def joint(mc, al, fit):
    fn = os.path.join(os.environ["UNI_SCRATCH"], "work_d_law", "J_%g_%g_%s.pkl" % (mc, al, fit))
    if os.path.exists(fn): return pickle.load(open(fn, "rb"))
    t = [r for r in json.load(open(os.path.dirname(HERE)+"/verify_C4_joint_point/u1_quanta.json")) if r[0] == "main" and r[3]]; x, y = np.log([r[1] for r in t]), np.log([r[2] for r in t]); J = Joint(fit, mc, al, lambda C: exp(np.interp(log(C), x, y)), .01544); pickle.dump(J, open(fn, "wb")); return J
def residual(J, mus, ks_noise=60, lc=(2., 200., 2000.)):
    """|chi|^2 at the bounce for the vacuum of the heavy field, total mass^2 = m(phi)^2+mu^2; k in H_0 (physical at the release), mu in H_0"""
    M = J.mod(); l0 = M.lnF(J.pr)[0]; H0 = J.H0; n0 = J.nr-J.nb; W = (M.OFF[1]-M.OFF[0])/J.vr*H0; c, p = LEAD["quintic"]; m0 = J.m/H0; kpiv = .05/(J.h/2997.92458)*exp(J.N0+J.nb-J.nr); k2 = J.k2()/H0; out = []
    def b(q): lv, H, n = J.bg(q); l, lp = M.lnF(q); return lv, H, n-n0, l-l0, lp
    ps = np.linspace(J.pr, J.pb-1e-3, 3000); R = np.array([abs(b(q)[1]+b(q)[4]*exp(b(q)[0])/2)+abs(b(q)[1]) for q in ps])/H0; eN = np.array([b(q)[2] for q in ps])
    def mode(k, mu):
        """canonical u, dt in 1/H0; start: adiabatic vacuum; mu<0 stands for the negative leftover -mu^2"""; m2 = mu*abs(mu)
        w = np.sqrt(np.maximum(k*k*np.exp(-2*eN)+m2, 0)); ok = w > 300*R
        if ok[0]:                                                             # still adiabatic at the release: start at the last adiabatic point
            i = max(int(np.argmin(ok))-1 if not ok.all() else len(ps)-1, 0); q0 = ps[i]; lv, H, e, L, lp = b(q0); w0 = w[i]; g = (H+lp*exp(lv)/2)/H0; u, du = 1/sqrt(2*w0), -1j*sqrt(w0/2)
            wd = -k*k*exp(-2*e)*(H/H0)/w0; du = du-u*(wd/2/w0); chi = u*exp(-L/2-1.5*e); pi_ = exp(L/2+1.5*e)*(du-(g+H/H0/2+0*g)*u) if False else exp(L+3*e)*(exp(-L/2-1.5*e)*(du-(lp*exp(lv)/2/H0+1.5*H/H0)*u))
        else:                                                                  # pass the end of the window with constant velocity, then release
            wz2 = lambda z: (c*m0*z**p)**2+k*k+m2; wz = lambda z: sqrt(max(wz2(z), 0.)); z0 = brentq(lambda z: (wz(z)*W*z)-3000, 1e-16, .2); w0 = wz(z0); d = (wz(z0*1.00001)-wz(z0/1.00001))/(2e-5*z0*W); f = lambda t, y: [y[2], y[3], -wz2(z0-t/W)*y[0], -wz2(z0-t/W)*y[1]]
            y = solve_ivp(f, (0, z0*W), [1., 0., d/2/w0, -w0], method="DOP853", rtol=1e-9, atol=1e-12).y[:, -1]/sqrt(2*w0); chi, pi_, q0 = complex(y[0], y[1]), complex(y[2], y[3]), J.pr
        sc = max(abs(pi_)/abs(chi), 1e-300)
        def f(q, y): lv, H, e, L, lp = b(q); a = H0*sc*exp(-3*e-L-lv); g = -(k*k*exp(e+L)+m2*exp(3*e+L))*H0/sc*exp(-lv); return [a*y[2], a*y[3], g*y[0], g*y[1]]
        if q0 >= J.pb-2e-3: return abs(chi)**2*k**3
        s = solve_ivp(f, (q0, J.pb), [chi.real, chi.imag, pi_.real/sc, pi_.imag/sc], method="LSODA", rtol=1e-7, atol=1e-10*abs(chi)); y = s.y[:, -1]; return (y[0]**2+y[1]**2)*k**3
    pre = J.hb*H0**2/2/PI**2*exp(-l0); kn = np.concatenate([np.geomspace(1e-3, 20, 70), np.geomspace(20, k2, 40)[1:]])
    for mu in mus:
        # average over neighbouring k removes the oscillation of the quench
        P = np.array([mode(k, mu) for k in kn])*pre; o = [np.mean([mode(k2*l/2*z, mu) for z in (.97, 1., 1.03)])*pre for l in lc]; pv = np.mean([mode(kpiv*z, mu) for z in (.97, 1., 1.03)])*pre
        out.append(dict(mu_over_H0=mu, scatter_chi0=sqrt(np.trapezoid(P, np.log(kn)))/.5, P_l=dict(zip(map(str, lc), o)), P_pivot=pv, k_peak=float(kn[int(np.argmax(P))]))); print({k_: v for k_, v in slim(out[-1]).items()}, flush=True)
    return out
if __name__ == "__main__":
    part = sys.argv[1]
    if part == "loop":
        o = dict(limits=[]); 
        for mc in (1e-14, 3.6e-14, 1.3e-13):
            mp = MPLU(mc); o["limits"].append(dict(m=mc, m_GeV=MGEV(mc), alpha_max_10pct={k: amax_loop(mp, **v) for k, v in dict(Dirac_quartic_zero_at_m={}, Majorana_quartic_zero_at_m=dict(maj=True), Dirac_quartic_zero_at_y_delta0=dict(mu=math.exp(18.))).items()}, alpha_max_over_m_Pl=amax_loop(mp)/mp, alpha_pauli_f0_equal_0p1=sqrt(.1*beta(1, .25)**2/(24*PI**2))*mp))
        o["effect"] = [loop_effect(1e-14, a) for a in (3e-21, 1e-20, 1.5e-20, 2e-20, 3e-20)]+[loop_effect(1.3e-13, a*13) for a in (1e-20, 3e-20)]
        # residual mass and the counterterm
        o["residual_mass"] = []
        for mc, al in ((1e-14, 2.4e-23), (1e-14, 2e-20), (3.6e-14, 1e-21), (1.3e-13, 1.85e-24), (1.3e-13, 1.85e-21)):
            y = yuk(al); r = {str(b): y*b*MGEV(mc)/2/PI for b in (.1, .25, .45)}; H0 = 1.44e-42; o["residual_mass"].append(dict(m=mc, alpha=al, y=y, m_res_GeV=r, m_res_over_m={k: v/MGEV(mc) for k, v in r.items()}, m_res_over_H0={k: v/H0 for k, v in r.items()}))
        # jump of A at phi=P: delta from about 0 to sqrt(C) chi_0
        C = 185.; J_ = []
        for mc, al in ((1e-14, 2e-20), (1.3e-13, 1.85e-21)):
            y = yuk(al); d = sqrt(C)*.5; Me = y*d; f = 2*.25*MPLU(mc)/y; J_.append(dict(m=mc, alpha=al, delta_after=d, N_mass_after_GeV=Me*MP, over_H_bounce=Me/UPL*math.sqrt(3.)*2, loop_energy_over_rho_bounce=Me**4/16/PI**2*2*math.log(d*y/MPLU(mc))/UPL**2, N_energy_times_width2_over_rho=2*(y*d)**2/(2*PI**2)*1., D_f_GeV=f*MP, D_deltadot_over_f2_for_step_width_1=sqrt(2)*d*UPL/f**2, D_deltadot_over_f2_at_first_oscillation=MPLU(mc)*.5/f**2, D_largest_adiabatic_correction=(MPLU(mc)*.5/f**2)**2/6/PI**2))
        o["jump_of_A"] = J_
        # gravitational production of N with mass y delta_0 before the oscillations: n=0.01 M^3 at H=M, a^-3 ~ H in kination, energy y delta_0 n at H=m
        o["heavy_N_from_expansion_over_chi_energy_upper_estimate"] = [.02*yuk(al)**3*.5/MPLU(mc) for mc, al in ((1e-14, 2e-20), (1.3e-13, 1.85e-21))]
        save("d6_loop.json", o); print(json.dumps(slim(o)))
    else:
        mc, al = map(float, sys.argv[2:4]); fit = sys.argv[4]; J = joint(mc, al, fit); print("joint", J.P, J.C, J.nr-J.N0, J.k2()/J.H0, flush=True)
        r = residual(J, [float(x) for x in sys.argv[5].split(",")]); fn = os.path.join(HERE, "d6_residual_%s.json" % part); json.dump(slim(dict(m=mc, alpha=al, fit=fit, k2_H0=J.k2()/J.H0, own_vacuum_spread=(J.noise_setup(), J.spread("closed")["vac"])[1], rows=r)), open(fn, "w"), indent=0)
