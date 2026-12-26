"""Joint solution of variant C: P (freeze point), B, V_DE, C (A_s), delta (n_s) with the quanta made with that C."""
from cbg import *
from scipy.interpolate import PchipInterpolator, RectBivariateSpline
FITS = fits(); Q1T = json.load(open(HERE/"c1_quanta_test.json"))["q1_tensor_one_polarisation"]
class Trap(Exception): pass
def spec_table(edge=2.):
    """ln P_chi at C=1, E_b=2.2e16 on (P, delta, ln kp); the contraction does not depend on m, alpha, C"""
    f = CACHE/f"spec_{edge}.json"
    if f.exists(): d = json.load(open(f))
    else:
        lk = np.linspace(math.log(1e-29), math.log(1e-20), 10); D = [.006, .0104, .016]; PP = [37., 44., 50.]; T = []
        for P in PP:
            U, I, o, _ = reference_track(P, edge=edge); U.C = 1.
            T.append([[math.log(chi_power(U, I, o, math.exp(k), dl)) for k in lk] for dl in D])
        d = dict(lk=lk.tolist(), D=D, P=PP, T=T); json.dump(d, open(f, "w"))
    T = np.array(d["T"]); D, PP = np.array(d["D"]), np.array(d["P"]); S = [[CubicSpline(d["lk"], t) for t in r] for r in T]
    lag = lambda x, X: np.array([np.prod([(x-X[j])/(X[i]-X[j]) for j in range(3) if j != i]) for i in range(3)])
    def lnP(kp, dl, P): w = np.outer(lag(P, PP), lag(dl, D)); return sum(w[i, j]*S[i][j](math.log(kp)) for i in range(3) for j in range(3))
    return lnP
class Spec:
    def __init__(s, edge=2., E=2.2e16): s.f = spec_table(edge); s.lh = 4*math.log(E/2.2e16)
    def ns(s, kp, dl, P): return 1+(s.f(kp*math.e, dl, P)-s.f(kp/math.e, dl, P))/2
    def solve(s, kp, P): d = brentq(lambda q: s.ns(kp, q, P)-NS, 0., .03, xtol=1e-7); return d, math.exp(s.f(kp, d, P)+s.lh)
def q_of_C(lab):
    d = json.load(open(HERE/"c2_quanta_shapes.json")); f = PchipInterpolator(np.log(d["C"]), np.log(d["shapes"][lab]["q"])); return lambda C: math.exp(float(f(math.log(C))))
GST = lambda T: 106.75 if T > 100 else (61.75 if T > .2 else 10.75)
def T_dec(m, al, E=2.2e16):
    G = al*MASS(m, E); T = 1.
    for _ in range(20): T = math.sqrt(G*MPL)*(math.pi**2*GST(T)/90)**-.25
    return T
def Tmax_m(m, E=2.2e16): return MASS(m, E)
def early(st, P, m, al, R0, chi0, phase, E, shape):
    x0 = vbg.X0(st["h"], E); H0 = math.sqrt(x0*(1-x0)/3)
    U = UC(cde=st["c_de"], d0=st["delta0"], xs=st["x_s_over_x0"]*x0, VDE=1e-3*x0, P=P, m=m, al=al, R0=R0, chi0=chi0, **shape); return U.cyc(phase, chi0, stopH=1e4*H0), x0, H0
def fitP(st, m, al, R0, chi0=.5, phase=1.30907, E=2.2e16, shape={}, P=43.6):
    g = lambda P: early(st, P, m, al, R0, chi0, phase, E, shape)[0]["phi_freeze"]*40/FRZ
    # start above the root: there phi freezes before the mass switches off; a start below can end in a false root with chi switched off
    P = max(P, 52.); a, fa = P, g(P)-P; b = P+fa; hist = []
    for _ in range(25):
        fb = g(b)-b; hist.append(b)
        if abs(fb) < 1e-8: return b
        n = b-fb*(b-a)/(fb-fa); a, fa, b = b, fb, n
        if not 20 < b < 200: raise Trap("P runs away")
    raise Trap("P not converged %g" % fb)
def solve(st, m, al, shape=None, qC=None, spec=None, chi0=.5, E=2.2e16, P=43.6, C=249., n_outer=8, full=True, tune_only=False, R0=None):
    """joint solution; with R0 given, C is not solved for"""
    shape = dict(shape or {}); hb = HB(E); phase = 1.30907; fix = R0 is not None; r = {}; dl = .0104
    for it in range(n_outer):
        r0 = R0 if fix else (qC(C)+2*Q1T)*hb; P = fitP(st, m, al, r0, chi0, phase, E, {**shape, "C": C}, P)
        U, I = vbg.tune(st, Eb=E, chi0=chi0, m=m, al=al, R0=r0, P=P, C=C, fitm=False, phase=phase, dl=dl, **shape)
        o = U.cyc(phase, chi0)
        if o.get("trap"): raise Trap(f"plateau, P={P:.3f}")
        dph = abs(o["phi_end"]-phase); phase = o["phi_end"]
        if fix: 
            if dph < 1e-10: break
            continue
        if it == 0: N1 = dN(U, I, names=("radiation",))["N1"]
        kp = I["H0"]*math.exp(I["N0"])*PIV/(I["h"]/2997.92458); dl, Pc = spec.solve(kp, P); C2 = N1*N1*Pc/AS
        done = abs(C2/C-1) < 1e-6 and dph < 1e-10; C = C2
        if done: break
    I["phase"] = phase; o = U.cyc(phase, chi0); T = T_dec(m, al, E); nb = o["n_end"]; Rt = o["R"]
    r.update(m=m, alpha=al, P=P, C=C if not fix else None, delta=dl if not fix else None, R0_over_hbar=r0/hb, N0=I["N0"], N_cycle=nb, phi_freeze=o["phi_freeze"], m_GeV=MASS(m, E), T_dec_GeV=T, T_dec_over_m=T/MASS(m, E),
             k_l2_next_over_T=9.14e-34*math.exp(nb)/2.348e-4, dNeff_gravitons_max=6.1429*2*Q1T*hb/Rt, iterations=it+1)
    if not tune_only:
        d = dN(U, I, names=("radiation", "today") if full else ("radiation",)); r.update(N1=d["N1"], R_today=d["R_today"], r_shift=-d["dphi_dzeta"]/2/math.sqrt(6), fNL=d["fNL_rad"], S_over_zeta=d["S_over_zeta"])
        if not fix: r["A_s_check"] = d["N1"]**2*Pc/C
    return U, I, o, r
def chain(U, I, n=5):
    p, c, R, M, rows = I["phase"]+.05, U.chi0, 0., 0., []      # start 0.05 away from the attractor
    for _ in range(n):
        o = U.cyc(p, c, R, M)
        if o.get("trap"): rows.append("trap"); break
        rows.append([o["phi_end"], o["phi_freeze"], o["n_end"], o["M"]/o["R"]**.75, o["law_residual_turnaround"], o["law_residual_bounce"]]); p, c, R, M = o["phi_end"], U.Aend, o["R_end"], o["M_end"]
    return rows
def late_check(U, I):
    """Omega_m, z_eq and H0 of the solved cycle against the fit"""
    o = U.cyc(I["phase"], U.chi0, stopH=I["H0"]); N = o["N"]; o2 = U.cyc(I["phase"], U.chi0); om = o2["M"]*math.exp(-3*N)/I["x0"]; r = o2["R"]*math.exp(-4*N)/I["x0"]
    return dict(Omega_m_ratio=om/I["om"], z_eq_ratio=(om/r)/(I["om"]/I["orr"]))
