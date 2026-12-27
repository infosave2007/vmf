"""Linear growth of chi with an own background (verify_C4 own.py: X, R, kinetic energy at the start of oscillations).
Stage 1: free field chi_k against chi_0 to H=m/40 (no metric). Stage 2: synchronous gauge, three fluids (chi with quantum pressure, radiation w=1/3, phi w=1), isocurvature start. Spectrum: massless() of own.py times 1/chi0^2 for dchi/chi0.
A first version used a matter equation without the other fluids; it is wrong for scales larger than the horizon at domination and was replaced.
First halos: collapse at sigma=1.686 for a sphere holding the first peak scale; virial numbers with 178."""
import sys, os, json, math
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "verify_C4_joint_point"))
from own import *
HERE = os.path.dirname(os.path.abspath(__file__)); u = json.load(open(os.path.join(HERE, "..", "C1_background_quanta", "c2_quanta_shapes.json"))); s_ = u["shapes"]["S1 edge 2, quintic 4 (main)"]["q"]; q0 = lambda C: math.exp(np.interp(math.log(C), np.log(u["C"]), np.log(s_)))
B = {(round(p["m_GeV"], 1), p["label"]): p for p in json.load(open(os.path.join(HERE, "..", "D3_clumps", "d3_halos.json")))["points"]}; out = []
for m, lab, al in ((1e-14, "high", 2.2e-20), (1.3e-13, "low", 1.846e-24), (3.6e-14, "mid", 3.8295e-22)):
    J = Joint("pd_dovekie_d1", m, al, q0, .01545); e = J.ex; r = e["sol"]; X, n0, R0 = e["X"], e["n_osc"], J.R0; M = J.mod(); K2 = r.y[1, 0]**2/2       # rho_k=K2 a^-6 on the plateau
    rk = lambda n: K2*exp(-6*n); rr = lambda n: R0*exp(-4*n); rc = lambda n: X*exp(-3*n); H = lambda n: sqrt((rk(n)+rr(n)+rc(n))/3); G = al*m
    ns = brentq(lambda n: H(n)-m, 0, n0+2); ko = exp(ns)*m                                  # horizon where H=m, H from kination (chi and radiation small there)
    nd = brentq(lambda n: rc(n)-rk(n)-rr(n), 3.5, 60); ne = brentq(lambda n: H(n)-1.*G, nd, 90); nq = brentq(lambda n: H(n)-m/40, 0, 40)
    ks = np.geomspace(ko*1e-6, ko*12, 60); N = np.linspace(nq, ne, 700)
    def D(k):
        def f0(n, y): h = H(n); return [y[1]/h, -3*y[1]-m*m*y[0]/h, y[3]/h, -3*y[3]-(m*m+k*k*exp(-2*n))*y[2]/h]
        y = solve_ivp(f0, (1.5, nq), [.5, 0., .5, 0.], method="DOP853", rtol=1e-9, atol=1e-12).y[:, -1]; q = complex(y[2], y[3]/m)/complex(y[0], y[1]/m); d0 = 2*q.real; th = -k*k*exp(-2*nq)/m/H(nq)*q.imag
        def f(n, y):
            h = H(n); r3 = 3*h*h; a, b, c = rk(n)/r3, rr(n)/r3, rc(n)/r3; lp = -(6*a+4*b+3*c)/2+1; K2_ = (k*exp(-n)/h)**2; hp, dc, tc, dr, tr, dk, tk = y; on = K2_ < 6e3; cs = (k*exp(-n)/2/m)**2
            z = [-(1+lp)*hp-3*(c*dc+(2*b*dr+4*a*dk if on else 0.)), -tc-hp/2, -(1+lp)*tc+K2_*cs*dc]
            return z+([-4/3*(tr+hp/2), -lp*tr+K2_/4*dr, -2*(tk+hp/2), (2-lp)*tk+K2_/2*dk] if on else [0.]*4)
        c0 = rc(nq)/3/H(nq)**2/(1+(k*exp(-nq)/H(nq))**2)          # pure isocurvature start while phi dominates: h=c/2, h'=3c/2, delta_phi=-h, h' from the constraint with zero curvature
        if (k*exp(-nq)/H(nq))**2 > 3: return solve_ivp(f, (nq, ne), [-1.5*rc(nq)/3/H(nq)**2*d0, d0, th, 0., 0., 0., 0.], method="LSODA", rtol=1e-7, atol=1e-10, t_eval=N, max_step=.3).y[1]      # inside the horizon: particular solution of h''=h'-3 Oc delta
        return solve_ivp(f, (nq, ne), [3*(rc(nq)*d0+rk(nq)*(-c0/2*d0)+rr(nq)*(-c0/3*d0))/3/H(nq)**2, d0, th, -c0/3*d0, 0., -c0/2*d0, 0.], method="LSODA", rtol=1e-7, atol=1e-10, t_eval=N, max_step=.3).y[1]
    T = np.array([D(k) for k in ks]); kp = np.geomspace(J.kp, ko*.7, 9); P = np.array([J.massless(k, M) for k in kp])/.25; PS = np.exp(np.interp(np.log(ks), np.log(kp), np.log(P))); A = T*np.sqrt(PS)[:, None]
    lk = np.log(ks); w = lambda R: (lambda x: np.where(x < .02, 1-x*x/10, 3*(np.sin(x)-x*np.cos(x))/x**3))(ks*R)
    sg = lambda R: np.sqrt(np.trapezoid((A*w(R)[:, None])**2, lk, axis=0)); j_ = [int(np.argmin(abs(N-n))) for n in (nd+5, ne)]; print('keq/ko', exp(nd)*H(nd)/ko, 'A/A(ko)', [[round(float(k/ko), 7), *[float('%.2g' % A[i, q]) for q in j_]] for i, k in enumerate(ks)][::6]); pk = np.array([sg(math.pi/ko*z) for z in (.02, .05, .3, 1.)]); top = pk.max(0); j = int(np.argmax(top > 1.686)); jd = int(np.argmin(abs(N-nd)))
    # first halo mass: largest sphere with half of the plateau value at that epoch
    Rs = np.geomspace(.05, 100, 60)*math.pi/ko; s1 = np.array([sg(R)[j] for R in Rs]); R1 = Rs[np.where(s1 > .5*s1.max())[0][-1]]; Mh = 4*math.pi/3*X*R1**3; rho = 178*rc(N[j]); Rv = (3*Mh/4/math.pi/rho)**(1/3); v = sqrt(Mh/8/math.pi/Rv); MG = MP**2/J.unit*1.7827e-24; y = sqrt(8*math.pi*al/sqrt(.75))
    b = B[(round(m*J.unit, 1), lab)]; g = b["generations"][0]; o = dict(m_GeV=m*J.unit, label=lab, dom_efolds=float(ne-nd), first=float(N[j]-nd), to_decay=float(ne-N[j]), contrast_end=float(top[-1]), P_ratio_pivot_to_osc=float(P[0]/P[-1]), P_dchi_pivot=float(P[0]*.25), M_first_g=Mh*MG, v=v, mR=Rv*m, y_delta_over_m=y*sqrt(2*rho)/m/m*MP/J.unit,
        builder=dict(dom_efolds=b["dom_efolds"], first=b["efolds_dom_to_first_clumps"], to_decay=b["efolds_first_clumps_to_decay"], contrast_end=b["sigma_linear_end"], M_first_g=g["M_g"], v=g["v"], mR=g["R_m"], y_delta_over_m=g["y_delta_over_m"])); out.append(o); print(json.dumps(o), flush=True)
json.dump(out, open(os.path.join(HERE, "v3_growth.json"), "w"), indent=0, default=float)
