"""Own background (stiff fluid + radiation + chi, start values at N=4.5 from the table of D3, then own integration) and own scale of the first halos: first collapse, H/m, mass, radius, velocity, y delta/m, linear growth of an Einstein-de Sitter comparison. Compared with s1_spectrum.json."""
import os, json, math, pickle, numpy as np
from scipy.integrate import solve_ivp
from v1_ics import spec, HERE
L = os.path.join(os.environ["UNI_SCRATCH"], "work_e_rem", "lin"); out = []; MP = 2.435e18; UN = 2.2e16**2/MP; G_ = 1.782662e-24
for i, (m, al) in enumerate(((1e-14, 7.2e-22), (3e-13, 6.5e-22), (1e-11, 6.5e-22))):
    A = pickle.load(open(os.path.join(L, "h_%g_%.4g.pkl" % (m, al)), "rb"))["A"]; j = int(np.argmin(abs(A[:, 0]-4.5))); n0 = A[j, 0]; rk0, rr0, c0 = A[j, 3]*A[j, 8], A[j, 4]*A[j, 8], A[j, 7]
    H = lambda n, c, w: math.sqrt((rk0*math.exp(-6*(n-n0))+rr0*math.exp(-4*(n-n0))+(w*w+m*m*c*c)/2)/3)
    s = solve_ivp(lambda n, y: [y[1]/H(n, *y), -3*y[1]-m*m*y[0]/H(n, *y)], (n0, 14.5), [c0, 0.], method="DOP853", rtol=1e-10, atol=[1e-12, 1e-12*m], events=lambda n, y: H(n, *y)-m/100, dense_output=True)
    n1 = float(s.t_events[0][0]); c, w = s.y_events[0][0]; rc = lambda n: (w*w+m*m*c*c)/2*math.exp(-3*(n-n1)); P = json.load(open(os.path.join(HERE, "..", "E2_remnants", "s1_spectrum.json")))[i]; nf = P["N_first"]
    rk, rr = rk0*math.exp(-6*(nf-n0)), rr0*math.exp(-4*(nf-n0)); Hf = math.sqrt((rk+rr+rc(nf))/3); g = np.linspace(n1-3, nf, 20000); q = lambda x: rc(x) if x > n1 else (s.sol(x)[1]**2+(m*s.sol(x)[0])**2)/2; X = np.array([q(x)/(q(x)+rk0*math.exp(-6*(x-n0))+rr0*math.exp(-4*(x-n0))) for x in g]); nd = float(g[np.argmax(X > .5)])
    f, M1, M, S, nrm, o = spec(i); ko = P["ko"]; rhoc = rc(nf); M_ = M1*rhoc*(ko*math.exp(-nf))**-3; Mg = M_*MP**2/UN*G_ ; R = (3*M_/4/math.pi/178/rhoc)**(1/3); v = math.sqrt(M_/8/math.pi/R); y = math.sqrt(8*math.pi*al/math.sqrt(.75)); gg = y*math.sqrt(2*178*rhoc)*MP/UN/m**2*(UN/MP)**1
    # y delta/m: delta in M_Pl, m in units UN: (y delta M_Pl)/(m UN)
    gg = y*math.sqrt(2*178*rhoc)/m*MP/(m*UN)
    out.append(dict(m_GeV=m*UN, N_dom=nd, first=nf-nd, H_first_over_m=Hf/m, H_ratio_to_E2=Hf/m/P["H_first_over_m"], M1_g=Mg, M1_ratio=Mg/P["M1_g"], R1_m=R*m, R_ratio=R*m/P["R1_m"], v=v, v_ratio=v/P["v1"], g1=gg, g_ratio=gg/P["y_delta_over_m_1"], sigma_norm_factor=nrm, mvR=v*R*m)); print({k: (float("%.4g" % x)) for k, x in out[-1].items()})
json.dump(out, open(os.path.join(HERE, "v2_scale.json"), "w"), indent=0, default=float)
