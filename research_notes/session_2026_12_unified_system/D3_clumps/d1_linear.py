"""Linear growth of delta chi with metric: resolved field from superhorizon isocurvature to H=m/XH, then averaged fluid with quantum pressure to the decay.
Newtonian gauge, phi and radiation as fluids (w=1 and 1/3). Output: density contrast per unit initial delta chi/chi_0, sigma(M), nonlinear epoch and scale."""
from dlib import *
from multiprocessing import Pool
R3P = math.sqrt(6)
def table(d):
    A = d["A"]; N = A[:, 0]; lH = np.log(A[:, 2]); s = lambda y: CubicSpline(N, y)
    # numerical derivative of ln H from the density law is replaced by Hdot=-(rho+p)/2: averaged over chi oscillations this is what the metric sees
    return dict(N=N, H=lambda x: math.exp(np.interp(x, N, lH)), Ok=lambda x: np.interp(x, N, A[:, 3]), Or=lambda x: np.interp(x, N, A[:, 4]), Oc=lambda x: np.interp(x, N, A[:, 5]), m=lambda x: np.interp(x, N, A[:, 1]), A=A)
def mode(d, T, k, XH=40., nout=400, Nstart=None):
    """unit initial delta chi / chi_0"""
    m = d["m"]; A = d["A"]; N = T["N"]; ih = np.argmax((A[:, 1] > .999*m) & (A[:, 2] < m/XH)); Nh = N[ih]; N0 = Nstart or 4.5
    # stage 1: chi background and perturbation in units of chi_0; background phi, radiation from the table (rho_i known)
    lrk = CubicSpline(N, np.log(A[:, 8]*np.maximum(A[:, 3], 1e-300))); lrr = CubicSpline(N, np.log(A[:, 8]*np.maximum(A[:, 4], 1e-300))); c0 = .5
    def bgd(x, c, w):
        a3 = math.exp(3*x); mm = float(np.interp(x, N, A[:, 1])); rk, rr = math.exp(lrk(x)), math.exp(lrr(x)); rho = rk+rr+(w*w+mm*mm*c*c)/2; return mm, rk, rr, math.sqrt(rho*(1-min(rho, .5))/3)
    def f(x, y):
        c, w, u, p, Ph, dk, vk, dr, vr = y; mm, rk, rr, H = bgd(x, c, w); kp = k*math.exp(-x)/H; k_a = k*math.exp(-x)
        dPh = -Ph+(w*u/2+(2*rk*vk+4/3*rr*vr)/2/k_a)/H      # Phidot+H Phi=(rho+p)v a/(2k)+chidot dchi/2
        return [w/H, -3*w-mm*mm*c/H, p/H, -3*p-(k_a**2+mm*mm)*u/H+4*w*dPh-2*mm*mm*c*Ph/H, dPh, -2*(kp*vk-3*dPh), 2*vk+kp*(dk/2+Ph), -4/3*(kp*vr-3*dPh), kp*(dr/4+Ph)]
    i0 = np.argmin(abs(N-N0)); cc, H00 = c0, None
    y0 = [c0, 0., c0, 0., 0., 0., 0., 0., 0.]; r = solve_ivp(f, (N0, Nh), y0, method="DOP853", rtol=1e-8, atol=1e-11); c, w, u, p, Ph, dk, vk, dr, vr = r.y[:, -1]
    z0 = complex(c, w/m); z1 = complex(u, p/m); q = z1/z0; dl, th = 2*q.real, q.imag; v = -k*th/m*math.exp(-Nh)     # delta/2+i theta
    Oc = (w*w+m*m*c*c)/2; e = lambda x: math.exp(-x)
    H, Ok, Or, Ocf = T["H"], T["Ok"], T["Or"], T["Oc"]
    def g(x, y):
        dc, vc, Ph, dk, vk, dr, vr = y; h = H(x); kp = k*math.exp(-x)/h; cs = (k*math.exp(-x)/2/m)**2; cs = cs/(1+cs); a, b, cx = Ok(x), Or(x), Ocf(x)
        dPh = -Ph+1.5*(cx*vc+2*a*vk+4/3*b*vr)/kp; return [-(kp*vc-3*dPh), -vc+kp*(cs*dc+Ph), dPh, -2*(kp*vk-3*dPh), 2*vk+kp*(dk/2+Ph), -4/3*(kp*vr-3*dPh), kp*(dr/4+Ph)]
    Ne = N[np.where(A[:, 5] > .5)[0][-1]]; xs = np.linspace(Nh, Ne, nout)
    # phi and radiation oscillations below the horizon are irrelevant after domination: cut them off when kp>300 by freezing the fluids
    def g2(x, y): z = g(x, y); kp = k*math.exp(-x)/H(x); return z if kp < 200 else reduced(x, y)
    def reduced(x, y):
        dc, vc, Ph, dk, vk, dr, vr = y; h = H(x); kp = k*math.exp(-x)/h; cs = (k*math.exp(-x)/2/m)**2; cs = cs/(1+cs); P = -1.5*Ocf(x)*dc/kp**2; return [-kp*vc, -vc+kp*(cs*dc+P), (P-Ph)*10, -10*dk, -10*vk, -10*dr, -10*vr]
    s = solve_ivp(g2, (Nh, Ne), [dl, v, Ph, dk, vk, dr, vr], method="LSODA", rtol=1e-7, atol=1e-11, t_eval=xs, max_step=.2); return xs, s.y[0], s.y[2], Nh, dl
def run(p):
    m, lab, al = p; d = hist(m, al); q = power(m, alphas(m)["mid"]); T = table(d); ko = q["ko"]; ks = np.concatenate([np.geomspace(ko*3e-8, ko/30, 14)[:-1], np.geomspace(ko/30, ko*20, 34)]); D = []; F = []
    for k in ks: xs, dc, Ph, Nh, d0 = mode(d, T, k); D.append(dc); F.append(Ph[-1])
    D = np.array(D); lP = np.interp(np.log(ks), np.log(q["k"]), np.log(q["P"])); S = np.exp(lP/2)/.5           # rms of delta chi/chi_0 per ln k
    out = dict(m=m, label=lab, alpha=al, k=ks, N=xs, D=D*S[:, None], S=S, ko=ko, H=np.array([T["H"](x) for x in xs]), rho=np.interp(xs, T["N"], d["A"][:, 8]), Oc=T["Oc"](xs), Mpc=d["Mpc"], Nh=Nh, PhiEnd=np.array(F)*S); pickle.dump(out, open(os.path.join(W, "l_%g_%s.pkl" % (m, lab)), "wb")); return out
def tests():
    d = hist(1e-13*.36, alphas(3.6e-14)["mid"]) if 0 else hist(1e-14, alphas(1e-14)["mid"]); T = table(d); ko = power(1e-14, alphas(1e-14)["mid"])["ko"]; o = {}
    for x in (.01, .1, .5, 2.):
        r = {"%g_%g" % (XH, Ns): mode(d, T, ko*x, XH=XH, Nstart=Ns)[1][-1] for XH, Ns in ((40, 4.5), (15, 4.5), (100, 4.5), (40, 6.))}; o["%g" % x] = r; print(x, r, flush=True)
    return o
if __name__ == "__main__":
    if sys.argv[1:] == ["test"]: json.dump(tests(), open(os.path.join(D3, "d1_test.json"), "w"), indent=0, default=float); sys.exit()
    with Pool(2) as p:
        for o in p.imap(run, PTS): j = np.argmax(abs(o["D"]), axis=0)[-1]; print(o["m"], o["label"], "Nend", o["N"][-1], "peak k/ko", o["k"][j]/o["ko"], "D", o["D"][j, -1], flush=True)
