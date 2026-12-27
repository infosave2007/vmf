"""Start of the own N-body runs: Gaussian field with the spectrum of E2 s1_spectrum.json, second order displacements, sphere cut from a cube, physical coordinates. argv: out n npm seed a_start noise_grid point"""
import sys, os, json, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(os.environ["UNI_SCRATCH"], "work_verify_e_rem")
def spec(i):
    o = json.load(open(os.path.join(HERE, "..", "E2_remnants", "s1_spectrum.json")))[i]; k = np.array(o["k_over_ko"]); y = np.array(o["rms_per_lnk_scaled_to_first_collapse"]["0"]); s = k > .03; k, y = k[s], y[s]; lk, ly = np.log(k), np.log(y+1e-9); sl = (ly[2]-ly[0])/(lk[2]-lk[0])
    f = lambda q: np.exp(np.where(np.log(q) < lk[0], ly[0]+sl*(np.log(q)-lk[0]), np.interp(np.log(q), lk, ly)))
    g = np.geomspace(1e-3, 20, 6000); w = lambda x: np.where(x < .01, 1-x*x/10, 3*(np.sin(x)-x*np.cos(x))/np.maximum(x, 1e-9)**3); M = np.geomspace(.1, 1e6, 700); S = np.array([math.sqrt(np.trapezoid((f(g)*w((3*m/4/math.pi)**(1/3)*g))**2, np.log(g))) for m in M]); n = 1.686/S.max(); S *= n; M1 = M[np.where(S > .5*S.max())[0][-1]]
    return (lambda q: n*f(q)), M1, M, S, n, o
def make(n, npm, seed, a, ng, ip):
    f, M1, *_ = spec(ip); L = (n**3*M1/npm)**(1/3); w = np.fft.rfftn(np.random.default_rng(seed).standard_normal((ng,)*3))/ng**1.5
    if ng != n: h = n//2; i = np.r_[0:h, ng-h:ng]; w = w[np.ix_(i, i, np.arange(h+1))]
    q = np.fft.fftfreq(n, 1/n); X, Y, Z = np.meshgrid(q, q, np.arange(n//2+1), indexing="ij"); K = np.sqrt(X*X+Y*Y+Z*Z); K[0, 0, 0] = 1; A = f(2*math.pi/L*K)/np.sqrt(4*math.pi*K**3); A[K >= n/2] = 0; A[0, 0, 0] = 0; d = w*A*n**3*a; tp = 2*math.pi; k = [X*tp, Y*tp, Z*tp]; k2 = (K*tp)**2; inv = lambda z: np.fft.irfftn(z, s=(n,)*3, axes=(0, 1, 2))
    p1 = [inv(1j*c*d/k2) for c in k]; T = lambda i, j: inv(k[i]*k[j]/k2*d); xx, yy, zz = T(0, 0), T(1, 1), T(2, 2); s = xx*yy+xx*zz+yy*zz-T(0, 1)**2-T(0, 2)**2-T(1, 2)**2; s = np.fft.rfftn(s); s[0, 0, 0] = 0; p2 = [inv(1j*c*s/k2)*(3/7) for c in k]          # delta=-div psi; psi1=i k d/k^2; psi2=D2 grad(...), D2=-3/7 D^2, d2: laplace phi2=s -> grad phi2=-i k s/k^2 -> psi2=+3/7 i k s/k^2
    g = (np.arange(n)+.5)/n-.5; Q = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3); P1 = np.stack([c.ravel() for c in p1], -1); P2 = np.stack([c.ravel() for c in p2], -1); c = (Q**2).sum(1) < .25; H = a**-1.5; x = a*(Q+P1+P2)[c]; v = H*x+a*H*(P1+2*P2)[c]; return x, v, Q[c], L, M1, float(d.std())
if __name__ == "__main__":
    out, n, npm, seed, a, ng, ip = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]); x, v, Q, L, M1, sd = make(n, npm, seed, a, ng, ip); mp = 3/8/math.pi/n**3; R1 = (3*M1/4/math.pi/178)**(1/3)/L
    np.concatenate([[len(x), mp, 2/3*a**1.5], x.ravel(), v.ravel()]).tofile(os.path.join(W, out+".bin")); np.save(os.path.join(W, out+"_q.npy"), np.sqrt((Q**2).sum(1)).astype(np.float32)); m = dict(name=out, n=n, npm=npm, seed=seed, a_start=a, noise_grid=ng, point=ip, N=len(x), L_ko=L, M1=M1, R1=R1, M1_mass=npm*mp); json.dump(m, open(os.path.join(W, out+"_meta.json"), "w")); print(m, "eps30 %.6g" % (R1/30))
