"""Force test against an Ewald sum: random and clustered sets."""
from sim import *
def ewald(x, xs):
    al = 4.; out = np.zeros((len(xs), 3)); r = np.arange(-1, 2); nn = np.array(np.meshgrid(r, r, r)).reshape(3, -1).T; h = np.arange(-6, 7); hh = np.array(np.meshgrid(h, h, h)).reshape(3, -1).T; hh = hh[(hh**2).sum(1) > 0]; h2 = (hh**2).sum(1); hh = hh[h2 <= 40]; h2 = h2[h2 <= 40]
    c = 4*math.pi*np.exp(-math.pi**2*h2/al**2)/(2*math.pi*h2)
    for i, y in enumerate(xs):
        d = x-y; d -= np.rint(d)
        for n in nn: q = d+n; r_ = np.sqrt((q**2).sum(1)); ok = r_ > 1e-12; q, r_ = q[ok], r_[ok]; out[i] += (q*((erfc(al*r_)+2*al*r_/math.sqrt(math.pi)*np.exp(-(al*r_)**2))/r_**3)[:, None]).sum(0)
        ph = 2*math.pi*hh@d.T; out[i] += (hh*(c*np.sin(ph).sum(1))[:, None]).sum(0)
    return out*1.5/(4*math.pi)/len(x)
res = {}; EW = {}
for name, n in (("random", 16), ("clustered", 24)):
    rng = np.random.default_rng(1); N = n**3; x = rng.random((N, 3))
    if name == "clustered": c = rng.random((20, 3)); x = (c[rng.integers(0, 20, N)]+.02*rng.standard_t(2, (N, 3))) % 1.
    for th in (.3, .5, .7):
        S = Sim(x.copy(), np.zeros((N, 3)), 1., 1e-7, theta=th); C.force(0, c_d(1e-7), c_d(th)); X, P, I = S.arr(); P[:] = 0; C.pmkick(F(S.phi), S.ng, c_d(1.)); A = np.ctypeslib.as_array(C.pa(), shape=(3*N,)).reshape(N, 3)+P; o = np.argsort(I); X, A = X[o].copy(), A[o]; j = np.arange(0, N, N//80); e = EW.setdefault(name, None); e = ewald(X, X[j]) if e is None else e; EW[name] = e; er = np.linalg.norm(A[j]-e, axis=1)/np.linalg.norm(e, axis=1); er2 = np.linalg.norm(A[j]-e, axis=1)/np.sqrt((e**2).sum(1).mean()); res["%s theta %g" % (name, th)] = dict(median=float(np.median(er)), p90=float(np.quantile(er, .9)), rms_over_rms=float(np.sqrt(np.mean(er2**2)))); print(name, th, res["%s theta %g" % (name, th)], S.fiterr)
json.dump(res, open(os.path.join(HERE, "t1_force.json"), "w"), indent=0)
