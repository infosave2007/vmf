"""Analysis of snapshots: local density (32 neighbours), mass share above fixed physical densities, connected dense patches, retention, friends-of-friends mass function, linear growth, energy equation. argv: run names"""
from sim import *
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import glob
LD = np.arange(-15, 9.01, .75)                                                            # ln of density over rho_0=178 rho_m(1)
def knn(x, k=33):
    t = cKDTree(x, boxsize=1.0000001); N = len(x); r = np.empty((N, k-1), np.float32); j = np.empty((N, k-1), np.int32)
    for s in range(0, N, 400000): a, b = t.query(x[s:s+400000], k=k, workers=TH); r[s:s+400000] = a[:, 1:]; j[s:s+400000] = b[:, 1:]
    return r, j
def patches(sel, r, j, link):
    """groups of selected particles linked to neighbours that are selected and closer than link"""
    id_ = np.cumsum(sel)-1; i = np.where(sel)[0]; ok = (r[i] < link) & sel[j[i]]; a, b = np.where(ok); n = len(i); lab = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, id_[j[i][a, b]])), shape=(n, n)), directed=False)[1]; c = np.bincount(lab); return i, lab, c
def snap(fn, meta, prev, fof=True):
    z = np.load(fn); x = z["x"].astype(float); x[x >= 1] = 0; a = float(z["a"]); N = len(x); r, j = knn(x); rho = 32/N/(4*math.pi/3*r[:, 31].astype(float)**3); ld = np.log(rho/178/a**3); npm = meta["npm"]; o = dict(ln_a=math.log(a), N=N)
    o["share"] = [float(np.mean(ld > q)) for q in LD]; sh = {}
    for q in (0., math.log(10), math.log(100), -3., -6., -9., -12.):
        if q < -3*math.log(a)-2.: continue
        s = ld > q
        if s.sum() < 100: continue
        i, lab, c = patches(s, r, j, (1/(N*178*a**3*math.exp(q)))**(1/3)); m = c[lab]; e = np.geomspace(1e-3, 1e4, 29); h = np.histogram(m/npm, e)[0]/N; sh["%.3g" % q] = dict(share=float(s.mean()), in_patches_over_32=float((m >= 32).sum()/N), over_100=float((m >= 100).sum()/N), over_300=float((m >= 300).sum()/N), median_mass_over_M1=float(np.median(m)/npm), mass_hist=[float("%.3g" % v) for v in h], n_patches_32=int((c >= 32).sum()), mean_density_ratio=float(1/np.mean(np.exp(-(ld[i]-q)))))
    o["patches"] = sh; D_ = ld > 0; o["retention"] = [dict(from_ln_a=p[0], kept=float((D_ & p[1]).sum()/max(p[1].sum(), 1))) for p in prev]; prev.append((math.log(a), D_))
    if fof:
        b = .2/N**(1/3); lab = connected_components(coo_matrix((np.ones((r < b).sum(), np.int8), (np.where(r < b)[0], j[r < b])), shape=(N, N)), directed=False)[1]; c = np.bincount(lab); c = c[c >= 32]; e = np.geomspace(32/npm, 1e4, 24); o["fof"] = dict(edges=[float(v) for v in e], mass_share=[float(v) for v in np.histogram(c/npm, e, weights=c)[0]/N], total=float(c.sum()/N), largest=float(c.max()/npm) if len(c) else 0)
    return o
def pk(x, n=128):
    g = np.histogramdd(x, bins=n, range=[(0, 1)]*3)[0]*n**3/len(x)-1; q = sf.rfftn(g)/n**3; k = sf.fftfreq(n, 1/n); kz = np.arange(n//2+1); K = np.sqrt(k[:, None, None]**2+k[None, :, None]**2+kz**2); W = (np.sinc(k/n)[:, None, None]*np.sinc(k/n)[None, :, None]*np.sinc(kz/n)); w = np.where((kz > 0) & (kz < n//2), 2., 1.)*np.ones_like(K); P = np.abs(q/W)**2; b = np.arange(.5, 12.5); i = np.digitize(K, b); return [float((P*w)[i == s].sum()/w[i == s].sum()) for s in range(1, len(b))]
def layzer(E):
    """d[a(T+W)]/da = -T for a softening fixed in comoving units; after a=1 (softening fixed in physical units) the right side is -T+V, V=-(1/2a) sum G m e^2/(r^2+e^2)^1.5"""
    a = np.array([e["a"] for e in E]); T = np.array([e["T"] for e in E]); f = [i for i, e in enumerate(E) if "W" in e]; I = 0.; out = []; t = np.interp
    af = a[f]; W = np.array([E[i]["W"] for i in f]); V = np.array([E[i]["V"] for i in f]); ex = np.where(af > .9999, -V, 0.); G = np.concatenate([[0], np.cumsum((T[1:]+T[:-1])/2*np.diff(a))]); X = np.concatenate([[0], np.cumsum((ex[1:]+ex[:-1])/2*np.diff(af))]); y = af*(T[f]+W)+G[f]+X; return [dict(a=float(p), error_over_aW=float((q-y[0])/(p*w))) for p, q, w in zip(af, y, W)]
if __name__ == "__main__":
    for nm in sys.argv[1:]:
        R = json.load(open(os.path.join(WK, "run_%s.json" % nm))); prev = []; fs = sorted(glob.glob(os.path.join(WK, "snap_%s_*.npz" % nm)), key=lambda f: float(f[:-4].split("_")[-1])); O = []
        fo = os.path.join(WK, "an_%s.json" % nm)
        for f in fs: O.append(snap(f, R["meta"], prev)); q = O[-1]; print(nm, "%.2f" % q["ln_a"], "F0 %.4f F(10) %.4f F(100) %.4f" % tuple(np.interp([0, 2.303, 4.605], LD, q["share"])), {k: (round(v["share"], 4), round(v["over_100"], 4), round(v["median_mass_over_M1"], 2)) for k, v in q["patches"].items()}, "fof", round(q["fof"]["total"], 3), "keep", [round(v["kept"], 3) for v in q["retention"]][::2], flush=True); json.dump(dict(meta=R["meta"], LD=list(LD), snaps=O, layzer=layzer(R["E"]), ticks=R["ticks"], wall=R["wall"]), open(fo, "w"))
