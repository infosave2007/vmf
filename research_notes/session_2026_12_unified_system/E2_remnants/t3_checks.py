"""Tests of a run: growth of the lowest modes against (a/ai), friends-of-friends mass function against Press-Schechter and Sheth-Tormen with sigma(M) of the model, energy equation. argv: run names"""
from an import *
def lin(sp, n, L, seed, ns):
    """realised linear power of the lowest modes at a=1, same random numbers as the start"""
    rng = np.random.default_rng(seed); w = sf.rfftn(rng.standard_normal((ns,)*3).astype(np.float32))/ns**1.5; k = sf.fftfreq(ns, 1/ns); kz = np.arange(ns//2+1); K = np.sqrt(k[:, None, None]**2+k[None, :, None]**2+kz**2); q = np.where(K == 0, 1, K); amp = sp.rms(np.clip(2*math.pi/L*q, sp.k[0], sp.k[-1]))/np.sqrt(4*math.pi*q**3); W = np.where((kz > 0) & (kz < ns//2), 2., 1.)*np.ones_like(K); P = np.abs(w*amp)**2; b = np.arange(.5, 12.5); i = np.digitize(K, b); return np.array([float((P*W)[i == s].sum()/W[i == s].sum()) for s in range(1, len(b))])
o = {}
for nm in sys.argv[1:]:
    R = json.load(open(os.path.join(WK, "run_%s.json" % nm))); m = R["meta"]; ar = dict(z.split("=") for z in m["args"][6:]); sp = Spec(m["point"]); n = m["n"]; P0 = lin(sp, n, m["L_ko"], m["seed"], int(ar.get("nseed", n))); q = dict(growth={}, mf={}, layzer=layzer(R["E"]))
    for f in sorted(glob.glob(os.path.join(WK, "snap_%s_*.npz" % nm)), key=lambda f: float(f[:-4].split("_")[-1])):
        z = np.load(f); a = float(z["a"]); x = z["x"].astype(float); x[x >= 1] = 0
        if a < 1.7: q["growth"]["%.3f" % a] = [round(math.sqrt(p/p0)/a, 4) for p, p0 in zip(pk(x), P0)][:5]
    A = json.load(open(os.path.join(WK, "an_%s.json" % nm)))
    for s in A["snaps"]:
        a = math.exp(s["ln_a"])
        if min(abs(s["ln_a"]-v) for v in (0, 1, 1.5, 2, 3)) > .02: continue
        e = np.array(s["fof"]["edges"]); h = s["fof"]["mass_share"]; r = []
        nu = 1.686/a/sp.sig(e*sp.M1); F = lambda z: math.erfc(z/math.sqrt(2)); g = np.geomspace(1e-3, 50, 8000); st = .3222*np.sqrt(2*.707/math.pi)*(1+(.707*g*g)**-.3)*np.exp(-.707*g*g/2); C_ = np.concatenate([[0], np.cumsum((st[1:]+st[:-1])/2*np.diff(g))]); FS = lambda z: 1-np.interp(z, g, C_)/C_[-1]
        for i in range(0, len(e)-3, 3): r.append(dict(M=float(math.sqrt(e[i]*e[i+3])), sim=float(sum(h[i:i+3])), PS=F(nu[i])-F(nu[i+3]), ST=float(FS(nu[i])-FS(nu[i+3]))))
        q["mf"]["%.2f" % s["ln_a"]] = [v for v in r if v["PS"] > 1e-4]
    o[nm] = q; print(nm, "growth", q["growth"]); print("  LI", [(round(v["a"], 2), round(v["error_over_aW"], 4)) for v in q["layzer"]][::3])
    for k, v in q["mf"].items(): print("  ln a", k, [("%.2g" % z["M"], "%.3f %.3f %.3f" % (z["sim"], z["PS"], z["ST"])) for z in v])
fn = os.path.join(HERE, "t3_checks.json"); d = json.load(open(fn)) if os.path.exists(fn) else {}; d.update(o); json.dump(d, open(fn, "w"))
