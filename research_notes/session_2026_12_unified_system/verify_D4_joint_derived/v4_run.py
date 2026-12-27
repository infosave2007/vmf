"""V4 tables: allowed M_N and U^2 per flavour at the claimed corners, centre, beyond the edges; shift of chi_0 per unit asymmetry over the allowed box. argv: part"""
from v4_limits import *
from multiprocessing import Pool
L2 = json.load(open(os.path.join(ROOT, "D2_fermion_limits", "l2_limits.json"))); MG = np.array(L2["M_GeV"])
def lab2(f, M):
    if M <= 1.5: return lab(f, M)
    y = np.array([1e-2 if (x is None or x != x) else x for x in L2[f]["limit"]]); return float(np.exp(np.interp(math.log(M), np.log(MG), np.log(y))))
def box(m, al, f, mun, n=22, Mtop=4.):
    """mun: mass needed for the scatter limit, H_0 at the release, for the fit with the largest need. Rows: M, U2 low from decay chain, U2 low from scatter, U2 high, widest free decades"""
    mG = m*UNIT; gd = al*mG/GM; rows = []
    if gd < 1.003: return []
    for M in np.geomspace(.45, min(.4499*mG, Mtop), n):
        M = float(M); g = need(gd, mG/2/M)
        if g is None: continue
        a = g*GM/vw.width(M, f); s = mun(M, f); hi = lab2(f, M); lo = max(a, s); ex = sn(f, M); w = math.log10(hi/lo); seg = (lo, hi)
        if ex: c = [(lo, min(hi, ex[0])), (max(lo, ex[1]), hi)]; seg = max(c, key=lambda z: z[1]/z[0]); w = math.log10(seg[1]/seg[0])
        rows.append(dict(M=M, U2_chain=a, U2_scatter=s, U2=seg, decades=w, loop=loop(m, al, M), block=blocking(m, al, M)))
    return rows
def factor(rows):
    ok = [r["decades"] >= 1 and abs(r["loop"]) < .1 and r["block"] < .1 for r in rows]; b = (1., None); i = 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j+1 < len(ok) and ok[j+1]: j += 1
            if rows[j]["M"]/rows[i]["M"] > b[0]: b = (rows[j]["M"]/rows[i]["M"], (rows[i]["M"], rows[j]["M"]))
            i = j+1
        else: i += 1
    return b
NEED = {}                                                    # filled from v1_need.json: ln m, mass needed
def mn(m):
    d = json.load(open(os.path.join(HERE, "v1_need.json"))); x = np.log([r["m"] for r in d]); y = np.log([r["mu0"] for r in d]); i = np.argsort(x); return math.exp(np.interp(math.log(m), x[i], y[i]))
def job(a):
    m, al, f = a; mu0 = mn(m); hub = .675*H100               # mass at the release scaled to today: mu0=mu exp(1.5 dN), largest of the fits
    def mun(M, fl): S = sum(w*x*1e-9 for w, x in zip(W[fl], MI)); u = 2*y_of(m, al, M)**2/M**2*112*HC3*S/hub**2; return mu0**2/u
    r = box(m, al, f, mun); return dict(m=m, m_GeV=m*UNIT, alpha=al, flavour=f, factor=factor(r), rows=r[::3])
if __name__ == "__main__":
    P = dict(corners=[(1e-14, 2.5e-23), (1e-14, 1.7e-20), (3e-13, 6.5e-22), (1e-11, 2.5e-23), (1e-11, 1.7e-20)], beyond=[(7.5e-15, 1e-21), (8.1e-15, 1e-21), (8.4e-15, 1e-21), (9e-15, 1e-21), (1e-14, 2.3e-23), (1e-14, 1.9e-20), (1e-14, 2.2e-20), (1e-14, 3e-20), (3e-11, 1.7e-20), (3e-11, 1e-24), (3e-11, 1e-23)])[sys.argv[1]]
    with Pool(int(os.environ.get("NP", "2"))) as p: o = p.map(job, [(*x, f) for x in P for f in ("tau", "mu", "e")])
    json.dump(o, open(os.path.join(HERE, "v4_%s.json" % sys.argv[1]), "w"), indent=0, default=float)
    for r in o: print("%.4g GeV %.2g %s" % (r["m_GeV"], r["alpha"], r["flavour"]), "factor %.2f" % r["factor"][0], r["factor"][1] and [round(x, 3) for x in r["factor"][1]], [("%.2f" % q["M"], "%.1e" % q["U2_chain"], "%.1e" % q["U2_scatter"], "%.1e" % q["U2"][1], "%.1f" % q["decades"]) for q in r["rows"][::2]])
