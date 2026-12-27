"""Analysis of the own runs. Share of the mass (particles that started inside 0.85 of the sphere radius) above fixed physical densities, two density estimates (32nd neighbour; 64 neighbours mean), clumps by linking dense particles, retention, clump mass table for v3_decay. argv: run names"""
import os, sys, json, math, glob, numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(os.environ["UNI_SCRATCH"], "work_verify_e_rem"); R0 = 178*3/8/math.pi; J = {"0": 0., "2.3": math.log(10), "4.61": math.log(100), "-3": -3., "-6": -6., "-9": -9.}
def load(f): d = np.fromfile(f); N = int(d[0]); return N, d[1], d[2], d[3:3+3*N].reshape(N, 3), d[3+3*N:3+6*N].reshape(N, 3)
out = {}
fo = os.path.join(HERE, "v1_shares.json")
if os.path.exists(fo): out = json.load(open(fo))
for nm in (sys.argv[1:] if __name__ == "__main__" else []):
    b = nm.split("_")[0]; me = json.load(open(os.path.join(W, b+"_meta.json"))) if os.path.exists(os.path.join(W, b+"_meta.json")) else json.load(open(os.path.join(W, nm+"_meta.json"))); q0 = np.load(os.path.join(W, me["name"]+"_q.npy")); inn = q0 < .425; res = {}; prev = {}
    for f in sorted(glob.glob(os.path.join(W, nm+"_[-0-9]*.bin")), key=lambda f: float(f[:-4].split("_")[-1])):
        la = float(f[:-4].split("_")[-1]); N, mp, t, x, v = load(f); T = cKDTree(x); r = np.concatenate([T.query(x[i:i+100000], k=33, workers=1)[0][:, [16, 32]] for i in range(0, N, 100000)]); rho = 32*mp/(4*math.pi/3*r[:, 1]**3)/R0; r16 = 16*mp/(4*math.pi/3*r[:, 0]**3)/R0; o = dict(share={}, share16={}, patches={}, bins=[])
        for k, z in J.items():
            if z < -3*la-2: continue
            th = math.exp(z); s = rho > th; o["share"][k] = float(s[inn].mean()); o["share16"][k] = float((r16 > th)[inn].mean()); i = np.where(s)[0]
            if len(i) < 100: continue
            y = x[i]; pr = cKDTree(y).query_pairs((mp/(R0*th))**(1/3)*.8, output_type="ndarray"); lab = connected_components(coo_matrix((np.ones(len(pr), np.int8), (pr[:, 0], pr[:, 1])), shape=(len(i),)*2), directed=False)[1]; c = np.bincount(lab); m = c[lab]/me["npm"]; w = inn[i]; md = 1/np.mean(1/rho[i]); e = np.geomspace(1e-3, 1e4, 29); h = np.histogram(m[w], e)[0]/inn.sum()
            o["patches"][k] = dict(over_60=float((c[lab][w] >= 60).sum()/inn.sum()), median_M=float(np.median(m)), M95=float(np.quantile(m, .95)), largest=float(m.max()), mean_density_ratio=float(md/th))
            o["bins"] += [dict(ln_rho=z+math.log(md/th), M=float(math.sqrt(e[a]*e[a+1])), share=float(h[a]), group=k) for a in range(28) if h[a] > 0 and e[a+1]*me["npm"] >= 60]
        d = rho > 1; o["kept_from"] = {k: float((d & p)[inn].sum()/max(p[inn].sum(), 1)) for k, p in prev.items()}; prev["%.2f" % la] = d; res["%.2f" % la] = o; print(nm, la, {k: round(z, 4) for k, z in o["share"].items()}, "16nn", round(o["share16"]["0"], 4), {k: (round(z["over_60"], 3), round(z["median_M"], 2), round(z["M95"], 1), round(z["largest"], 1)) for k, z in o["patches"].items()}, "kept", {k: round(z, 2) for k, z in o["kept_from"].items()}, flush=True)
    out[nm] = dict(meta=me, snaps=res); json.dump(out, open(fo, "w"), default=lambda z: float("%.5g" % z))
