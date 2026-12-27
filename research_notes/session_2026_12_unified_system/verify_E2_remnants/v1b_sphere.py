"""Largest dense clumps measured by spheres instead of linking: around density peaks, mass inside the radius where the mean density falls to a threshold (rho_0 and rho_0 e^-1.5, e^-4). Also the mass share by spheres. argv: run_lna"""
import sys, os, json, math, numpy as np
from scipy.spatial import cKDTree
from v1_an import load, R0, W, HERE
f = sys.argv[1]; N, mp, t, x, v = load(os.path.join(W, f+".bin")); me = json.load(open(os.path.join(W, f.split("_")[0]+"_meta.json"))); T = cKDTree(x); d = T.query(x, k=33)[0][:, 32]; o = {}
for k, th in (("0", 1.), ("-1.5", math.exp(-1.5)), ("-4", math.exp(-4.))):
    used = np.zeros(N, bool); M = []
    for i in np.argsort(d)[:N//3]:
        if used[i] or 32*mp/(4*math.pi/3*d[i]**3) < th*R0: continue
        r = 3*d[i]
        for _ in range(12):
            j = np.array(T.query_ball_point(x[i], r)); q = np.sort(np.linalg.norm(x[j]-x[i], axis=1)); m = np.arange(1, len(q)+1)*mp; ok = m/(4*math.pi/3*np.maximum(q, 1e-9)**3) > th*R0; ok[:32] = True; n = int(np.where(ok)[0][-1])+1
            if n < len(q): break
            r *= 1.6
        w = j[np.linalg.norm(x[j]-x[i], axis=1) <= q[n-1]]; M.append(float((~used[w]).sum()/me["npm"])); used[w] = True
    M = np.array(M); s = np.sort(M)[::-1]; o[k] = dict(largest=[round(z, 2) for z in s[:8]], share=float(used.mean()), share_above={str(z): float(M[M > z].sum()*me["npm"]/N) for z in (.1, 1, 3, 10, 30)})
    print(f, k, o[k], flush=True)
fn = os.path.join(HERE, "v1b_sphere.json"); D = json.load(open(fn)) if os.path.exists(fn) else {}; D[f] = o; json.dump(D, open(fn, "w"), indent=0)
