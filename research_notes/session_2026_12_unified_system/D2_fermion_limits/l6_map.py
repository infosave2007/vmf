"""Allowed M_N and U^2 on (m, alpha). Lower edge of U^2: chain (GN_min table) with the stronger of the two reheating limits; upper edge: laboratory and residual friction."""
import json, os, sys, pickle
from edges import *
from chain import GN_min
from scipy.interpolate import RectBivariateSpline
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); LOGG = np.log(np.array([1.005, 1.02, 1.05, 1.1, 1.2, 1.4, 1.8, 2.5, 4., 8., 20., 60., 200., 1e3])); BO = np.geomspace(1.05, 600, 22)
def cell(a): return GN_min(math.exp(a[0])*GMIN, a[1]) or 1e4
def table():
    f = os.path.join(HERE, "l6_gn_table.json")
    if not os.path.exists(f):
        with Pool(2) as p: t = p.map(cell, [(g, b) for g in LOGG for b in BO])
        json.dump(np.array(t).reshape(len(LOGG), len(BO)).tolist(), open(f, "w"))
    return RectBivariateSpline(LOGG, np.log(BO), np.log(np.array(json.load(open(f)))), kx=1, ky=1)
L = json.load(open(os.path.join(HERE, "l2_limits.json"))); MG = np.array(L["M_GeV"]); FL = ("e", "mu", "tau")
LAB = {f: np.array([np.nan if x is None else x for x in L[f]["limit"]]) for f in FL}
def lab(f, M):
    """no published limit found at this mass: 1e-2 is used"""
    y = np.where(np.isfinite(LAB[f]), LAB[f], 1e-2); return np.exp(np.interp(np.log(M), np.log(MG), np.log(y)))
_S = json.load(open(os.path.join(HERE, "l2b_supernova.json")))
def _sn(f):
    g = "tau" if f == "e" else f; q = [(m, a, b) for m, a, b in zip(_S["M_GeV"], _S[g]["sn_top"], _S[g]["sn_bottom"]) if a and b and m < .65]; return np.array(q).T
SNR = {f: _sn(f) for f in FL}
def usable(f, M, lo, hi, sn):
    """widest free piece of (lo, hi) outside the supernova region: returns its edges"""
    if not sn: return lo, hi
    m, t, b = SNR[f]; ins = (M >= m[0]) & (M <= m[-1]*1.017); T = np.exp(np.interp(np.log(M), np.log(m), np.log(t))); B = np.exp(np.interp(np.log(M), np.log(m), np.log(b))); a1, b1 = np.maximum(lo, T), hi; a2, b2 = lo, np.minimum(hi, B); up = np.log(b1/a1) >= np.log(b2/a2); a = np.where(up, a1, a2); c = np.where(up, b1, b2); return np.where(ins, a, lo), np.where(ins, c, hi)
def noise_tab():
    d = [r for r in json.load(open(os.path.join(HERE, "l5_noise.json"))) if "fail" not in r]; ms = sorted({round(r["m_GeV"], 3) for r in d}); lo, vac = [], []
    for m in ms:
        q = [r for r in d if round(r["m_GeV"], 3) == m]; v = [min(r["res_m"] or 0, r["res_fermi_nu"] or 0) for r in q]; lo.append(min(v)); vac.append(max(r["vacuum"] for r in q))
    return np.array(ms), np.array(lo), np.array(vac)
MS, RES, VAC = noise_tab(); ok = RES > 0
res = lambda m: np.exp(np.interp(math.log(m), np.log(MS[ok]), np.log(RES[ok])))
M_VAC = float(np.exp(np.interp(.05, VAC[np.argsort(VAC)], np.log(MS[np.argsort(VAC)]))))
def band(m, al, f, M, T, o):
    """U^2 lower and upper edge on the array M"""
    g0 = GMIN*max(1, Ghad(m)/GMIN) if o["had"] else GMIN; g = al*m/g0
    if g <= 1.005: return np.full(len(M), 1.), np.full(len(M), 1e-30)
    lo = np.exp(T(np.full(len(M), min(math.log(g), LOGG[-1])), np.log(np.clip(m/2/M, BO[0], BO[-1])), grid=False))*g0/(W(M, f)*o["wf"]); hi = lab(f, M)/o["labf"]; n = math.sqrt(res(m)/al); hi = np.minimum(hi, n)
    return usable(f, M, lo, hi, o["sn"])
def interval(M, good):
    """largest factor covered by consecutive good M"""
    b = (1., None, None); i = 0
    while i < len(M):
        if good[i]:
            j = i
            while j+1 < len(M) and good[j+1]: j += 1
            if M[j]/M[i] > b[0]: b = (float(M[j]/M[i]), float(M[i]), float(M[j]))
            i = j+1
        else: i += 1
    return b
BASE = dict(had=True, wf=1., labf=1., dec=1., sn=True)
def point(m, al, T, o=BASE, flav=FL):
    out = {}
    for f in flav:
        M = np.geomspace(.1, .45*m, 160) if m > .23 else np.array([.1]); lo, hi = band(m, al, f, M, T, o); al_ok = np.array([al <= a_loop_t(m, x) for x in M]); w = np.log10(hi/lo); good = (w >= o["dec"]) & al_ok; b = interval(M, good); r = dict(factor=b[0], M_lo=b[1], M_hi=b[2])
        if b[1]:
            i = np.argmax(np.where(good, w, -9)); r.update(best_M=float(M[i]), best_U2=[float(lo[i]), float(hi[i])], decades=float(w[i]))
            s = (M >= b[1]) & (M <= b[2]); r["at_ends"] = [[float(lo[s][k]), float(hi[s][k])] for k in (0, -1)]; rect = 0
            for k in range(len(M)):     # stricter variant: one common decade for a factor 1.5
                q = (M >= M[k]) & (M <= 1.5*M[k]); 
                if M[k]*1.5 <= .45*m*1.0001 and al_ok[q].all(): rect = max(rect, math.log10(hi[q].min()/lo[q].max()))
            r["common_decades"] = float(rect)
        out[f] = r
    return out
_L = {}
def a_loop_t(m, M):
    """a_loop depends on M/m through beta and weakly on m: table in (ln m, M/m)"""
    if not _L:
        g = np.geomspace(.3, 100, 9); x = np.linspace(.0, .45, 7); _L["s"] = RectBivariateSpline(np.log(g), x, np.log([[a_loop(a, max(b, 1e-3)*a)/a for b in x] for a in g]), kx=1, ky=1)
    return float(np.exp(_L["s"](math.log(m), M/m)[0, 0]))*m
passed = lambda p, o=BASE: [f for f in p if (p[f]["factor"] >= 1.5 if not o.get("rect") else p[f].get("common_decades", 0) >= 1)]
def alpha_range(m, T, o=BASE, flav=FL):
    """edges in alpha of the passing set, by scan and bisection"""
    A = np.geomspace(a_lo(m)*1.0051, a_T(m), 70); ok = [bool(passed(point(m, a, T, o, flav), o)) for a in A]
    if not any(ok): return None
    i, j = ok.index(True), len(ok)-1-ok[::-1].index(True); f = lambda a: bool(passed(point(m, a, T, o, flav), o)); e = []
    for a, b in ((i-1, i), (j+1, j)):
        if a < 0 or a >= len(A): e.append(float(A[b])); continue
        x, y = A[a], A[b]
        for _ in range(10): c = math.sqrt(x*y); x, y = (x, c) if f(c) else (c, y)
        e.append(float(y))
    return e+[all(ok[i:j+1])]
def rectangle(rows):
    """largest square (in decades) in (m, alpha); rows: (m, lo, hi)"""
    b = (0, None); r = [x for x in rows if x[1]]
    for i in range(len(r)):
        for j in range(i+1, len(r)):
            w = math.log10(r[j][0]/r[i][0]); h = math.log10(min(x[2] for x in r[i:j+1])/max(x[1] for x in r[i:j+1])); s = min(w, h)
            if s > b[0]: b = (s, dict(m=[r[i][0], r[j][0]], alpha=[max(x[1] for x in r[i:j+1]), min(x[2] for x in r[i:j+1])], decades=[w, h]))
    return b
if __name__ == "__main__":
    T = table(); mm = [.3, .5, .6, .8, 1., 1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 2., 2.2, 2.6, 3., 5., 8., 14., min(M_VAC, 99.), 40., 78., 100.]; out = dict(m_vacuum_noise_5pc_GeV=M_VAC, noise=dict(m=MS.tolist(), alpha_res_max=RES.tolist(), vacuum=VAC.tolist())); print("vacuum edge", M_VAC, RES, VAC)
    V = {"main": (BASE, FL), "e only": (BASE, ("e",)), "mu only": (BASE, ("mu",)), "tau only": (BASE, ("tau",)), "lab 3 times stronger": ({**BASE, "labf": 3.}, FL), "width of N half": ({**BASE, "wf": .5}, FL), "Majorana N, width double": ({**BASE, "wf": 2.}, FL), "no hadronic limit": ({**BASE, "had": False}, FL), "without supernovae": ({**BASE, "sn": False}, FL), "without supernovae, tau only": ({**BASE, "sn": False}, ("tau",)), "lab 3 times stronger and width half": ({**BASE, "labf": 3., "wf": .5}, FL), "lab 10 times stronger": ({**BASE, "labf": 10.}, FL), "rectangle in M_N and U2": ({**BASE, "rect": True}, FL), "2 decades of U2": ({**BASE, "dec": 2.}, FL)}
    for v, (o, fl) in V.items():
        rows = []
        for m in mm:
            r = alpha_range(m, T, o, fl); rows.append(dict(m_GeV=m, alpha_lo=r and r[0], alpha_hi=r and r[1], connected=r and r[2], reheating=GMIN/m, hadronic=Ghad(m)/m, T_lt_m3=a_T(m)))
        q = [(x["m_GeV"], x["alpha_lo"], x["alpha_hi"]) for x in rows if x["m_GeV"] <= M_VAC*1.0001]; out[v] = dict(rows=rows, square_below_noise_edge=rectangle(q)); print("==", v, rectangle(q)); print("  ", [(round(x["m_GeV"], 2), x["alpha_lo"] and "%.2g" % x["alpha_lo"], x["alpha_hi"] and "%.2g" % x["alpha_hi"]) for x in rows])
    out["points"] = []
    for m in (.5, 1., 1.5, 2., 3., 5., 10., 20., 26., 40., 78., 100.):
        for k in (1.5, 10., 100.):
            al = k*a_lo(m); p = point(m, al, T); out["points"].append(dict(m_GeV=m, alpha=al, times_edge=k, noise_U2_max=math.sqrt(res(m)/al), **p)); print("%.4g a=%.2g" % (m, al), {f: (round(p[f]["factor"], 2), p[f]["M_lo"] and round(p[f]["M_lo"], 2), p[f]["M_hi"] and round(p[f]["M_hi"], 2), p[f].get("best_U2") and "%.1e-%.1e" % tuple(p[f]["best_U2"]), p[f].get("common_decades") and round(p[f]["common_decades"], 1)) for f in FL})
    json.dump(out, open(os.path.join(HERE, "l6_map.json"), "w"), indent=0, default=float)
