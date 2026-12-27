"""Map of item (10), late energy. argv: file with the simulated shares (s2_shares.json). Status by the rule of declared.json:
VIOLATED: simulated share/10, fastest escape, limit valid for every N. HARMLESS: all mass at the density of its generation, cusps (published share), slowest escape, strongest limit allowed by kinematics. Extra columns: pion class, nucleon class, only clumps that cannot relax by waves, no assumption on the share."""
from dec import *
import sys
SH = json.load(open(os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "s2_shares.json"))); BINS = [(math.exp(b["ln_rho"]), b["M"], b["share"], b["group"]) for b in SH["bins"]]; GR = sorted(set(b[3] for b in BINS))
T3 = np.geomspace(.3, 1e6, 90); T1 = np.geomspace(.1, 1e6, 100); NPI = .45
def lims(m, T): return dict(any=L_any(T), pion=L_pion(T, m, NPI), nucleon=L_had(T))
def x_dec(m, al): return 2/3*math.log(first(m)[0]/al)
def excess_low(m, al, kind="fast", relax=False, fac=None):
    """largest excess over T, thresholds (groups are alternative cuts of the same mass, so the largest one is taken), simulated share (not divided by 10)"""
    T = T1; best = np.zeros(len(T))
    for g in GR:
        s = np.zeros(len(T))
        for r, M, sh, gg in BINS:
            if gg != g: continue
            q = sh*(fac(gg, x_dec(m, al)) if fac else 1.)*np.maximum(left(m, al, r, M, kind, T)-np.exp(-T*al*m/GEVS), 0.)
            if relax: q = np.where(T < t_relax(m, r, M), q, 0.)
            s += q
        best = np.maximum(best, s)
    e = .75*T_rh(m, al)*best; return {k: float(np.max(e/v)) for k, v in lims(m, T).items()}
def excess_high(m, al, share=None, kind="slow"):
    """share=None: published share of cusps (0.8 percent at 0.05 R, scaled as r^1.5) and 1 for halos; share=1: everything everywhere. M* grows 4.5 times per e-fold (index 1), 10 times per e-fold in the first two"""
    T = T1; b = np.zeros(len(T)); base = np.exp(-T*al*m/GEVS)
    for x in np.arange(0, x_dec(m, al)+.01, .5):
        M = math.exp(min(x, 2)*2.2+max(x-2, 0)*1.6)
        for xi in (1., .3, .1, .03, .01, .003):
            r = xi**-1.5*math.exp(-3*x); mm = M*xi**1.5; f = 1. if share else (1. if xi == 1 else min(1., .008*(xi/.05)**1.5*(5 if xi > .05 else 1))); b = np.maximum(b, f*np.maximum(left(m, al, r, mm, kind, T)-base, 0.))
    e = .75*T_rh(m, al)*b; return {k: float(np.max(e/v)) for k, v in lims(m, T).items()}
def star_high(m, al, share=.05):
    """stars from the size of the first ones to the critical one, 5 percent of the mass in them (ASSUMPTION, upper side)"""
    b = np.max([left_star(m, al, z, T1) for z in np.geomspace(.003, .306, 14)], axis=0)-np.exp(-T1*al*m/GEVS); e = .75*T_rh(m, al)*share*np.maximum(b, 0); return {k: float(np.max(e/v)) for k, v in lims(m, T1).items()}
def region(m): return max(4.77e-23/m, 1e-25), 1.9e-20*m/2
def status(m, al):
    lo = excess_low(m, al); rl = excess_low(m, al, relax=True); hi = excess_high(m, al); an = excess_high(m, al, share=1); s = "nucleon" if m > 4.2 else "pion"           # M_N<0.45 m, above 1.88 GeV
    v = lambda k, d=lo: d[k]/10 > 1; o = dict(m_GeV=m, alpha=al, x_dec=x_dec(m, al), low=lo, low_no_relaxed=rl, high=hi, any_share=an, strongest=s)
    o["status"] = "VIOLATED" if v("any") else "HARMLESS" if hi[s] < 1 else "UNDECIDED"; o["status_pion"] = "VIOLATED" if v("pion") else "HARMLESS" if hi["pion"] < 1 else "UNDECIDED"; o["status_strongest"] = "VIOLATED" if v(s) else "HARMLESS" if hi[s] < 1 else "UNDECIDED"; o["violated_without_relaxed"] = v("any", rl); o["harmless_any_share"] = an[s] < 1; o["star"] = star_high(m, al); o["harmless_with_stars"] = hi[s] < 1 and o["star"][s] < 1; return o
if __name__ == "__main__":
    from multiprocessing import Pool
    ms = np.geomspace(1.64, 6600, 25); P = [(float(m), float(a)) for m in ms for a in np.geomspace(*region(m), 15)]; R = [status(*p) for p in P] if "test" not in sys.argv else [status(*p) for p in P[::4]]
    json.dump(dict(shares=SH["source"], points=R), open(os.path.join(HERE, "s4_map.json"), "w"), default=lambda z: float("%.4g" % z)); C = {"VIOLATED": "V", "HARMLESS": "h", "UNDECIDED": "?"}
    for k in ("status", "status_pion", "status_strongest"):
        print(k)
        for m in ms: q = [r for r in R if r["m_GeV"] == m]; print("%7.4g  %.1e..%.1e " % (m, *region(m)), "".join(C[r[k]] for r in q))
    print("harmless with stars"); [print("%7.4g " % m, "".join("h" if r["harmless_with_stars"] else "." for r in R if r["m_GeV"] == m)) for m in ms]
    print("violated without relaxed", sum(r["violated_without_relaxed"] for r in R), "of", sum(r["status"] == "VIOLATED" for r in R)); print("harmless at any share", sum(bool(r["harmless_any_share"]) for r in R), "harmless", sum(r["status"] == "HARMLESS" for r in R))
