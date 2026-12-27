"""V2. Number lost while m(t)=m1-r t passes 2M (M=1), first order in y^2: N_pairs=(1/pi^2) int k^2dk |int dt a(t) e^{i(2wt-int m)}|^2/4 with delta=sqrt(2/m) cos(int m) (one quantum per volume).
Compared with int Gamma dt; smooth switching of the coupling at both ends, far from the threshold."""
import os, json, math
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); pi = math.pi
S = lambda z: (lambda z: z**4*(35-84*z+70*z*z-20*z**3))(np.clip(z, 0, 1))
def run(r, m1=2.5, m2=1.7, ppr=1.):
    T = (m1-m2)/r; dt = .25; t = np.arange(0, T, dt); m = m1-r*t; ph = m1*t-r*t*t/2; g = S((m1-m)/.15)*S((m-m2)/.15)
    K = 1.1; dw = .35*2*pi/T/ppr; w = np.arange(1+dw/4, math.hypot(K, 1), dw/2); k = np.sqrt(w*w-1); base = g/np.sqrt(2*m)*np.exp(-1j*ph)*dt; n = 0.; per = np.zeros(len(w))
    for i in range(0, len(w), 200): per[i:i+200] = abs(np.exp(2j*np.outer(w[i:i+200], t))@base)**2
    lost = (k*w/pi**2*per).sum()*dw/2; b = np.sqrt(np.maximum(1-4/m/m, 0)); loc = (g*g*m*b/8/pi).sum()*dt
    # leak: a coupling that opens only below the threshold
    out = {}
    for x in (1., 2., 4.):
        g2 = S((2-m)/(x*math.sqrt(r))-0.)*S((m-m2)/.1); b2 = g2/np.sqrt(2*m)*np.exp(-1j*ph)*dt; p2 = np.concatenate([abs(np.exp(2j*np.outer(w[i:i+200], t))@b2)**2 for i in range(0, len(w), 200)]); out[str(x)] = float((k*w/pi**2*p2).sum()*dw/2/loc)
    return dict(r=r, lost=lost, local=loc, relative=lost/loc-1, share_lost_below_threshold=out, modes=len(w))
rows = []
for r in (.1, .03, .01, .003, .001, .0005): rows.append(run(r, ppr=2.)); print(rows[-1], flush=True)
rows.append(dict(run(.003, ppr=4.), test="half step in w")); print(rows[-1])
x = np.log([q["r"] for q in rows[1:6]]); y = np.log([abs(q["relative"]) for q in rows[1:6]]); p = np.polyfit(x, y, 1); y2 = np.log([q["share_lost_below_threshold"]["1.0"] for q in rows[1:6]]); p2 = np.polyfit(x[2:], y2[2:], 1)
H = 1.44e-42; mG = 2.; MN = .5; rr = mG*H/MN**2
o = dict(rows=rows, power_total=float(p[0]), power_below=float(p2[0]), r_cosmology=rr, extrapolated_total=math.exp(p[1])*rr**p[0], extrapolated_below=math.exp(p2[1])*rr**p2[0]); print({k: v for k, v in o.items() if k != "rows"})
json.dump(o, open(os.path.join(HERE, "v2_sweep.json"), "w"), indent=0, default=float)
