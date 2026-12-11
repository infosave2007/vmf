#!/usr/bin/env python3
"""Verifier step 5: analytic laws against my nonlinear code.
(a) Rigid quasi-de Sitter limit, test radiation fluid (own derivation by conformal invariance):
      delta_E'' = -w2 delta_E,  w2 = (n^2-1)/3,   D = delta_E - (calH/w2) delta_E',  calH = a'/a  (comoving contrast)
    Two constants fixed from D at two early times (x > 100, contracting); prediction through the bounce, no fit.
(b) Long-wavelength nonlinear law (own derivation):  dq/dln r = (q-1)(u-1)/(u+1),  q = u/x, on a shell.
    Tested on the shell next to the equator in linear and nonlinear runs.
"""
import json, numpy as np
from scipy.integrate import DOP853
from v2_lib import Grid, background, initial, Model

def series(xb, prof, A, n=256, order=8, rtol=1e-12, nharm=(3,), max_step=0.002):
    G = Grid(n, order); bg = background(xb); Y0 = initial(G, bg, prof, A); mod = Model(G, bg, Y0)
    sol = DOP853(mod.rhs, 0.0, Y0, t_bound=np.inf, rtol=rtol, atol=rtol*1e-3, max_step=max_step)
    Q = {m: np.sin(m*G.chi)/(m*G.s) for m in nharm}
    wgt = G.s**2
    ie = n//2 - 1          # grid point just below the equator
    rows = []
    def rec(t, Y):
        rt, Lam, Ut, P, u, x = np.split(Y, 6)
        lnx = np.log(x)
        D = [float(np.sum(Q[m]*wgt*lnx)/np.sum(Q[m]**2*wgt)) for m in nharm]
        d = mod.diag(Y)
        rows.append([t, rt[0], x[0], Ut[0]/rt[0], u[ie], x[ie], rt[ie]*G.s[ie], d['Kmax'], d['qmin'], Ut[ie]/rt[ie]] + D)
    rec(0.0, Y0)
    while True:
        sol.step()
        if sol.status == 'failed': break
        rec(sol.t, sol.y)
        d = mod.diag(sol.y)
        if d['Hr_min'] > 0 and d['xmax'] <= 1.0: break
        if len(rows) > 400000: break
    return np.array(rows)

out = {}
# ---- (a) harmonic oscillator law ----
res_a = []
for (prof, m, xb) in (('P1', 3, 1e8), ('P2', 4, 1e8), ('P1', 3, 1e12), ('P3', 5, 1e10)):
    S = series(xb, prof, 1e-5, nharm=(m,))
    t, a, xc, D = S[:, 0], S[:, 1], S[:, 2], S[:, 10]
    w2 = (m*m - 1)/3.0; w = np.sqrt(w2)
    calH = np.gradient(np.log(a), t)
    sel = np.where(xc > 100)[0]
    i1 = sel[0]; i2 = sel[0] + max(5, len(sel)//50)
    # D = c1 [cos(w t) + (calH/w) sin(w t)] + c2 [sin(w t) - (calH/w) cos(w t)]
    f1 = np.cos(w*t) + calH/w*np.sin(w*t); f2 = np.sin(w*t) - calH/w*np.cos(w*t)
    M = np.array([[f1[i1], f2[i1]], [f1[i2], f2[i2]]]); c = np.linalg.solve(M, [D[i1], D[i2]])
    pred = c[0]*f1 + c[1]*f2
    j = sel[i2 - sel[0]:]
    dev = np.max(np.abs(pred[j] - D[j]))/np.max(np.abs(D[j]))
    # growth: D at the end of the x > 100 window over D at the bounce
    ib = int(np.argmin(a))
    res_a.append(dict(prof=prof, n=m, xb=xb, max_dev_rel=float(dev), D_bounce_over_A=float(D[ib]/1e-5), D_end_window_over_A=float(D[j[-1]]/1e-5),
                      a_ratio_window=float(a[j[-1]]/a[ib]), npts=int(len(j))))
    print('(a)', res_a[-1], flush=True)
out['oscillator_law'] = res_a
# ---- (b) local law, linear and nonlinear ----
res_b = []
for (prof, A, xb) in (('P1', 1e-5, 1e12), ('P1', 1e-2, 1e12), ('P1', 1e-2, 1e11), ('P1', -1e-2, 1e12)):
    S = series(xb, prof, A, nharm=(3,))
    t, u, x, r, Hr = S[:, 0], S[:, 4], S[:, 5], S[:, 6], S[:, 9]
    q = u/x
    lnr = np.log(r)
    ib = int(np.argmin(r))
    rows = []
    for side, sl in (('contracting', slice(1, ib - 1)), ('expanding', slice(ib + 1, len(t) - 1))):
        idx = np.arange(len(t))[sl]
        rate_num = (q[idx + 1] - q[idx - 1])/(lnr[idx + 1] - lnr[idx - 1])
        rate_law = (q[idx] - 1)*(u[idx] - 1)/(u[idx] + 1)
        for (lo, hi) in ((1e2, 1e4), (1e4, 1e8), (10, 1e2), (2, 10)):
            m = (u[idx] > lo) & (u[idx] < hi) & (np.abs(q[idx] - 1) > 1e-9)
            if np.sum(m) < 5: continue
            rel = np.abs(rate_num[m]/rate_law[m] - 1)
            rows.append(dict(side=side, u_range=[lo, hi], n=int(np.sum(m)), median_rel_dev=float(np.median(rel)), max_rel_dev=float(np.max(rel)),
                             q_range=[float(q[idx][m].min()), float(q[idx][m].max())]))
    # time when K first exceeds 100 and state there
    iK = np.where(S[:, 7] > 100)[0]
    first = None
    if len(iK):
        i = iK[0]
        first = dict(efolds_after_bounce=float(np.log(S[i, 1]/S[ib, 1])), x_centre=float(S[i, 2]), q_eq=float(q[i]), u_eq=float(u[i]), x_eq=float(x[i]), after_bounce=bool(i > ib))
    ipk = int(np.argmax(S[:, 7]))
    res_b.append(dict(prof=prof, A=A, xb=xb, rows=rows, first_K_gt_100=first,
                      peak=dict(K=float(S[ipk, 7]), efolds_after_bounce=float(np.log(S[ipk, 1]/S[ib, 1])), u_eq=float(u[ipk]), x_eq=float(x[ipk]),
                                K_over_36eps6x4=float(S[ipk, 7]/(36*x[ipk]**4/(1 + u[ipk])**6)))))
    print('(b)', prof, A, xb, 'firstK>100', first, 'peak', res_b[-1]['peak'])
    for rw in rows: print('    ', rw)
out['local_law'] = res_b
json.dump(out, open('v5_laws.json', 'w'), indent=1)
