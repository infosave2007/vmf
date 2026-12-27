"""Check of the linear code of D3 at two points: own integration in the synchronous gauge, field resolved to H=m/60, then the linear Schroedinger equation (amplitude and phase) instead of a fluid with a sound speed. Background table shared."""
import os, sys, json, math, pickle, glob
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); L = os.path.join(os.environ["UNI_SCRATCH"], "work_e_rem", "lin"); R = json.load(open(os.path.join(HERE, "s1_spectrum.json"))); out = []
for m, al, r in ((1e-14, 7.2e-22, R[0]), (1e-11, 6.5e-22, R[2])):
    h = pickle.load(open(os.path.join(L, "h_%g_%.4g.pkl" % (m, al)), "rb")); l = pickle.load(open(os.path.join(L, "l_%g_a%.3g.pkl" % (m, al)), "rb")); A = h["A"]; N = A[:, 0]; sp = lambda y: CubicSpline(N, np.log(np.maximum(y, 1e-300))); K, Rr, Rc = sp(A[:, 3]*A[:, 8]), sp(A[:, 4]*A[:, 8]), sp(A[:, 5]*A[:, 8]); mm = lambda x: float(np.interp(x, N, A[:, 1])); e = math.exp
    Nh = N[np.argmax((A[:, 1] > .999*m) & (A[:, 2] < m/60))]; Nf = r["N_first"]
    for x in (.05, .2, .6, 2.):
        j = int(np.argmin(abs(np.log(l["k"]/l["ko"]/x)))); k = l["k"][j]
        def f(n, y):
            c, w, u, p, hp, dr, tr, dk, tk = y; rk, rr = e(K(n)), e(Rr(n)); M = mm(n); H2 = (rk+rr+(w*w+(M*c)**2)/2)/3; H = math.sqrt(H2); lh = -(w*w+2*rk+4/3*rr)/2/H2; q = (k*e(-n))**2/H2; lp = 1+lh
            return [w/H, -3*w-M*M*c/H, p/H, -3*p-(k*k*e(-2*n)+M*M)*u/H-hp*w/2, -(2+lh)*hp-(4*w*p-2*M*M*c*u+2*rr*dr+4*rk*dk)/H2, -4/3*(tr+hp/2), -lp*tr+q/4*dr, -2*(tk+hp/2), (2-lp)*tk+q/2*dk]
        y = solve_ivp(f, (4.5, Nh), [.5, 0, .5, 0, 0, 0, 0, 0, 0], method="DOP853", rtol=1e-9, atol=1e-13).y[:, -1]; q = complex(y[2], y[3]/m)/complex(y[0], y[1]/m)
        def g(n, y):
            a, b, hp, dr, tr, dk, tk = y; rk, rr, rc = e(K(n)), e(Rr(n)), e(Rc(n)); H2 = (rk+rr+rc)/3; lh = -(rc+2*rk+4/3*rr)/2/H2; lp = 1+lh; Q = (k*e(-n))**2/H2; ka = (k*e(-n))**2/2/m/math.sqrt(H2); on = Q < 1e4; o = 1. if on else 0.
            return [ka*b-hp/4, -ka*a, -(2+lh)*hp-(2*rc*a+o*(2*rr*dr+4*rk*dk))/H2]+([-4/3*(tr+hp/2), -lp*tr+Q/4*dr, -2*(tk+hp/2), (2-lp)*tk+Q/2*dk] if on else [0.]*4)
        z = solve_ivp(g, (Nh, Nf), [q.real, q.imag, *y[4:]], method="LSODA", rtol=1e-8, atol=1e-12, max_step=.1).y[:, -1]; d3 = np.interp(Nf, l["N"], l["D"][j])/l["S"][j]
        out.append(dict(m=m, k_over_ko=float(k/l["ko"]), own=float(2*z[0]), D3=float(d3), ratio=float(2*z[0]/d3))); print(out[-1], flush=True)
json.dump(out, open(os.path.join(HERE, "t2_linear.json"), "w"), indent=0)
