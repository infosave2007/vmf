# Own check of sigma_chiN for a repulsive Yukawa potential: Numerov finite-difference march at zero energy
# and at finite energy (different numerical method from the repo's DOP853 integration and from the checker's variable-phase code).
import math, json, numpy as np
mchi, mN, mW = 0.9385, 0.93891875, 0.859
mu = mchi*mN/(mchi+mN); hc = 1.973269804e-14; c = 299792.458
def numerov_delta(beta, q, X=40.0, N=400000):
    # u'' = (beta e^{-x}/x - q^2) u ; Numerov, u(0)=0
    h = X/N; x = np.arange(N+1)*h
    f = np.empty(N+1); f[1:] = beta*np.exp(-x[1:])/x[1:] - q*q; f[0] = 0.0
    u = np.zeros(N+1); u[1] = h*(1+0.5*beta*h)
    # singular start: f*u at x=0 has finite limit beta*u'(0) = beta ; Numerov needs (f u)_0
    fu0 = beta*1.0
    w = lambda i: (1 - h*h*f[i]/12.0)
    u[2] = (2*u[1]*(1+5*h*h*f[1]/12.0) - (u[0] - h*h*fu0/12.0)) / w(2)
    for i in range(2, N):
        u[i+1] = ((2 + 10*h*h*f[i]/12.0)*u[i] - w(i-1)*u[i-1]) / w(i+1)
    # match at two outer points to A sin(qx+delta) (or linear at q=0)
    i1, i2 = N-2000, N
    if q == 0.0:
        slope = (u[i2]-u[i1])/(x[i2]-x[i1]); a = x[i2] - u[i2]/slope
        return a
    t = math.atan2(u[i1]*math.sin(q*x[i2]) - u[i2]*math.sin(q*x[i1]), u[i2]*math.cos(q*x[i1]) - u[i1]*math.cos(q*x[i2]))
    return t
out = {}
def sigma(alpha, v=220.0):
    beta = 2*mu*alpha/mW; q = mu*(v/c)/mW
    d = numerov_delta(beta, q)
    s = 4*math.pi*math.sin(d)**2/q**2
    a = numerov_delta(beta, 0.0)
    return s/mW**2*hc**2, 4*math.pi*a*a/mW**2*hc**2, a*hc/mW*1e13, beta
def born(alpha, v=220.0):
    q = mu*(v/c)
    return 16*math.pi*alpha**2*mu**2/mW**4/(1+(2*q/mW)**2)*hc**2
rows=[]
for g in [4.90, 8.0, 10.0, 13.0]:
    al = g*1.2*g/(4*math.pi)
    s, s0, a_fm, beta = sigma(al)
    rows.append(dict(g_NW=g, alpha=al, beta=beta, sigma_finite_v=s, sigma_zero_energy=s0, a_fm=a_fm, born=born(al), n_rock=s*3.8e5/1.67377e-24))
    print(rows[-1])
out["scan"]=rows
ctl=[]
for al in [1e-3, 1e-4, 1e-5]:
    s, s0, a, beta = sigma(al); b = born(al)
    ctl.append(dict(alpha=al, beta=beta, exact=s, born=b, rel_diff=abs(s-b)/b, rel_diff_over_beta=abs(s-b)/b/beta)); print(ctl[-1])
out["born_control"]=ctl
# g_NW=4.90 from stored JSON would be more digits; report sensitivity
json.dump(out, open("v7_yukawa.json","w"), indent=1)
