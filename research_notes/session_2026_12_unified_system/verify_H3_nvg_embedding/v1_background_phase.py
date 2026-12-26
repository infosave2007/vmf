#!/usr/bin/env python3
"""Independent check of N1 and the clock part of N6.
Own background: all-logarithmic state (phi, ln v, ln rho_r, ln rho_m, N), algebraic H away from the turnaround,
y=signed sqrt(x) through the turnaround and q (x=cos^2 q) through the bounce, where qdot=(sqrt3/2)P/D is regular.
No code of the project or of the builder is imported. Units M_Pl=1, densities E_b^4."""
import json, math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
MPL, EB, W0, LAM = 2.435e18, 2.2e16, 0.859, 1.05
HB = (EB/MPL)**4
P0, VDE, FM, CR, HSW, D0 = 40., 1.15714313e-111, 2.52529848e-24, 3e-8, .01, 1.
X0 = 2.25e-12**4/EB**4/.69; XS = X0*1e-3/(1+2*D0*1e-3)      # rho0 = x0 + 2 d xs
DEL = 0.01067240826303168
AD = 1.3*P0/2/math.pi; kp = 2*math.pi/P0
def V(phi):
    s, c = math.sin(math.pi*phi/P0), math.cos(math.pi*phi/P0); a = 1100*s*s; t = kp*phi
    e = .25*math.exp(-a) if a < 700 else 0.
    g = math.sin(t)+.45*math.sin(2*t)+.18*math.sin(3*t)+.05*math.sin(4*t); dg = math.cos(t)+.9*math.cos(2*t)+.54*math.cos(3*t)+.2*math.cos(4*t)
    p = VDE*math.exp(AD*g); return p-e, p*AD*kp*dg+e*2200*s*c*math.pi/P0
def xof(r):
    if r <= 0: return 0.
    if r > 800*XS: return r-2*D0*XS
    return brentq(lambda z: z+2*D0*XS*(-math.expm1(-z/XS))-r, 0, r, xtol=1e-300, rtol=1e-14)
def b_of(phi, d=DEL):
    f = phi % P0
    if f <= 24: return 0., 0.
    w = math.pi/P0; q = (1+d)*550; L = q*math.sin(w*f)**2; Lp = q*w*math.sin(2*w*f); r = (L/130.)**16; g = (1+r)**(-1/16)
    B, Bp = -L*g, -Lp*g/(1+r)
    if f >= 31: return B, Bp
    z = (f-24)/7; s = z**3*(10-15*z+6*z*z); return s*B, s*Bp+30*z*z*(1-z)**2/7*B
def rates(phi, v, rr, rm, H, sg):
    Vv, Vp = V(phi); h4 = H**4 if (H > 0 and sg > 0) else 0.; S = h4/(h4+HSW**4); Q = CR*v**4*S
    return Vv, (-3*H*v-Vp-CR*(1+FM)*v**3*S), -4*H*rr+Q, -3*H*rm+FM*Q
def bg(s, mode, sg):
    """s=(phi, ln v, ln rr, ln rm, N, extra angle)."""
    phi, v, rr, rm = s[0], math.exp(s[1]), math.exp(s[2]), math.exp(s[3]); P = v*v+4*rr/3+rm
    rho = v*v/2+V(phi)[0]+rr+rm
    if mode == "alg": x = xof(rho); H = sg*math.sqrt(x*(1-x)/3)
    elif mode == "turn": y = s[5]*TSC; x = y*y; H = y*math.sqrt((1-x)/3)
    else: q = s[5]; x = math.cos(q)**2; H = math.sin(2*q)/(2*math.sqrt(3))
    D = 1+2*D0*math.exp(-x/XS) if x < 700*XS else 1.
    return dict(phi=phi, v=v, rr=rr, rm=rm, P=P, rho=rho, x=x, H=H, D=D)
def make(mode, sg, k=None, tail=None):
    def f(_t, s):
        g = bg(s, mode, sg); _, vd, rd, md = rates(g["phi"], g["v"], g["rr"], g["rm"], g["H"], sg)
        w = math.sqrt(g["H"]**2+g["v"]**2+g["rr"]+g["rm"])
        ang = 0. if mode == "alg" else (-math.sqrt(3)/2*g["P"]*math.sqrt(1-g["x"])/g["D"]/TSC if mode == "turn" else math.sqrt(3)/2*g["P"]/g["D"])
        # clock Psi: Psidot = U_x xdot/(3H) = (2x+2 d e)*P/D
        e = (g["D"]-1)/2/D0; psi = (2*g["x"]+2*D0*e)*g["P"]/g["D"]
        o = [g["v"], vd/g["v"], rd/g["rr"], md/g["rm"], g["H"], ang, psi]
        if k:
            _, bp = b_of(g["phi"]); K = k*math.exp(NB-s[4]); fr = 2*(g["H"]+bp*g["v"])
            c = [s[7], s[8]]; p = [s[9], s[10]]              # c=chi*sqrt(2k)*z_i , p=cdot*a/k
            o += [K*p[0], K*p[1], -K*c[0]-fr*p[0], -K*c[1]-fr*p[1]]
        return np.array(o)/w
    return f
TSC = 1.; NB = 0.
def run(s, mode, sg, ev, dirn, k=None, tmax=5000, method="LSODA"):
    e = lambda t, z: ev(z, bg(z, mode, sg)); e.terminal, e.direction = True, dirn
    r = solve_ivp(make(mode, sg, k), (0, tmax), s, method=method, events=e, rtol=1e-10, atol=1e-11 if not k else np.array([1e-11]*7+[1e-13]*4), max_step=.2)
    assert r.status == 1, (mode, sg, r.message); return r.y_events[0][0].copy(), r.y.T.copy()
def cycle(phib, store=True):
    global TSC
    v = math.sqrt(2*(1+2*D0*XS-V(phib)[0])); s = np.array([phib, math.log(v), math.log(1e-25), math.log(1e-55), 0., 0., 0.]); T = []
    s, p = run(s, "bounce", 1, lambda z, g: g["x"]-.8, -1); T.append(("bounce", 1, p))
    s, p = run(s, "alg", 1, lambda z, g: 1. if V(z[0])[0] >= 0 else g["rho"]+.2*V(z[0])[0], -1); T.append(("alg", 1, p))
    x = bg(s, "alg", 1)["x"]; TSC = math.sqrt(x); s[5] = 1.
    s, p = run(s, "turn", 1, lambda z, g: z[5]+1, -1); T.append(("turn", 1, p, TSC))
    s, p = run(s, "alg", -1, lambda z, g: g["x"]-.8, 1); T.append(("alg", -1, p))
    s[5] = math.pi-math.acos(math.sqrt(bg(s, "alg", -1)["x"]))
    s, p = run(s, "bounce", -1, lambda z, g: z[5]-math.pi, 1); T.append(("bounce", -1, p)); return s, T
if __name__ == "__main__":
    out = {}
    phib = 1.309018; hist = []
    for i in range(3):
        s, T = cycle(phib); hist.append([phib, s[0]-P0, s[4], s[6]]); phib = s[0]-P0
    out["phase_return"] = [[float(q) for q in h] for h in hist]; out["dN"] = float(s[4]); out["DeltaPsi"] = float(s[6]); out["DeltaPsi/(2pi/sqrt3)-1"] = float(s[6]/(2*math.pi/math.sqrt(3))-1)
    ex = T[1][2]; X = np.array([bg(z, "alg", 1)["x"] for z in ex]); i0 = np.argmin(abs(np.log(X/X0))*1.0)
    j = np.arange(max(i0-3, 0), i0+4); Nt = float(np.interp(-math.log(X0), -np.log(X[j]), ex[j, 4])); H0 = math.sqrt(X0*(1-X0)/3); k0 = H0*math.exp(Nt)
    out["N_today"] = Nt; H0g = H0*EB**2/MPL; k0M = H0g*1.563738e38; piv = .05/k0M*k0; out["H0_km_s_Mpc"] = k0M*299792.458; out["phi_today"] = float(ex[i0, 0])
    rp = max(math.exp(z[2]) for z in ex); out["rho_r_peak"] = rp; out["T_peak_GeV"] = EB*(30*rp/math.pi**2/106.75)**.25
    # chi mode in contraction, own first-order system
    NB = float(s[4]); con = T[3][2]; send = T[4][2]
    def power(k, depth=80.):
        for m, z in enumerate(con):
            g = bg(z, "alg", -1); b, bp = b_of(g["phi"]); a = math.exp(z[4]-NB)
            if k/a < depth*max(abs(bp*g["v"]), abs(g["H"])): break
        zi = a*math.exp(b); lam = bp*g["v"]+g["H"]               # adiabatic vacuum: chi=exp(-i k eta)/(z sqrt 2k)
        st = np.concatenate([z[:7], [1., 0., -lam*a/k, -1.]])
        st, _ = run(st, "alg", -1, lambda q, g: g["x"]-.8, 1, k, method="DOP853"); st[5] = math.pi-math.acos(math.sqrt(bg(st, "alg", -1)["x"]))
        st, _ = run(st, "bounce", -1, lambda q, g: q[5]-math.pi, 1, k, method="DOP853")
        return HB*k**3/(2*math.pi**2)*(st[7]**2+st[8]**2)/(2*k*zi*zi), float(b), float(z[0])
    Pp, bex, phex = power(piv); P2, _, _ = power(piv*math.e); P1, _, _ = power(piv/math.e); Pd, _, _ = power(piv, 160.)
    out["P_chi_pivot"] = Pp; out["n_s"] = 1+math.log(P2/P1)/2; out["start_depth_check"] = Pd/Pp-1; out["b_and_phi_at_start"] = [bex, phex]
    dc = math.sqrt(Pp); out["delta_chi_MPl"] = dc; out["delta_chi_GeV"] = dc*MPL; out["theta_rms_f=W0"] = dc*MPL/W0
    ks = np.geomspace(1, 1e24, 9); Pk = np.array([power(k0*q)[0] for q in ks]); L = np.linspace(0, math.log(1e24), 4000)
    tot = math.sqrt(np.trapezoid(np.exp(np.interp(L, np.log(ks), np.log(Pk))), L)); out["rms_total_MPl"] = tot; out["f_min_no_wrap_GeV"] = tot*MPL/math.pi
    # sigma model embedding
    ph = np.linspace(24, 40, 160001); sl = np.array([abs(b_of(q)[1])*math.exp(b_of(q)[0]) for q in ph[::4]]); out["max_slope"] = float(sl.max()); out["f_exact_GeV"] = MPL/sl.max(); out["f_10pct_GeV"] = math.sqrt(.1)*MPL/sl.max()
    out["decades"] = -min(b_of(q)[0] for q in ph[::40])/math.log(10)
    u = MPL/EB**2; rr = []
    for z in con[::3]:
        g = bg(z, "alg", -1); b, bp = b_of(g["phi"]); m = math.sqrt(2*LAM)*1e15*math.exp(b)*u; rr.append((m/max(abs(g["H"]), abs(bp*g["v"])), m/abs(g["H"]), g["phi"], b, math.exp(z[4]-NB)*abs(bp*g["v"])/k0))
    for z in send[::3]:
        g = bg(z, "bounce", -1); b, bp = b_of(g["phi"]); m = math.sqrt(2*LAM)*1e15*math.exp(b)*u; rr.append((m/max(abs(g["H"]), abs(bp*g["v"])), m/max(abs(g["H"]), 1e-99), g["phi"], b, 0))
    R = np.array(rr); i = R[:, 0].argmin(); out["f_heavy_GeV_all_contraction"] = 1e15/R[i, 0]; out["at_phi_b"] = [float(R[i, 2]), float(R[i, 3])]
    ex_ = (R[:, 4] > 1e-1) ; out["f_heavy_GeV_only_while_k>0.1k0_modes_exit"] = 1e15/R[ex_, 0].min() if ex_.any() else None
    iw = np.argmin(abs(np.log(np.maximum(R[:, 4], 1e-99)/(piv/k0)))); out["pivot_exit_phi_b"] = [float(R[iw, 2]), float(R[iw, 3])]
    out["theta_f_GeV_needed_at_exit_if_W_later_relaxes_to_W0"] = out["f_min_no_wrap_GeV"]
    # loopholes: free c_r
    k1 = (out["T_peak_GeV"]/EB)/CR**.25; Trh = 4.14537214e10; k2 = Trh/EB/CR**.75
    Tm = 1.33; Ebmax = math.sqrt(k2/k1**3*Tm**3/.005); need = EB*math.sqrt(4*math.sqrt(2.1e-9)*W0/(dc*MPL))
    out["loophole_free_c_r"] = {"scaling": "T_peak=k1 c^(1/4) E_b, T_eq=k2 c^(3/4) E_b", "k1": k1, "k2": k2, "E_b_max_GeV_for_T_peak<1.33GeV_and_T_eq>5MeV": Ebmax, "E_b_needed_unit_coupling_GeV": need, "coupling_needed_at_that_Eb": (need/Ebmax)**2}
    print(json.dumps(out, indent=1)); json.dump(out, open(Path(__file__).with_suffix(".json"), "w"), indent=1)
