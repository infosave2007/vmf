"""Q3c. Number of e-folds, f_NL and freeze-point shift with the amplitude-dependent friction. Background and phi from verify_C4_joint_point/own.py (expand), averaged stage integrated here with a chosen law.
Laws: local Gamma=alpha beta m; P: Pauli factor (1-exp(-f0))/f0 for y delta<m, and between 0 and an upper bound for y delta>m; D: 1.70 delta/f for delta>f (no blocking) times the Pauli factor below."""
from dlib import *
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "verify_C4_joint_point")); sys.path.insert(1, os.path.join(os.path.dirname(HERE), "C4_joint_point"))
import own, jlib
from own import Mod, expand
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from math import exp, log, sqrt
def factor(law, al, mc, b, dl, HoM, maj=False):
    """Gamma_eff/(alpha beta m); dl=delta in M_Pl, HoM=H/m"""
    mp = MPLU(mc); y = yuk(al, maj); Q = y*dl/mp; f0 = (2 if maj else 1)*(PI/2)*(al*8*PI)*(dl/mp)**2/HoM/b**2                         # f0=8 pi^2 Gamma n/(H m^3 beta^3), n=m delta^2/2
    pb = -math.expm1(-min(f0, 700.))/f0 if f0 > 1e-12 else 1.
    if law == "local": return 1.
    if law == "pauli": return pb
    if law == "P_low": return pb if Q < 1 else 0.
    if law == "P_high": return pb if Q < 1 else (y*y/PI**3*sqrt(Q)/PI*2)/(al*b)                                   # all pairs of every zero crossing lost at full mass y delta0, no blocking
    if law == "D": th = Q/2/(BM); return pb*(1+1.7*th) if th < 1 else 1.7*th                                       # delta/f=y delta/(2 M_N), M_N=BM m
PM = {1e-14: 49.17, 3.6e-14: 48.62, 1.3e-13: 47.75}                    # joint solutions, d2_covariant.json
BM = .25; B0 = beta(1, BM)
def avg(M, e, law, al, mc, b, Hs, maj=False):
    X = e["X"]; y0 = e["sol"].y[:, 0]; n0 = e["n_osc"]; G = al*b*mc
    def d(n, y):
        p, z, R, tau = y; V, Vp = M.V(p); E = exp(-3*n); H = M.H((z*E)**2/2+V+X*exp(-tau)*E+R*exp(-4*n)); dl = sqrt(2*X*exp(-min(tau, 600.))*E)/mc; g = G*factor(law, al, mc, b, dl, H/mc, maj)
        return [z*E/H, -Vp/E/H, g*X*exp(-tau+n)/H, g/H]
    end = lambda n, y: y[3]-60.
    end.terminal = True
    r = solve_ivp(d, (n0, 150), [y0[0], y0[1], M.R0, 0.], method="LSODA", rtol=1e-11, atol=[1e-13, 1e-14, 1e-34, 1e-13], events=end, max_step=.1, dense_output=True); R = r.y[2, -1]
    # number of e-folds at the density of radiation Hs
    return dict(N=(log(R)-log(3*Hs*Hs))/4, phi=r.y[0, -1], R=R, sol=r)
def point(mc, al, fit="pd_d1", laws=("local", "pauli", "P_low", "P_high", "D"), P=None, hh=.02, maj=False):
    st = own.FITS[fit]; hb = UPL**2; x0 = 3*(st["h"]*own.H100/own.UNIT if hasattr(own, "UNIT") else st["h"]*own.H100/UNIT)**2
    base = dict(m=mc, al=al*B0, d0=st["delta0"], xs=st["x_s_over_x0"]*x0, cde=st["c_de"], C=185., dl=.0095, R0=.1*hb, P=P or PM[mc]); M = Mod(**base); Hs = sqrt(x0*4.18e-5/st["h"]**2)*1e9**2/sqrt(3); E = [expand(M, 1.3091, .5+j*hh*.5, rtol=1e-11) for j in (-2, -1, 0, 1, 2)]; h = hh*.5; o = {}
    for l in laws:
        q = [avg(M, e, l, al, mc, B0, Hs, maj) for e in E]; f = [z["N"] for z in q]; g = [z["phi"] for z in q]; D1 = lambda u: (u[0]-8*u[1]+8*u[3]-u[4])/12/h; N1 = D1(f); o[l] = dict(N=f[2], phi_freeze=g[2], N1=N1, fNL=5/6*(-f[0]+16*f[1]-30*f[2]+16*f[3]-f[4])/12/h/h/N1**2, r=-D1(g)/N1/2/sqrt(6))
        if l == laws[0]:
            s = q[2]["sol"]; X = E[2]["X"]; mp = MPLU(mc); n = np.linspace(s.t[0], s.t[-1], 6000); y = s.sol(n); H = np.array([M.H((y[1, i]*exp(-3*n[i]))**2/2+M.V(y[0, i])[0]+X*exp(-y[3, i]-3*n[i])+y[2, i]*exp(-4*n[i])) for i in range(len(n))]); dl = np.sqrt(2*X*np.exp(-y[3]-3*n))/mc; Q = yuk(al)*dl/mp; i = int(np.argmin(abs(np.log(H/(al*B0*mc)))))
            o["decay"] = dict(delta_MPl=dl[i], y_delta_over_m=Q[i], f0=(PI/2)*8*PI*al*(dl[i]/mp)**2/(H[i]/mc)/B0**2, efolds_from_start=n[i]-n[0], efolds_with_y_delta_above_m=float(max(np.interp(0, -np.log(Q), n)-n[0], 0)), y_delta0_over_m_at_start=Q[0], T_dec_over_m=own.Tdec(mc, al*B0)/MGEV(mc))
    a = o[laws[0]]
    for l in laws[1:]: z = o[l]; o[l+"_minus_local"] = dict(dN=z["N"]-a["N"], dphi=z["phi_freeze"]-a["phi_freeze"], rel_N1=z["N1"]/a["N1"]-1, rel_fNL=z["fNL"]/a["fNL"]-1, rel_r=z["r"]/a["r"]-1)
    return dict(m=mc, m_GeV=MGEV(mc), alpha=al, **o)
if __name__ == "__main__":
    out = []
    for mc in (1e-14, 3.6e-14, 1.3e-13):
        lo = GBBN/MGEV(mc)/B0
        for x in (1., 30., 1e3, 5e3):
            r = point(mc, lo*x); out.append(r); print("%g %.3g f0=%.3g Q0=%.2g n(Q>1)=%.1f of %.1f T/m=%.3f" % (mc, lo*x, r["decay"]["f0"], r["decay"]["y_delta0_over_m_at_start"], r["decay"]["efolds_with_y_delta_above_m"], r["decay"]["efolds_from_start"], r["decay"]["T_dec_over_m"]), {k[:-12]: ["%.2g" % v for v in q.values()] for k, q in r.items() if k.endswith("_minus_local")}, "fNL %.4f r %.4f" % (r["local"]["fNL"], r["local"]["r"]), flush=True); save("d5_cosmology.json", out)
    f = lambda mc, mj: 10**brentq(lambda q: (lambda r: r["pauli_minus_local"]["dN"]-.1)(point(mc, 10**q, laws=("local", "pauli"), maj=mj)), math.log10(MPLU(mc))-2.2, math.log10(MPLU(mc))-.8, xtol=.01)
    lim = {str(mc): dict(Dirac=f(mc, False), Majorana=f(mc, True)) for mc in PM}; out.append(dict(alpha_where_blocking_changes_N_by_0p1=lim, over_m_Pl={k: v["Dirac"]/MPLU(float(k)) for k, v in lim.items()})); print(out[-1]); save("d5_cosmology.json", out)
