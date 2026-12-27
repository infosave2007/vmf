"""Orbit averaged wave kinetic equation for an isotropic halo with a star in the centre. G=m=hbar=1.
f(q,t): mass per unit phase volume (d^3x d^3v); q=(4/3) int r^2 v^3 dr is the adiabatic invariant, phase volume below q is 4 pi^2 q, number of quantum states q/(2 pi).
Collision term: Landau flux of arXiv:2509.02694 (6)-(10) averaged over orbits as for star clusters: F=-K[f^2 P + p f_q Q], K=512 pi^7 Lambda, P=int_{q'<q} f dq', Q=int_{q'<q} q' f^2 dq'/p' + q int_{q'>q} f^2 dq'/p', p=dq/dE. For a homogeneous box this is their equation exactly.
Star: ground state of Schroedinger-Poisson, energy -gamma M^3; it absorbs at q_b=2 pi n_b, n_b fixed by the condition that the energy at q_b equals the chemical potential of the star (exact energy balance), no fit.
Outer edge: f=0 at the energy of the potential at R_out (waves that leave the halo are lost); closed box: zero flux."""
import math, numpy as np, numba as nb
from scipy.integrate import solve_ivp
GAM = .0542
def soliton():
    f = lambda r, y: [y[1], 2*y[2]*y[0]-2*y[1]/r, y[3], y[0]**2-2*y[3]/r]; lo, hi = -1.3, -.3        # y2=U-E, value at 0
    for _ in range(80):
        a = (lo+hi)/2; s = solve_ivp(f, (1e-6, 16), [1, 0, a, 0], rtol=1e-11, atol=1e-13, events=[(e1 := lambda r, y: y[0]), (e2 := lambda r, y: y[0]-1.5)]); n = len(s.t_events[0]) > 0
        if n: lo = a
        else: hi = a
    s = solve_ivp(f, (1e-6, 16), [1, 0, a, 0], rtol=1e-11, atol=1e-13, dense_output=True); r = np.linspace(1e-6, 8, 4001); y = s.sol(r); c = y[0].copy(); j = np.argmax((np.gradient(c, r) > 0) & (r > 1)) or len(r); c[j:] = 0; m = np.concatenate([[0], np.cumsum((c[1:]**2*r[1:]**2+c[:-1]**2*r[:-1]**2)/2*np.diff(r))]); mu = m[-1]; rr = np.concatenate([r, np.geomspace(8.1, 1e4, 200)]); mm = np.concatenate([m, np.full(200, mu)]); g = mm/rr**2; U = -mu/1e4-np.concatenate([np.cumsum(((g[1:]+g[:-1])/2*np.diff(rr))[::-1])[::-1], [0]]); E = float(U[2000]-y[2][2000]); return dict(mu=float(mu), r=rr, m=mm, U=U, E=E)          # psi=lam^2 c(lam r)/sqrt(4 pi), M=mu lam
S = soliton()
def star_U(r, M): lam = M/S["mu"]; return lam**2*np.where(r*lam < 1e4, np.interp(r*lam, S["r"], S["U"]), -S["mu"]/np.maximum(r*lam, 1e-9))
@nb.njit(fastmath=True)
def qE(E, U, r, w):
    n = len(E); q = np.zeros(n)
    for i in range(n):
        s = 0.
        for j in range(len(r)):
            d = 2*(E[i]-U[j])
            if d <= 0: break
            s += w[j]*d*math.sqrt(d)
        q[i] = 4/3*s
    return q
@nb.njit(fastmath=True)
def rho_of(U, E, f):
    """4 pi int f v dE, f linear between nodes E (ascending), v=sqrt(2(E-U))"""
    n = len(U); o = np.zeros(n); m = len(E)
    for i in range(n):
        s = 0.
        for k in range(m-1):
            if E[k+1] <= U[i]: continue
            a, b = max(E[k], U[i]), E[k+1]; sl = (f[k+1]-f[k])/(E[k+1]-E[k]); x, y = a-U[i], b-U[i]; f0 = f[k]+sl*(U[i]-E[k]); s += f0*(y**1.5-x**1.5)/1.5+sl*(y**2.5-x**2.5)/2.5
        o[i] = 4*math.pi*math.sqrt(2.)*s
    return o
@nb.njit(fastmath=True)
def fpstep(f, q, qi, p, pi, dt, K, open_, Lq, Li, Lp):
    """implicit step on cells q (centres) with edges qi; f=0 at the inner edge, f=0 or zero flux at the outer edge; returns f, mass flux in, mass lost"""
    n = len(f); dq = qi[1:]-qi[:-1]; a = np.zeros(n+1); g = np.zeros(n+1); s = 0.; h = 0.
    P = np.zeros(n+1); Q1 = np.zeros(n+1); Q2 = np.zeros(n+1)
    for j in range(n): P[j+1] = P[j]+f[j]*Lp[j]*dq[j]; Q1[j+1] = Q1[j]+q[j]*Lq[j]*f[j]**2/p[j]*dq[j]
    for j in range(n-1, -1, -1): Q2[j] = Q2[j+1]+f[j]**2/p[j]*dq[j]
    lo = np.zeros(n); di = np.zeros(n); up = np.zeros(n); rh = f.copy(); c1 = 0.; cn = 0.
    for j in range(n+1):
        Q = Q1[j]+qi[j]*Li[j]*Q2[j]
        if j == 0: d = K*pi[0]*Q/(q[0]-qi[0]); c1 = d; di[0] += dt/dq[0]*d
        elif j == n:
            if open_: d = K*pi[n]*Q/(qi[n]-q[n-1]); cn = d+K*f[n-1]*P[n]*0; di[n-1] += dt/dq[n-1]*d
        else:
            D = K*pi[j]*Q/(q[j]-q[j-1]); fb = .5*(f[j]+f[j-1]); A = K*fb*P[j]; w = A/D if D > 0 else 0.          # flux=-(A f_half + D (f_j-f_{j-1})), Chang-Cooper weight
            if abs(w) > 1e-6: de = 1/w-1/(math.exp(w)-1) if w < 50 else 1/w
            else: de = .5
            cR = -(A*(1-de)+D); cL = -(A*de-D)               # flux=cR f_j + cL f_{j-1}
            di[j-1] += dt/dq[j-1]*cL; up[j-1] += dt/dq[j-1]*cR; di[j] -= dt/dq[j]*cR; lo[j] -= dt/dq[j]*cL
    di += 1.
    for j in range(1, n): m = lo[j]/di[j-1]; di[j] -= m*up[j-1]; rh[j] -= m*rh[j-1]
    x = np.zeros(n); x[-1] = rh[-1]/di[-1]
    for j in range(n-2, -1, -1): x[j] = (rh[j]-up[j]*x[j+1])/di[j]
    return x, c1*x[0]*dt, cn*x[-1]*dt
def nb_star():
    """n_b: number of semiclassical states below the chemical potential in the well of the star"""
    r = np.geomspace(1e-4, 200, 4000); U = star_U(r, 1.); w = weights(r); return float(qE(np.array([-3*GAM]), U, r, w)[0]/2/math.pi)
def weights(r):
    """trapezoid in ln r for int r^2 (...) dr, plus the inner sphere"""
    l = np.log(r); w = np.zeros(len(r)); d = np.diff(l); w[:-1] += d/2; w[1:] += d/2; w *= r**3; w[0] += r[0]**3/3; return w
class Halo:
    def __init__(s, r, rho, Ms, Lam, box=None, nq=160, nb_=None):
        """r, rho: gas profile of the start (without the star; the star is then grown adiabatically in it)"""
        s.r, s.w, s.L, s.box = r, weights(r), Lam, box; s.nb = nb_ or NB; s.K = 512*math.pi**7; s.M = 0.; s.t = 0.; s.lost = 0.; s.Elost = 0.; s.direct = 0.; s.Mdir = 0.
        if box is None:
            m = np.concatenate([[rho[0]*r[0]**3/3], rho[0]*r[0]**3/3+np.cumsum(np.diff(np.log(r))*(rho[1:]*r[1:]**3+rho[:-1]*r[:-1]**3)/2)])*4*math.pi; s.Uh = s.pot(rho); E = s.Uh.copy(); f = eddington(rho, s.Uh); q = qE(E, s.Uh, r, s.w); ok = (q > 0) & (f > 0)
            qmax = q[-1]*(1-1e-9); s.qi = np.geomspace(2*math.pi*s.nb, qmax, nq+1); s.q = np.sqrt(s.qi[1:]*s.qi[:-1]); s.f = np.exp(np.interp(np.log(s.q), np.log(q[ok]), np.log(f[ok])))
        else:
            M, vv = box; s.Uh = np.zeros(len(r)); V = 4*math.pi/3*r[-1]**3; s.qi = np.geomspace(2*math.pi*s.nb, V*(6*vv)**3/3/math.pi, nq+1); s.q = np.sqrt(s.qi[1:]*s.qi[:-1]); v = (3*math.pi*s.q/V)**(1/3); s.f = np.exp(-v*v/vv**2); s.f *= M/(4*math.pi**2*np.sum(s.f*np.diff(s.qi)))
        s.M0 = s.gas(); s.prev = None
        for x in np.linspace(.1, 1, 10): s.M = x*Ms; s.relax(3)
        s.E0 = s.energy()
    def Lam(s):
        """logarithm: L>0 constant; L=0: local, Lambda(q_min)=ln(1+k r) with k r from the number of states below the smaller q of the pair (kernel stays symmetric, so energy is conserved)"""
        if s.L > 0: o = np.full(len(s.q), s.L); return o, np.full(len(s.qi), s.L), o
        x, y = LC*(s.q/2/math.pi)**(1/3), LC*(s.qi/2/math.pi)**(1/3); return np.log(1+x), np.log(1+y), np.log(1+x)+x/3/(1+x)
    def gas(s): return 4*math.pi**2*float(np.sum(s.f*np.diff(s.qi)))
    def pot(s, rho):
        r = s.r; a = rho*r**3; b = rho*r**2; d = np.diff(np.log(r)); m = 4*math.pi*(np.concatenate([[0], np.cumsum(d*(a[1:]+a[:-1])/2)])+rho[0]*r[0]**3/3); o = 4*math.pi*np.concatenate([np.cumsum((d*(b[1:]+b[:-1])/2)[::-1])[::-1], [0]]); s.mr = m; return -m/r-o
    def relax(s, n=2):
        """potential and p(q) for the given f(q) and star mass"""
        for _ in range(n):
            U = s.Uh+star_U(s.r, s.M)+(0 if s.box is None else s.M*float(np.sum(s.w/s.r)/np.sum(s.w))) if s.M > 0 else s.Uh          # box: zero mean of the star potential
            Eg = U if s.box is None else np.concatenate([U, U[-1]+np.geomspace(1e-3, 25*s.box[1]**2, 120)]); E = Eg[0]+(Eg-Eg[0]); E = np.maximum.accumulate(E); q = qE(E, U, s.r, s.w); ok = q > 0; s.Eg, s.qg = E[ok], q[ok]; f = np.exp(np.interp(np.log(s.qg), np.log(s.q), np.log(s.f+1e-300), left=-690., right=-690. if s.box is None else np.log(s.f[-1]+1e-300)))
            if s.box is not None: Ee = np.concatenate([[U[0]], s.Eg]) if s.Eg[0] > U[0] else s.Eg; fe = np.concatenate([[0.], f]) if s.Eg[0] > U[0] else f; s.rho = rho_of(U, Ee, fe); s.Uh = .5*s.Uh+.5*s.pot(s.rho-np.sum(s.w*s.rho)/np.sum(s.w))          # gas potential with the mean density taken out, as in the periodic box
            if s.box is None: f[-1] = 0.; Ee = np.concatenate([[U[0]], s.Eg]) if s.Eg[0] > U[0] else s.Eg; fe = np.concatenate([[0.], f]) if s.Eg[0] > U[0] else f; s.rho = rho_of(U, Ee, fe); s.Uh = .5*s.Uh+.5*s.pot(s.rho)
        s.U = U; lq = np.log(s.qg); s.Ec = np.interp(np.log(s.q), lq, s.Eg); g = np.gradient(s.Eg, lq); s.p = s.q/np.interp(np.log(s.q), lq, g); s.pi = s.qi/np.interp(np.log(s.qi), lq, g); s.Eb = float(np.interp(math.log(s.qi[0]), lq, s.Eg))
    def energy(s):
        """total energy (halo): star self energy, gas kinetic + gas in the star field + gas self energy. sum f E dV counts the self energy twice"""
        dm = 4*math.pi**2*s.f*np.diff(s.qi); e = float(np.sum(dm*s.Ec)); 
        w = 4*math.pi*s.w*(s.rho if s.box is None else s.rho-np.sum(s.w*s.rho)/np.sum(s.w)); return e-.5*float(np.sum(w*s.Uh))-GAM*s.M**3
    def step(s, dt):
        f, dM, l = fpstep(s.f, s.q, s.qi, s.p, s.pi, dt, s.K, s.box is None, *s.Lam()); return np.maximum(f, 0), 4*math.pi**2*dM, 4*math.pi**2*l
    def capture(s):
        """direct capture of two free waves with ejection of the third one, rate fitted in arXiv:2207.04057 fig. 10 (read by eye): dlnM/dt=(4 pi rho)^2/k^6 g(k r_s), g=min(5, 30 (k r_s)^4), r_s=2.679/M. Written through the phase density at the radius of influence: rho=pi^1.5 k^3 f0, k^2=2 J/f0, J=int f dE. The ejected wave carries the energy out of the halo"""
        i = int(np.argmax(s.mr > s.M)); s.Ei = E0 = s.U[i]+.5*s.M/s.r[i]; ok = s.Eg > E0; f = np.exp(np.interp(np.log(s.qg), np.log(s.q), np.log(s.f+1e-300), left=-690, right=-690))
        if ok.sum() < 3: return 0.
        J = float(np.trapezoid(f[ok], s.Eg[ok])); f0 = float(f[ok][0])+1e-300; k2 = 2*J/f0; x = math.sqrt(k2)*2.679/s.M; return s.M*(4*math.pi)**2*math.pi**3*f0**2*min(5., 30*x**4)
    def run(s, tmax, eps=.05, nmax=200000, log=None, stop=None):
        dt = 1e-6*tmax if s.prev is None else s.prev; H = []; k = 0
        while s.t < tmax and k < nmax:
            f, dM, l = s.step(dt); dm = np.diff(s.qi)*np.maximum(s.f, f); rel = float(np.sum(np.abs(f-s.f)*np.diff(s.qi)*(1+0*dm))/np.sum(dm)); loc = float(np.max(np.abs(f-s.f)/(np.maximum(f, s.f)+1e-3*np.max(dm)/np.diff(s.qi)))); err = max(loc/(4*eps), dM/max(s.M, 1e-9)/eps*2)
            if err > 1.5: dt *= max(.2, 1/err); continue
            if s.direct: r = s.capture()*dt*s.direct; s.M += r; s.Mdir += r; w = s.f**2*(s.Ec > s.Ei); g = 4*math.pi**2*np.sum(w*np.diff(s.qi)); f = np.maximum(f-2*r*w/g, 0) if g > 0 else f
            s.f = f; s.M += dM; s.lost += l; s.Elost += l*s.Eg[-1]; s.t += dt; k += 1; s.relax(2)
            if k % 10 == 0: H.append((s.t, s.M, s.gas(), s.energy(), s.lost, s.rh(), s.Eb, float(s.rho[len(s.r)//3]) if s.box is None else 0.))
            dt = min(dt*min(1.5, 1/max(err, .3)), tmax-s.t+1e-30 if tmax > s.t else dt)
            if stop and stop(s): break
        s.prev = dt; return np.array(H)
    def rh(s): return float(np.interp(.5*s.mr[-1], s.mr, s.r)) if s.box is None else 0.
def eddington(rho, U):
    """isotropic f(E) of a density profile in the potential U: f=(1/(sqrt8 pi^2)) d/dE int_E (d rho/dU)/sqrt(U-E) dU"""
    D = np.zeros(len(U))
    for i in range(len(U)-1): a = np.sqrt(np.maximum(U[i:]-U[i], 0)); D[i] = np.sum(np.diff(rho[i:])/np.diff(U[i:])*2*np.diff(a))
    return np.maximum(np.gradient(D, U)/(math.sqrt(8)*math.pi**2), 1e-300)
LC = 2.4; NB = 1.; NB = nb_star()
if __name__ == "__main__": print("soliton mu", S["mu"], "E/M^2", S["E"]/S["mu"]**2, "gamma", -S["E"]/S["mu"]**2/3, "n_b", NB)
