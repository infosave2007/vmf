"""Attractive one-loop self-interaction of delta from N: growth rate of short waves against H from the start of oscillations.
V1=-(g/64pi^2)[M^4(ln(M^2/m^2)-3/2)] with the constant and the delta^2 term removed, M^2=M_N^2+y^2 delta^2; Dirac g=4, y^2=8 pi alpha/beta; Majorana g=2, y^2=16 pi alpha/beta.
Nonrelativistic theory: largest growth rate = |d omega/d ln rho|, omega shift = (2/m) d<V1>/dA^2."""
from dlib import *
from d3_halos import SP_, load, LAMC
def run(m, lab, al, dirac=True, mN=.25, c4=0.):
    d = hist(m, al); A = d["A"]; mG = m*UN; bt = math.sqrt(1-4*mN*mN); y2 = (8 if dirac else 16)*math.pi*al/bt; gs = 4 if dirac else 2; th = (np.arange(400)+.5)*math.pi/400; r = MPL/mG
    def V1(a2):                                         # a2=A^2 in M_Pl^2; units m=1; field averages over the phase, quadratic term removed at zero amplitude
        x = y2*r*r*a2*np.cos(th)**2; M0 = mN**2; f = lambda M: M*M*(np.log(M)-1.5); return -gs/64/math.pi**2*np.mean(f(M0+x)-f(M0)-x*2*M0*(math.log(M0)-1))
    def om(a2):                                         # analytic: omega shift/m = -(g y^2/32 pi^2) <cos^2 F>, F=2[M ln M-M0 ln M0-x]; no numerical difference
        x = y2*r*r*a2*np.cos(th)**2; M0 = mN**2; F = 2*(M0*np.log1p(x/M0)+x*np.log(M0+x)-x); return -gs*y2/32/math.pi**2*float(np.mean(np.cos(th)**2*F))
    def growth(a2): x = y2*r*r*a2*np.cos(th)**2; M0 = mN**2; return abs(gs*y2/32/math.pi**2*float(np.mean(np.cos(th)**2*x*2*np.log(M0+x))))
    j = (A[:, 1] > .999*m) & (A[:, 2] < m) & (A[:, 5] > 0); N, H = A[j, 0], A[j, 2]/m; amp2 = np.where(A[j, 5] > 0, 2*A[j, 5]*A[j, 8]/m**2, 0); k = np.unique(np.geomspace(1, len(N), 300).astype(int)-1); N, H, amp2 = N[k], H[k], amp2[k]
    mu = np.array([growth(a) for a in amp2]); q = mu/H; I = float(np.trapezoid(q, N)); a0 = amp2[0]
    ls = load(m, lab); lam = LAMC*.0150; res = dict(m_GeV=mG, label=lab, alpha=al, dirac=dirac, y=math.sqrt(y2), y_delta0_over_m=math.sqrt(y2*a0)*r, V1_over_W_start=V1(a0)/(a0*r*r/4), rate_over_H_max=float(q.max()), exponent_total=I, needed_exponent=math.log(1/6e-5))
    ds = 2*lam**2; res["soliton_self_shift_over_gravity"] = float(abs(om(ds**2))/(.692*lam**2)); return res
if __name__ == "__main__":
    out = []
    for p in PTS:
        for D in (True, False): out.append(run(*p, dirac=D)); print({k: v if isinstance(v, (str, bool)) else float("%.3g" % v) for k, v in out[-1].items()}, flush=True)
    json.dump(out, open(os.path.join(D3, "d4_self.json"), "w"), indent=0, default=float)
