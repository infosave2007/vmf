"""Independent verifier code for T2 (does not import worker code).
Hand-derived closed form: mu(r)=m(r)/r, Omega=(a mu' + sqrt(-r mu'))/(r + a^2 mu'),
E=-(g_tt+g_tphi Omega)/sqrt(N). ISCO = outermost zero of dE/dr found from a DENSE scan
(also counts all sign changes of dE/dr between horizon and r=60 to detect split stable regions).
a_max from polynomial r^6 - r^5 + 4 l2 r^3 - 8 l2 r^2 + 4 l2^2 = 0 (F'(r)=0).
"""
import mpmath as mp
mp.mp.dps = 40
GKM = mp.mpf("1.476625038")

def mu(r, l2):  # m/r
    return r**2 / (r**3 + 2*l2)

def dmu(r, l2):
    return (2*r*(r**3 + 2*l2) - 3*r**4) / (r**3 + 2*l2)**2  # = (4 l2 r - r^4)/(...)^2

def E_of(r, a, l2):
    u, du = mu(r, l2), dmu(r, l2)
    if du >= 0:
        return None
    Om = (a*du + mp.sqrt(-r*du)) / (r + a*a*du)
    gtt, gtp, gpp = -1 + 2*u, -2*a*u, r*r + a*a + 2*a*a*u
    N = -(gtt + 2*gtp*Om + gpp*Om**2)
    if N <= 0:
        return None
    return -(gtt + gtp*Om) / mp.sqrt(N)

def amax(l2):
    l2 = mp.mpf(l2)
    if l2 == 0:
        return mp.mpf(1), mp.mpf(1)
    roots = mp.polyroots([1, -1, 0, 4*l2, -8*l2, 0, 4*l2**2], maxsteps=200, extraprec=200)
    best = (None, mp.mpf(-1))
    for z in roots:
        if abs(mp.im(z)) < mp.mpf(10)**-25 and mp.re(z) > 0:
            r = mp.re(z)
            F = 2*r*r*mu(r, l2)*r/r - r*r  # 2 r m - r^2 = 2 r^2 mu - r^2
            F = 2*r*r*mu(r, l2) - r*r
            if F > best[1]:
                best = (r, F)
    return best[0], (mp.sqrt(best[1]) if best[1] > 0 else mp.mpf(0))

def rplus(a, l2):
    rs, am = amax(l2)
    D = lambda r: r*r - 2*r*r*mu(r, l2) + a*a
    if l2 == 0:
        return 1 + mp.sqrt(1 - a*a)
    lo, hi = rs, mp.mpf(3)  # D(rs) <= 0 < D(3); bisection
    for _ in range(200):
        m = (lo+hi)/2
        if D(m) > 0: hi = m
        else: lo = m
    return hi

def dEdr(r, a, l2):
    return mp.diff(lambda x: E_of(x, a, l2), r)

def isco(a, l2, nscan=1500, rmax=60, return_changes=False):
    a, l2 = mp.mpf(a), mp.mpf(l2)
    rp = rplus(a, l2)
    # log grid in x=r-rp from rmax down to 1e-12
    xs = [mp.mpf(rmax) * mp.power(mp.mpf(10)**-13/rmax, mp.mpf(k)/nscan) for k in range(nscan+1)]
    vals = []
    for x in xs:
        r = rp + x
        e = E_of(r, a, l2)
        if e is None:
            vals.append((r, None)); continue
        vals.append((r, dEdr(r, a, l2)))
    # sign pattern: + (stable, dE/dr>0), - (unstable), 0 (no circular orbit)
    pat = []
    for r, d in vals:
        s = 'n' if d is None else ('+' if d > 0 else '-')
        if not pat or pat[-1][0] != s:
            pat.append((s, r))
    # outermost transition from '+' to non '+'
    for i, (r, d) in enumerate(vals):
        if d is None or d <= 0:
            r_out, r_in = vals[i-1][0], r
            break
    if d is not None:
        rr = mp.findroot(lambda x: dEdr(x, a, l2), (r_in, r_out), solver="anderson")
    else:
        lo, hi = r_in, r_out
        for _ in range(120):
            m = (lo+hi)/2
            e = E_of(m, a, l2)
            if e is None or dEdr(m, a, l2) <= 0: lo = m
            else: hi = m
        rr = hi
    E = E_of(rr, a, l2)
    out = {"r": rr, "E": E, "eta": 1-E, "rp": rp}
    if return_changes:
        out["pattern"] = [(s, float(r)) for s, r in pat]
    return out

def kerr(a):
    a = mp.mpf(a); s = mp.sign(a) if a != 0 else 1; aa = abs(a)
    z1 = 1 + mp.cbrt(1-aa*aa)*(mp.cbrt(1+aa)+mp.cbrt(1-aa))
    z2 = mp.sqrt(3*aa*aa+z1*z1)
    r = 3 + z2 - s*mp.sqrt((3-z1)*(3+z1+2*z2))
    return r, 1 - mp.sqrt(1-2/(3*r))

def kerr_inv_eta(eta):
    return mp.findroot(lambda a: kerr(a)[1]-eta, (mp.mpf(-0.999999), mp.mpf(1)-mp.mpf(10)**-30), solver="anderson")

def l2_of(ell, M):
    return (mp.mpf(ell)/(GKM*mp.mpf(M)))**2
