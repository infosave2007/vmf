#!/usr/bin/env python3
"""Own independent RMF toolkit (no repo imports): nuclear matter, beta equilibrium, TOV + tidal.
Units: MeV, natural (densities in MeV^3) unless suffixed fm3.
"""
import math
import numpy as np
from scipy.optimize import brentq, root
from scipy.integrate import solve_ivp

HC = 197.3269804
HC3 = HC**3
MN = 939.0
ME, MMU = 0.51099895, 105.6583755
# CODATA: G/c^4 * (1 MeV/fm^3) in km^-2 ; GM_sun/c^2 in km
KCONV = 6.67430e-11 / 299792458.0**4 * 1.602176634e-13 / 1e-45 * 1e6   # = 1.32379e-6 km^-2
MSUN_KM = 1.476625

def kin(kf, m):
    """one species, deg 2: returns (eps, P, n_s, E_F)"""
    if kf <= 0:
        return 0.0, 0.0, 0.0, m
    e = math.hypot(kf, m)
    lg = math.log((kf + e) / m) if m > 0 else 0.0
    eps = (kf * e * (2 * kf * kf + m * m) - m**4 * lg) / (8 * math.pi**2)
    prs = (kf * e * (2 * kf * kf - 3 * m * m) + 3 * m**4 * lg) / (24 * math.pi**2)
    ns = m * (kf * e - m * m * lg) / (2 * math.pi**2)
    return eps, prs, ns, e

# Published parameter sets, typed from memory of Chen & Piekarewicz PRC 90, 044305 (2014) Table / PLB 748 (2015)
SETS = {
    "NL3":       dict(ms=508.194, mv=782.501, mr=763.0, gs2=104.3871, gv2=165.5854, gr2=79.6000,  kap=3.8599, lam=-0.015905, zeta=0.0,    Lv=0.0),
    "FSUGold":   dict(ms=491.500, mv=782.500, mr=763.0, gs2=112.1996, gv2=204.5469, gr2=138.4701, kap=1.4203, lam=+0.023762, zeta=0.0600, Lv=0.030000),
    "IU-FSU":    dict(ms=491.500, mv=782.500, mr=763.0, gs2=99.4266,  gv2=169.8349, gr2=184.6877, kap=3.3808, lam=+0.000296, zeta=0.0300, Lv=0.046000),
    "FSUGold2":  dict(ms=497.479, mv=782.500, mr=763.0, gs2=108.0943, gv2=183.7893, gr2=80.4656,  kap=3.0029, lam=-0.000533, zeta=0.0256, Lv=0.000823),
    "FSUGarnet": dict(ms=496.939, mv=782.500, mr=763.0, gs2=110.3492, gv2=187.6947, gr2=192.9274, kap=3.2602, lam=-0.003551, zeta=0.0235, Lv=0.043377),
}
# Published saturation properties (from memory; n0 fm^-3, E/A, K, J, L MeV, M*/M)
PUBLISHED = {
    "NL3":       dict(n0=0.148, EA=-16.24, K=271.5, J=37.29, L=118.2, Mst=0.595),
    "FSUGold":   dict(n0=0.148, EA=-16.30, K=230.0, J=32.59, L=60.5,  Mst=0.610),
    "IU-FSU":    dict(n0=0.155, EA=-16.40, K=231.2, J=31.30, L=47.2,  Mst=0.609),
    "FSUGold2":  dict(n0=0.1505, EA=-16.28, K=238.0, J=37.62, L=112.8, Mst=0.593),
    "FSUGarnet": dict(n0=0.153, EA=-16.23, K=229.5, J=30.92, L=51.0,  Mst=0.578),
}

def rmf_state(par, n_p, n_n):
    """Standard FSU-type RMF. Returns dict(eps, mu_p, mu_n, Mst, W, B, Phi)."""
    cs = par["ms"]**2 / par["gs2"]; cv = par["mv"]**2 / par["gv2"]; cr = par["mr"]**2 / par["gr2"]
    kap, lam, zeta, Lv = par["kap"], par["lam"], par["zeta"], par["Lv"]
    kp = (3 * math.pi**2 * n_p) ** (1 / 3) if n_p > 0 else 0.0
    kn = (3 * math.pi**2 * n_n) ** (1 / 3) if n_n > 0 else 0.0
    nB = n_p + n_n; n3h = 0.5 * (n_p - n_n)
    def fphi(phi):
        m = MN - phi
        return cs * phi + 0.5 * kap * phi**2 + lam / 6 * phi**3 - kin(kp, m)[2] - kin(kn, m)[2]
    # physical branch: smallest positive root of the gap equation, scanned from Phi=0 upward
    grid = np.linspace(0.0, MN - 1e-3, 400)
    vals = [fphi(x) for x in grid]
    phi = None
    for i in range(len(grid) - 1):
        if vals[i] <= 0 < vals[i + 1] or (vals[i] < 0 <= vals[i + 1]):
            phi = brentq(fphi, grid[i], grid[i + 1], xtol=1e-12); break
    if phi is None:
        raise RuntimeError("no scalar root")
    def fW(W):
        B = n3h / (cr + 2 * Lv * W * W)
        return cv * W + zeta / 6 * W**3 + 2 * Lv * B * B * W - nB
    hi = max(200.0, 2 * nB / cv)
    W = brentq(fW, 0.0, hi, xtol=1e-12)
    B = n3h / (cr + 2 * Lv * W * W)
    m = MN - phi
    ep, _, _, Ep = kin(kp, m); en, _, _, En = kin(kn, m)
    eps = (ep + en + 0.5 * cs * phi**2 + kap / 6 * phi**3 + lam / 24 * phi**4 + 0.5 * cv * W**2 + zeta / 8 * W**4
           + 0.5 * cr * B**2 + 3 * Lv * W**2 * B**2)
    return dict(eps=eps, mu_p=Ep + W + 0.5 * B, mu_n=En + W - 0.5 * B, Mst=m / MN, W=W, B=B, Phi=phi,
                S=None, kf=(kp, kn))

def nvg_state_factory(fp, freezeW=False):
    """NVG two-condensate model from frozen parameter dict (keys as repo to_frozen_dict)."""
    W0, lamW = fp["W0_MeV"], fp["lam_W"]
    gW = fp["g_W"]; q = fp["q_phi"]
    c2, b3, b4, b6 = fp["c2_MeV2"], fp["b3"], fp["b4"], fp["b6_MeV_minus2"]
    gom, grho, zg, Lv, mrho = fp["g_omega"], fp["g_rho"], fp["zeta_g"], fp["Lambda_v"], fp["m_rho_MeV"]
    cLV = 2 * Lv * gom**2 * grho**2
    last = {"g": None}
    def state(n_p, n_n, guess=None):
        kp = (3 * math.pi**2 * n_p) ** (1 / 3) if n_p > 0 else 0.0
        kn = (3 * math.pi**2 * n_n) ** (1 / 3) if n_n > 0 else 0.0
        nB, n3 = n_p + n_n, n_p - n_n
        def res(x):
            W, P, A = x
            if freezeW: W = W0
            M = gW * W - P
            if M <= 0.5 or W <= 1: return [1e6, 1e6, 1e6]
            ns = kin(kp, M)[2] + kin(kn, M)[2]
            r0 = 0.5 * grho * n3 / (mrho**2 + cLV * A * A)
            rW = (x[0] - W0) * 1e-2 if freezeW else (lamW * W * (W * W - W0 * W0) + gW * ns - q * q * W * A * A) / 1e8
            rP = (c2 * P + b3 * MN * P**2 + b4 * P**3 + b6 * P**5 - ns) / 1e7
            rA = ((q * q * W * W + zg * q**4 * A * A + cLV * r0 * r0) * A - gom * nB) / 1e8
            return [rW, rP, rA]
        x = nB / (0.16 * HC3)
        cands = []
        if guess is not None: cands.append(guess)
        if last["g"] is not None: cands.append(last["g"])
        cands.append([W0, min(356.0 * x ** (1 / 3), 0.95 * MN), 23.3 * x ** (0.45 if x > 1 else 0.85)])
        sol = None
        for g in cands:
            s = root(res, g, method="hybr", tol=1e-13)
            if max(abs(v) for v in res(s.x)) < 1e-9 and s.x[1] > 0 and s.x[2] > 0:
                sol = s; break
        if sol is None:
            raise RuntimeError(f"NVG state not converged at n={nB/HC3}")
        W, P, A = sol.x
        if freezeW: W = W0
        last["g"] = [W, P, A]
        M = gW * W - P
        r0 = 0.5 * grho * n3 / (mrho**2 + cLV * A * A)
        ep, _, _, Ep = kin(kp, M); en, _, _, En = kin(kn, M)
        eps = (ep + en + 0.25 * lamW * (W * W - W0 * W0)**2 + 0.5 * c2 * P**2 + b3 * MN * P**3 / 3 + 0.25 * b4 * P**4 + b6 * P**6 / 6
               + 0.5 * q * q * W * W * A * A + 0.75 * zg * q**4 * A**4 + 0.5 * mrho**2 * r0**2 + 1.5 * cLV * A * A * r0 * r0)
        return dict(eps=eps, mu_p=Ep + gom * A + 0.5 * grho * r0, mu_n=En + gom * A - 0.5 * grho * r0, Mst=M / MN,
                    W=W, A0=A, Phi=P, rho0=r0, kf=(kp, kn))
    return state

def saturation(state):
    """state(n_p,n_n) in natural units. Returns n0, E/A, K, M*, J, L (own finite differences on E/A)."""
    ea = lambda nf, d=0.0: state(0.5 * (1 - d) * nf * HC3, 0.5 * (1 + d) * nf * HC3)["eps"] / (nf * HC3) - MN
    # P=0 <=> d(E/A)/dn = 0
    dEA = lambda nf: (ea(nf + 1e-4) - ea(nf - 1e-4)) / 2e-4
    n0 = brentq(dEA, 0.12, 0.19, xtol=1e-10)
    h = 0.002
    K = 9 * n0**2 * (-ea(n0 + 2*h) + 16*ea(n0 + h) - 30*ea(n0) + 16*ea(n0 - h) - ea(n0 - 2*h)) / (12 * h * h)
    d = 0.05
    S = lambda nf: (ea(nf, d) - ea(nf)) / d**2           # includes small delta^4 contamination ~1e-3 relative
    S4 = lambda nf: (4 * (ea(nf, d/2) - ea(nf)) / (d/2)**2 - (ea(nf, d) - ea(nf)) / d**2) / 3   # Richardson
    J = S4(n0)
    L = 3 * n0 * (S4(n0 + h) - S4(n0 - h)) / (2 * h)
    Ksym = 9 * n0**2 * (S4(n0 + h) - 2 * S4(n0) + S4(n0 - h)) / h**2
    return dict(n0=n0, EA=ea(n0), K=K, Mst=state(0.5 * n0 * HC3, 0.5 * n0 * HC3)["Mst"], J=J, L=L, Ksym=Ksym)

def beta_point(state, nf):
    n = nf * HC3
    def lept(mu):
        ne = max(mu * mu - ME * ME, 0.0) ** 1.5 / (3 * math.pi**2)
        nm = max(mu * mu - MMU * MMU, 0.0) ** 1.5 / (3 * math.pi**2)
        return ne, nm
    def f(xp):
        st = state(xp * n, (1 - xp) * n)
        mu = st["mu_n"] - st["mu_p"]
        ne, nm = lept(mu) if mu > 0 else (0.0, 0.0)
        return (ne + nm) / n - xp
    xp = brentq(f, 1e-5, 0.49, xtol=1e-12)
    st = state(xp * n, (1 - xp) * n)
    mu = st["mu_n"] - st["mu_p"]
    eps = st["eps"]; prs = st["mu_p"] * xp * n + st["mu_n"] * (1 - xp) * n - st["eps"]
    for m in (ME, MMU):
        if mu > m:
            kf = math.sqrt(mu * mu - m * m); e, p_, _, _ = kin(kf, m); eps += e; prs += p_
    kfe = math.sqrt(max(mu * mu - ME * ME, 0.0))
    return dict(n=nf, xp=xp, eps=eps / HC3, P=prs / HC3, mu_e=mu, durca=(st["kf"][0] + kfe - st["kf"][1]))

# Douchin-Haensel SLy4 crust table (rho g/cm^3, P dyn/cm^2), retyped subset identical to repo table (data, not code)
DH = np.array([[1.044e4,9.744e18],[2.622e4,4.968e19],[6.587e4,2.431e20],[1.654e5,1.151e21],[4.156e5,5.266e21],[1.044e6,2.318e22],
 [2.622e6,9.755e22],[6.588e6,3.911e23],[1.655e7,1.496e24],[4.156e7,5.499e24],[1.044e8,1.959e25],[2.622e8,6.819e25],[6.588e8,2.333e26],
 [1.655e9,7.888e26],[4.156e9,2.641e27],[1.044e10,8.779e27],[2.622e10,2.900e28],[6.588e10,9.537e28],[1.655e11,3.124e29],[4.000e11,7.640e29],
 [6.193e11,9.018e29],[1.000e12,1.150e30],[2.000e12,1.940e30],[4.691e12,4.993e30],[9.611e12,1.253e31],[1.496e13,2.335e31],[2.210e13,4.079e31],
 [3.428e13,7.694e31],[5.206e13,1.430e32],[7.767e13,2.624e32],[1.000e14,3.850e32],[1.269e14,5.560e32]])
DH_E = DH[:, 0] / 1.78266192e12; DH_P = DH[:, 1] / 1.602176634e33

class EOSTable:
    def __init__(self, core_p, core_e, join_frac=0.98):
        m = (DH_P < core_p[0] * join_frac) & (DH_E < core_e[0])   # own rule: keep eps monotone at the junction
        self.n_crust_dropped_for_monotonic_eps = int(np.sum((DH_P < core_p[0] * join_frac) & ~(DH_E < core_e[0])))
        self.lp = np.log(np.concatenate([DH_P[m], core_p])); self.le = np.log(np.concatenate([DH_E[m], core_e]))
        assert np.all(np.diff(self.lp) > 0) and np.all(np.diff(self.le) > 0)
        self.pmax = float(core_p[-1])
    def eps_dedp(self, P):
        lp = math.log(P)
        i = int(np.searchsorted(self.lp, lp)) - 1
        i = min(max(i, 0), len(self.lp) - 2)
        sl = (self.le[i + 1] - self.le[i]) / (self.lp[i + 1] - self.lp[i])
        e = math.exp(self.le[i] + sl * (lp - self.lp[i]))
        return e, sl * e / P

def tov(eos, pc, psurf=1e-9, rtol=1e-9):
    """Own TOV + first-order (I) + tidal y. Returns M[Msun], R[km], Lambda, Ibar=I/M^3."""
    def rhs(r, v):
        m, P, y, w, dw = v           # m in km, P in MeV/fm3, w = frame-drag omega-bar, dw = dw/dr
        e, dedp = eos.eps_dedp(max(P, psurf * 0.5))
        ek, pk = e * KCONV, P * KCONV
        one = 1 - 2 * m / r
        dm = 4 * math.pi * r * r * ek
        dP = -(ek + pk) * (m + 4 * math.pi * r**3 * pk) / (r * r * one) / KCONV
        F = (1 - 4 * math.pi * r * r * (ek - pk)) / one
        Q = 4 * math.pi * (5 * ek + 9 * pk + (ek + pk) * dedp) / one - 6 / (r * r * one) - (2 * (m + 4 * math.pi * r**3 * pk) / (r * r * one))**2
        dy = -(y * y + y * F + r * r * Q) / r
        # Hartle: (1/r^4) d/dr (r^4 j dw/dr) + (4/r) dj/dr w = 0, j = e^{-nu/2} sqrt(1-2m/r); use dj/j = -4 pi r (e+p)/(1-2m/r)
        dlnj = -4 * math.pi * r * (ek + pk) / one
        ddw = -(4 / r + dlnj) * dw - (4 / r) * dlnj * w
        return [dm, dP, dy, dw, ddw]
    ev = lambda r, v: v[1] - psurf
    ev.terminal = True; ev.direction = -1
    r0 = 1e-5
    sol = solve_ivp(rhs, (r0, 40.0), [0.0, pc, 2.0, 1.0, 0.0], method="DOP853", rtol=rtol, atol=1e-14, events=[ev], max_step=0.05)
    R = sol.t[-1]; m, _, y, w, dw = sol.y[:, -1]
    C = m / R
    fac = 1 - 2 * C
    num = (8 / 5) * C**5 * fac**2 * (2 + 2 * C * (y - 1) - y)
    den = (2 * C * (6 - 3 * y + 3 * C * (5 * y - 8)) + 4 * C**3 * (13 - 11 * y + C * (3 * y - 2) + 2 * C * C * (1 + y))
           + 3 * fac**2 * (2 - y + 2 * C * (y - 1)) * math.log(fac))
    k2 = num / den
    J = R**4 * dw / 6.0                     # outside: w = Omega - 2J/r^3
    Om = w + 2 * J / R**3
    I = J / Om                               # km^3 (G=c=1)
    return dict(M=m / MSUN_KM, R=R, Lam=(2 / 3) * k2 / C**5, Ibar=I / m**3, I_km3=I, k2=k2, C=C)

def star_summary(state, n_start=0.075, n_max=1.45, npts=150, join_frac=0.98):
    ns = np.unique(np.concatenate([np.linspace(n_start, 0.30, 46), np.linspace(0.30, n_max, npts)]))
    rows = []
    for nf in ns:
        try:
            rows.append(beta_point(state, float(nf)))
        except Exception:
            break
    cp = np.array([r["P"] for r in rows]); ce = np.array([r["eps"] for r in rows]); cn = np.array([r["n"] for r in rows])
    keep = np.concatenate([[True], np.diff(cp) > 0])
    eos = EOSTable(cp[keep], ce[keep], join_frac)
    cs2 = np.gradient(cp, ce)
    pcs = np.geomspace(8.0, min(cp[-1] * 0.97, 1200.0), 40)
    st = [tov(eos, float(pc), rtol=1e-8) for pc in pcs]
    ms = np.array([s["M"] for s in st])
    i = int(np.argmax(ms))
    from scipy.optimize import minimize_scalar
    lo, hi = pcs[max(i - 1, 0)], pcs[min(i + 1, len(pcs) - 1)]
    r = minimize_scalar(lambda pc: -tov(eos, pc, rtol=1e-9)["M"], bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
    smax = tov(eos, r.x)
    out = dict(M_max=smax["M"], R_Mmax=smax["R"], Pc_max=float(r.x), n_c_max=float(np.interp(r.x, cp, cn)),
               max_cs2_core_below_ncmax=float(np.max(cs2[cn <= np.interp(r.x, cp, cn)])), max_cs2_table=float(np.max(cs2)))
    for mt in (1.3381, 1.4):
        if smax["M"] > mt:
            j = int(np.searchsorted(ms[: i + 1], mt))
            pc = brentq(lambda x: tov(eos, x, rtol=1e-9)["M"] - mt, pcs[max(j - 1, 0)], pcs[j], xtol=1e-6)
            s = tov(eos, pc, rtol=1e-10)
            out[f"M{mt}"] = dict(R=s["R"], Lam=s["Lam"], Ibar=s["Ibar"], I_1e45_gcm2=s["I_km3"] * 1e9 * 299792458.0**2 / 6.67430e-11 * 1e7 / 1e45,
                                 Pc=pc, n_c=float(np.interp(pc, cp, cn)))
    # direct Urca onset
    du = [r["durca"] for r in rows]
    for a, b in zip(rows[:-1], rows[1:]):
        if a["durca"] < 0 <= b["durca"]:
            out["n_durca"] = float(a["n"] + (b["n"] - a["n"]) * (-a["durca"]) / (b["durca"] - a["durca"]))
            if np.interp(out["n_durca"], cn, cp) < r.x:
                out["M_durca"] = tov(eos, float(np.interp(out["n_durca"], cn, cp)))["M"]
            break
    out["P_join"] = float(cp[0]); out["n_join"] = float(cn[0])
    return out
