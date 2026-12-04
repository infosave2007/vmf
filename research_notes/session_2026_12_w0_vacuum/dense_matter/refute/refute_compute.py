#!/usr/bin/env python3
"""Independent refutation checks for dense_matter/ (own Fermi gas, own TOV, own Bridge8 minimiser).
Only the Bridge8 *parameters* are taken from the author's calibration routine."""
import json, math, sys, time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

OUT = "/home/user/vmf/research_notes/session_2026_12_w0_vacuum/dense_matter/refute/refute_numbers.json"
T0 = time.time()
HC = 197.3269804; HC3 = HC ** 3
W0 = 859.0; LAM = 1.05; MN = 939.0; MOM = 782.6
N0 = 0.16 * HC3
PI2 = math.pi ** 2
res = {}


def dump():
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, default=float)


def U(y, pot):
    y = np.asarray(y, float)
    if pot == "quartic":
        return LAM * W0 ** 4 * (y * y - 1) ** 2 / 4
    E = {"MS517": 517.0282 ** 4, "MS250": 250.0 ** 4}[pot]
    ys = np.where(y > 0, y, 1.0)
    return E * (1 + np.where(y > 0, ys ** 4 * (4 * np.log(ys) - 1), 0.0))


def kin(n, M, g=4):
    """eps_kin, p_kin, E_F for degenerate gas (own implementation)."""
    n = np.asarray(n, float); M = np.abs(np.asarray(M, float))
    k = np.cbrt(6 * PI2 * n / g)
    E = np.sqrt(k * k + M * M)
    L = np.where(M > 0, M ** 4 * np.log((k + E) / np.where(M > 0, M, 1)), 0.0)
    eps = g / (16 * PI2) * (k * E * (2 * k * k + M * M) - L)
    p = g / (48 * PI2) * (k * E * (2 * k * k - 3 * M * M) + 3 * L)
    return eps, p, E


# ============================================================ 1. one-component action, both ensembles
def eps1(n, y, Cv, pot):
    y = np.asarray(y, float)
    return kin(n, MN * y)[0] + U(y, pot) + 0.5 * Cv * n * n / (y * y)


def n_of_mu(mu, y, Cv, iters=200):
    """solve E_F(n, M_N y) + Cv n / y^2 = mu (vectorised bisection); n = 0 if M_N y >= mu."""
    y = np.asarray(y, float)
    hi = np.minimum(mu * y * y / Cv, 2 * mu ** 3 / (3 * PI2)) * 1.0000001
    lo = np.zeros_like(y)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f = kin(mid, MN * y)[2] + Cv * mid / (y * y) - mu
        lo = np.where(f < 0, mid, lo); hi = np.where(f < 0, hi, mid)
    n = 0.5 * (lo + hi)
    return np.where(MN * y >= mu, 0.0, n)


yg = np.geomspace(1e-5, 15.0, 4000)
one = {}
for gname, g in (("g10.12", 10.12), ("g12.2076_bridge8", 12.2076)):
    Cv = g ** 2 / MOM ** 2
    for pot in ("quartic", "MS517", "MS250"):
        key = f"{gname}|{pot}|snm"
        xs = np.geomspace(0.05, 1e4, 45)
        rows = []
        for x in xs:
            n = x * N0
            e = eps1(n, yg, Cv, pot)
            i = int(np.argmin(e))
            r = minimize_scalar(lambda yy: float(eps1(n, yy, Cv, pot)), bounds=(yg[max(i - 1, 0)], yg[min(i + 1, len(yg) - 1)]), method="bounded",
                                options={"xatol": 1e-10})
            inner = np.where((e[1:-1] < e[:-2]) & (e[1:-1] <= e[2:]))[0] + 1
            rows.append({"x": float(x), "y_glob": float(r.x), "n_local_minima": int(len(inner)),
                         "local_min_y_le_0.1": bool(np.any(yg[inner] <= 0.1)), "eps_y1e-5_over_eps_min": float(e[0] / r.fun)})
        ygl = np.array([r["y_glob"] for r in rows])
        above = [r["x"] for r in rows if r["y_glob"] > 1]
        # grand canonical: Omega(mu, y) = min_n [eps - mu n]
        gc = []
        for mu in (960.0, 1200.0, 2000.0, 5000.0, 2e4, 1e5):
            nn = n_of_mu(mu, yg, Cv)
            Om = eps1(nn, yg, Cv, pot) - mu * nn
            j = int(np.argmin(Om))
            n_opt = float(nn[j])
            # canonical global y at that n
            if n_opt > 0:
                ec = eps1(n_opt, yg, Cv, pot); yc = float(yg[int(np.argmin(ec))])
            else:
                yc = None
            # envelope-theorem check dOmega/dy|mu vs deps/dy|n at y = 0.5
            h = 1e-6
            nm = float(n_of_mu(mu, np.array([0.5]), Cv)[0])
            dOm = (float(eps1(n_of_mu(mu, np.array([0.5 + h]), Cv)[0], 0.5 + h, Cv, pot) - mu * n_of_mu(mu, np.array([0.5 + h]), Cv)[0])
                   - float(eps1(n_of_mu(mu, np.array([0.5 - h]), Cv)[0], 0.5 - h, Cv, pot) - mu * n_of_mu(mu, np.array([0.5 - h]), Cv)[0])) / (2 * h)
            deps = float(eps1(nm, 0.5 + h, Cv, pot) - eps1(nm, 0.5 - h, Cv, pot)) / (2 * h)
            # brute-force Legendre check at y = 0.5
            ngrid = np.linspace(0, 1.2 * max(nm, 1.0), 200001)
            bf = float(np.min(eps1(ngrid, 0.5, Cv, pot) - mu * ngrid))
            # naive trap: n frozen at n(mu, y=1) inside -V while varying y at fixed mu
            n1 = float(n_of_mu(mu, np.array([1.0]), Cv)[0])
            mu_kin = mu - Cv * n1
            ytrap = np.geomspace(1e-3, 2, 400)
            Mk = MN * ytrap
            kf = np.sqrt(np.maximum(mu_kin ** 2 - Mk ** 2, 0))
            nk = 4 * kf ** 3 / (6 * PI2)
            ek, pk, _ = kin(nk, Mk)
            Om_naive = -(pk + 0.5 * Cv * n1 ** 2 / ytrap ** 2 - U(ytrap, pot))
            gc.append({"mu": mu, "y_opt_GC": float(yg[j]), "n_opt_over_n0": n_opt / N0, "y_glob_canonical_at_same_n": yc,
                       "Omega_y_to_0_minus_U0": float(Om[0] - U(0.0, pot)), "n_at_y_1e-5": float(nn[0] / N0),
                       "envelope_dOmega_dy_mu": dOm, "envelope_deps_dy_n": deps, "legendre_bruteforce_rel": float(bf / float(eps1(nm, 0.5, Cv, pot) - mu * nm) - 1),
                       "naive_trap_y_opt": float(ytrap[int(np.argmin(Om_naive))]), "naive_trap_Omega_at_y1e-3_MeV4": float(Om_naive[0])})
        one[key] = {"min_y_glob": float(ygl.min()), "y_glob_at_1e4n0": float(ygl[-1]), "first_x_y_gt_1": (above[0] if above else None),
                    "any_local_min_y_le_0.1": any(r["local_min_y_le_0.1"] for r in rows), "GC": gc,
                    "rows_sample": [rows[k] for k in (0, 10, 20, 25, 30, 44)]}
        print(f"[{time.time()-T0:6.1f}s] {key} min_y {ygl.min():.5f} y(1e4) {ygl[-1]:.3f} first>1 {above[0] if above else None}", flush=True)
res["one_component"] = one
# finite-size regulator of the 'divergence': uniform W=0 sphere of radius R, massless vector => eps_V = g^2 n^2 R^2 / 5
fs = {}
for Rkm in (0.01, 1.0, 2.2017):
    R = Rkm * 1e18 / HC  # MeV^-1
    fs[f"R={Rkm}km"] = {"coulomb_over_massive_ratio_(2/5)(m_omega R)^2": 0.4 * (MOM * R) ** 2}
res["finite_size_vector"] = fs
dump()

# ============================================================ 2. bag stars, own TOV (geometric units, km)
MEVFM3_TO_KM2 = 1.602176634e32 * 6.67430e-11 / 2.99792458e8 ** 4 * 1e6
MSUN_KM = 1.476625


def tov_bag(Pc, B, p_stop=None, rmax=1e3):
    """eps = 4B + 3p (conformal bag; valid for p >= -B), all in km^-2."""
    def rhs(r, v):
        m, p = v
        e = 4 * B + 3 * p
        if r - 2 * m <= 0:
            return [0, 0]
        return [4 * math.pi * r * r * e, -(e + p) * (m + 4 * math.pi * r ** 3 * p) / (r * (r - 2 * m))]
    r0 = 1e-8
    ec = 4 * B + 3 * Pc
    def surf(r, v): return v[1]
    surf.terminal = True; surf.direction = -1
    def hor(r, v): return r - 2 * v[0] - 1e-9
    hor.terminal = True
    sol = solve_ivp(rhs, (r0, rmax), [4 / 3 * math.pi * r0 ** 3 * ec, Pc], method="DOP853", rtol=1e-11, atol=1e-30,
                    events=[surf, hor], max_step=rmax / 2000)
    return sol


def bag_Mmax(B_mevfm3):
    B = B_mevfm3 * MEVFM3_TO_KM2
    def negM(lx):
        s = tov_bag(10 ** lx * B, B)
        return -s.y_events[0][0][0] if s.t_events[0].size else 0.0
    xs = np.linspace(-1, 2, 31)
    Ms = [-negM(x) for x in xs]
    i = int(np.argmax(Ms))
    r = minimize_scalar(negM, bounds=(xs[i - 1], xs[i + 1]), method="bounded", options={"xatol": 1e-7})
    s = tov_bag(10 ** r.x * B, B)
    return {"M_max_Msun": float(s.y_events[0][0][0] / MSUN_KM), "R_km": float(s.t_events[0][0]), "Pc_over_B": float(10 ** r.x)}


U0 = LAM * W0 ** 4 / 4
bag = {}
for name, B4 in (("witten_145", 145.0 ** 4), ("quartic_U0", U0), ("MS517", 517.0282 ** 4), ("MS250", 250.0 ** 4)):
    Bf = B4 / HC3
    r = bag_Mmax(Bf)
    rho = Bf * MEVFM3_TO_KM2
    ell = math.sqrt(3 / (8 * math.pi * rho))
    Mcrit = 3 * math.sqrt(3) / 4 * ell / MSUN_KM
    r.update({"B_MeV_fm3": Bf, "ell_km": ell, "M_crit_Msun": Mcrit, "Mmax_over_Mcrit": r["M_max_Msun"] / Mcrit, "R_over_ell": r["R_km"] / ell,
              "Mmax_sqrtB": r["M_max_Msun"] * math.sqrt(Bf)})
    bag[name] = r
    print(f"[{time.time()-T0:6.1f}s] bag {name}: {r}", flush=True)
# E/A at p = 0: SNM massless -> mu = (6 pi^2 B)^(1/4); beta (n p e mu, massless nucleons) -> E/A = mu_n at p = 0
def beta_EA(B4):
    def lep(mue):
        out_n, out_p = 0.0, 0.0
        for m in (0.511, 105.658):
            if mue > m:
                k = math.sqrt(mue * mue - m * m)
                out_n += k ** 3 / (3 * PI2)
                out_p += (k * mue * (2 * k * k - 3 * m * m) + 3 * m ** 4 * math.log((k + mue) / m)) / (24 * PI2)
        return out_n, out_p
    def comp(mun):
        mue = brentq(lambda me: max(mun - me, 0) ** 3 / (3 * PI2) - lep(me)[0], 0, mun)
        mup = mun - mue
        return (mun ** 4 + mup ** 4) / (12 * PI2) + lep(mue)[1] - B4
    return brentq(comp, 100, 5000)
for name, B4 in (("quartic_U0", U0), ("MS517", 517.0282 ** 4), ("MS250", 250.0 ** 4)):
    bag[name]["E_per_A_snm_p0"] = (6 * PI2 * B4) ** 0.25
    bag[name]["E_per_A_beta_p0"] = beta_EA(B4)
res["bag"] = bag
dump()

# ============================================================ 3. vacuum + matter: local w and TOV with negative central pressure
B = U0 / HC3 * MEVFM3_TO_KM2
th = {}
for frac in (0.01, 0.1, 0.5):
    rho_m = frac * U0
    th[f"local_w_rho_m={frac}B"] = (-U0 + rho_m / 3) / (U0 + rho_m)
for frac in (0.01, 0.5, 0.9):
    Pc = (-1 + frac / 3) * B  # p_c = -B + rho_m/3, rho_m = frac B
    s = tov_bag(Pc, B, rmax=20.0)
    th[f"TOV_pc<0_rho_m={frac}B"] = {"p_c_over_B": Pc / B, "reached_p=0_surface": bool(s.t_events[0].size > 0),
                                      "max_p_over_B": float(np.max(s.y[1]) / B), "r_end_km": float(s.t[-1]),
                                      "horizon_event": bool(s.t_events[1].size > 0), "status": int(s.status)}
res["theorem"] = th
dump()
print(f"[{time.time()-T0:6.1f}s] theorem {th}", flush=True)

# ============================================================ 4. Bridge8 W at 10 n0 (own minimiser)
sys.path.insert(0, "/home/user/vmf/verification")
import nvg_unified_calibration_envelope_probe as b6
import nvg_two_condensate_unified_audit as law2
p = b6.calibrate_envelope_point(0.16, 0.62, 60.0, zeta_rmf=0.0165)
pp = {k: getattr(p, k) for k in ("W0", "lam_W", "g_W", "q_phi", "g_omega", "zeta_g", "c2", "b3", "b4", "b6", "M_N")}
res["bridge8_params_used"] = pp


def Uch(Phi):
    return 0.5 * p.c2 * Phi ** 2 + p.b3 * p.M_N * Phi ** 3 / 3 + 0.25 * p.b4 * Phi ** 4 + p.b6 * Phi ** 6 / 6


def UW(W, pot):
    return U(W / p.W0, pot) if pot != "quartic" else 0.25 * p.lam_W * (W * W - p.W0 ** 2) ** 2


def Fvec(W, n):
    a2 = (p.q_phi * W) ** 2; a4 = p.zeta_g * p.q_phi ** 4
    hi = (p.g_omega * n / a4) ** (1 / 3) * 1.01 + 1.0
    A0 = brentq(lambda A: (a2 + a4 * A * A) * A - p.g_omega * n, 0.0, hi, xtol=1e-14, rtol=1e-15)
    return 0.5 * a2 * A0 ** 2 + 0.75 * a4 * A0 ** 4


def E_W(W, n, pot):
    Mg = np.linspace(1e-6, 1.6 * p.M_N + p.g_W * W, 3001)
    e = kin(n, Mg)[0] + Uch(p.g_W * W - Mg)
    i = int(np.argmin(e))
    r = minimize_scalar(lambda M: float(kin(n, M)[0] + Uch(p.g_W * W - M)), bounds=(Mg[max(i - 1, 0)], Mg[min(i + 1, len(Mg) - 1)]),
                        method="bounded", options={"xatol": 1e-9})
    return r.fun + UW(W, pot) + Fvec(W, n), r.x


b8 = {}
for pot in ("quartic", "MS250"):
    for x in (10.0, 3000.0):
        n = x * p.n0_nat
        Ws = np.linspace(0.0, 3.2 * p.W0, 641)
        Es = np.array([E_W(W, n, pot)[0] for W in Ws])
        i = int(np.argmin(Es))
        r = minimize_scalar(lambda W: E_W(W, n, pot)[0], bounds=(Ws[max(i - 1, 0)], Ws[i + 1]), method="bounded", options={"xatol": 1e-8})
        hs = np.array([0.0, 2.0, 4.0, 8.0])
        Eh = np.array([E_W(h, n, pot)[0] for h in hs])
        m2 = 2 * np.polyfit(hs ** 2, Eh, 1)[0]
        inner = np.where((Es[1:-1] < Es[:-2]) & (Es[1:-1] <= Es[2:]))[0] + 1
        row = {"W_glob_over_W0": float(r.x / p.W0), "M_at_min": float(E_W(r.x, n, pot)[1]), "E_W0_minus_Emin_MeV_fm3": float((Es[0] - r.fun) / HC3),
               "m2_at_W0eq0_MeV2": float(m2), "abs_m_MeV": float(math.sqrt(abs(m2))), "local_minima_W_over_W0": (Ws[inner] / p.W0).tolist()}
        if pot == "quartic" and x == 10.0:
            st = law2.solve_zero_t_state(p, n / 2, n / 2)
            row["law2_solver_W_over_W0"] = st["W"] / p.W0
            row["law2_solver_M"] = st["M"]
        b8[f"{pot}|x={x}"] = row
        print(f"[{time.time()-T0:6.1f}s] bridge8 {pot} x={x}: {row}", flush=True)
        res["bridge8"] = b8
        dump()
res["vacuum_tachyon_MeV"] = math.sqrt(p.lam_W) * p.W0
res["runtime_s"] = time.time() - T0
dump()
print("done", time.time() - T0)
