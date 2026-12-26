#!/usr/bin/env python3
"""N2. The NVG condensate in the hot era: melting, order of the transition, supercooling, entropy, GW, QCD check.
Energies in GeV. Free-energy differences are F(W)-F(0) at fixed T. One loop, tree potential normalised to V(W0)=0."""
import json, math, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
from pathlib import Path
HERE = Path(__file__).resolve().parent
W0, LAM, GS, QP, MPL = 0.859, 1.05, 1.093131548, 0.911059371, 2.435e18
RC = LAM*W0**4/4; PI2 = math.pi**2
out = {"rho_c_NVG_GeV4": RC, "rho_c^(1/4)_GeV": RC**0.25}

# ---- thermal integrals of y2=m^2/T^2
def jb(y2):
    f = lambda x: x*x*(math.log(-math.expm1(-math.sqrt(x*x+y2))) if x*x+y2 > 1e-300 else 0.0)
    if y2 >= 0: return quad(f, 0, 40+math.sqrt(y2), limit=300)[0]
    a = math.sqrt(-y2)
    g = lambda x: x*x*0.5*math.log(max(2-2*math.cos(math.sqrt(max(a*a-x*x, 0))), 1e-300))
    return quad(g, 0, a, limit=400)[0]+quad(f, a, a+40, limit=300)[0]
jf = lambda y2: quad(lambda x: x*x*math.log1p(math.exp(-math.sqrt(x*x+y2))), 0, 40+math.sqrt(y2), limit=300)[0]
yb = np.concatenate([-np.linspace(0, 6, 121)[::-1][:-1]**2, np.linspace(0, 40, 801)**2])
JBs = CubicSpline(np.sign(yb)*np.sqrt(abs(yb)), [jb(v) for v in yb]); yf = np.linspace(0, 40, 801); JFs = CubicSpline(yf, [jf(v*v) for v in yf])
JB = lambda y2: np.where(np.asarray(y2) > 1600, 0.0, JBs(np.clip(np.sign(y2)*np.sqrt(np.abs(y2)), -6, 40)))
JF = lambda y2: np.where(np.asarray(y2) > 1600, 0.0, JFs(np.clip(np.sqrt(np.abs(y2)), 0, 40)))
assert abs(float(JB(0.0))+PI2**2/45) < 1e-6 and abs(float(JF(0.0))-7*PI2**2/360) < 1e-6

def content(name):
    """list of (dof, sign(+1 boson,-1 fermion), m2(W), daisy coefficient)"""
    sc = [(1, 1, lambda W: LAM*(3*W*W-W0*W0)), (1, 1, lambda W: LAM*(W*W-W0*W0))]
    if name.startswith("A"): f = [(8, -1, lambda W: GS**2*W*W)]
    else: f = [(36, -1, lambda W: W*W/9)]
    return f+[(3, 1, lambda W: QP**2*W*W)]+sc

def vT(W, T, name, daisy=False):
    W = np.asarray(W, float); v = LAM/4*(W*W-W0*W0)**2; k = T**4/(2*PI2)
    for n, s, m2 in content(name):
        y = m2(W)/T**2; v = v+(n*k*JB(y) if s > 0 else -n*k*JF(y))
    if daisy:   # scalar and longitudinal-vector rings with leading thermal masses
        c = coeff(name)*2
        for n, s, m2 in content(name)[2:]:
            a = np.maximum(m2(W), 0); b = np.maximum(m2(W)+c*T*T, 0); v = v-n*T/(12*math.pi)*(b**1.5-a**1.5)
        a = QP**2*W*W; v = v-T/(12*math.pi)*((a+QP**2*T*T/3)**1.5-a**1.5)
    return v
def coeff(name):
    """D of D T^2 W^2 from the high-T expansion: T^2/24 (sum n_b m^2 + sum n_f m^2/2)"""
    s = 0.0
    for n, sg, m2 in content(name):
        d = float(m2(1.0)-m2(0.0)); s += n*d*(1 if sg > 0 else 0.5)
    return s/24
def minima(T, name, daisy):
    W = np.linspace(0, 1.3*W0, 1301); v = vT(W, T, name, daisy)
    i = [j for j in range(1, len(W)-1) if v[j] < v[j-1] and v[j] <= v[j+1]]
    if v[0] <= v[1]: i = [0]+i
    return [(W[j], v[j]) for j in i], W, v
def transition(name, daisy=False):
    D = coeff(name); T0 = math.sqrt(LAM*W0**2/(2*D))
    Ts = np.linspace(0.3, 1.6, 521); diff = []
    glob = []
    for T in Ts:
        _, W, v = minima(T, name, daisy); glob.append(W[v.argmin()])
    glob = np.array(glob); jump = -np.diff(glob); j = jump.argmax()
    r = {"D": D, "T0_highT_GeV": T0, "largest_jump_of_W_GeV": float(jump[j]), "at_T_GeV": float(Ts[j]),
         "W_at_156MeV_over_W0": float(minima(0.1565, name, daisy)[1][minima(0.1565, name, daisy)[2].argmin()]/W0)}
    if jump[j] > 0.05:
        lo, hi = Ts[j], Ts[j+1]
        for _ in range(30):
            m = (lo+hi)/2; _, W, v = minima(m, name, daisy)
            if W[v.argmin()] > glob[j]-jump[j]/2: lo = m
            else: hi = m
        Tc = (lo+hi)/2; r["Tc_GeV"] = Tc
        mins, W, v = minima(Tc, name, daisy); w1 = W[v.argmin()] if W[v.argmin()] > 0.2 else max(x[0] for x in mins)
        wb = max(x[0] for x in mins); wa = min(x[0] for x in mins)
        r["W_broken_GeV"], r["W_symmetric_GeV"] = float(wb), float(wa)
        seg = (W > wa) & (W < wb); r["barrier_over_Tc4"] = float((v[seg].max()-max(vT(wa, Tc, name, daisy), vT(wb, Tc, name, daisy)))/Tc**4) if seg.any() else 0.0
        h = 1e-4*Tc; dF = lambda T: float(vT(wa, T, name, daisy)-vT(wb, T, name, daisy))
        L = -Tc*(dF(Tc+h)-dF(Tc-h))/(2*h); r["latent_heat_GeV4"] = L
        g = 61.75; r["latent_over_radiation_g61.75"] = L/(PI2/30*g*Tc**4)
        r["rho_c_over_radiation_at_Tc"] = RC/(PI2/30*g*Tc**4)
    else: r["order"] = "crossover or second order in this approximation"
    return r

# ---- nucleation: V = M^2/2 W^2 - E T W^3 + lam/4 W^4. Rescaled: x^2/2 - x^3 + (al/2) x^4, S3/T = M^3/(E^2 T^3) s(al)
def s_num(al):
    """dimensionless O(3) action by over/undershoot"""
    V = lambda x: x*x/2-x**3+al/2*x**4; d = lambda x: x-3*x*x+2*al*x**3
    xt = (3+math.sqrt(9-8*al))/(4*al); x0 = (1-math.sqrt(1-al))/al    # true minimum; zero of V
    def shoot(p0):
        o = lambda r, y: y[0]+1e-7; u = lambda r, y: y[1]-1e-13; o.terminal = u.terminal = True; o.direction = -1; u.direction = 1
        r0 = 1e-3; return solve_ivp(lambda r, y: [y[1], d(y[0])-2*y[1]/r], (r0, 400), [p0+d(p0)*r0**2/6, d(p0)*r0/3], events=(o, u), rtol=1e-10, atol=1e-13, max_step=0.05)
    lo, hi = math.log(xt-x0), math.log(1e-12)
    for _ in range(60):
        m = (lo+hi)/2; z = shoot(xt-math.exp(m))
        if len(z.t_events[0]): hi = m; best = z
        else: lo = m
    return float(np.trapezoid(4*math.pi*best.t**2*(best.y[1]**2/2+V(best.y[0])), best.t))
s_fit = lambda al: 4.85*(1+al/4*(1+2.4/(1-al)+0.26/(1-al)**2))      # standard fit, from memory, checked below
chk = {al: [s_num(al), s_fit(al)] for al in (0.2, 0.5, 0.7)}
assert all(abs(v[0]/v[1]-1) < 0.05 for v in chk.values()), chk
def nucleation(name, lam=LAM, g=61.75, boost=1.0):
    D = coeff(name); E = boost*3*QP**3/(12*math.pi); T0 = math.sqrt(LAM*W0**2/(2*D)); Tc = T0/math.sqrt(1-E*E/(lam*D))
    H = lambda T: math.sqrt((PI2/30*g*T**4+RC)/3)/MPL
    def s3(T): M2 = 2*D*(T*T-T0*T0); al = lam*M2/(2*E*E*T*T); return M2**1.5/(E*E*T**3)*s_fit(al)
    F = lambda T: s3(T)-4*math.log(T/H(T)); eps = Tc-T0
    lo, hi = T0+1e-9*eps, Tc-1e-6*eps
    Tn = brentq(F, lo, hi); h = 1e-4*(Tn-T0); beta = Tn*(s3(Tn+h)-s3(Tn-h))/(2*h)
    Wc = 2*E*Tc/lam; L = Tc*2*D*Tc*Wc**2*(1-0) - Tc*E*Wc**3
    a = L/4/(PI2/30*g*Tn**4); kap = a/(0.73+0.083*math.sqrt(a)+a); Uf = math.sqrt(0.75*kap*a/(1+a)); tau = min(1, (8*math.pi)**(1/3)/beta/Uf)
    om = 2.65e-6/beta*(kap*a/(1+a))**2*(100/g)**(1/3)
    return {"E_cubic": E, "T0_GeV": T0, "Tc_GeV": Tc, "Wc_over_Tc": Wc/Tc, "Tn_GeV": Tn, "supercooling_1-Tn/Tc": 1-Tn/Tc, "S3_over_T_at_Tn": s3(Tn), "beta_over_H": beta,
      "latent_heat_GeV4": L, "alpha": a, "entropy_release_upper_bound_dS/S": 0.75*4*a*(1-Tn/Tc), "h2Omega_sw_peak": om, "h2Omega_with_short_source": om*tau, "f_peak_Hz": 1.9e-5*beta*(Tn/100)*(g/100)**(1/6)}
out["S3_fit_check_num_vs_fit"] = {str(k): v for k, v in chk.items()}
out["one_loop"] = {name: transition(name, d) for name, d in (("A", False), ("A2", True), ("B", False), ("B2", True))}
out["nucleation_high_T_expansion"] = {"A": nucleation("A"), "B": nucleation("B"), "A_cubic_x3": nucleation("A", boost=3.0),
   "source": "arXiv:1512.06239 eqs. 13,15 for GW; S3 fit, kappa_v and short-source factor from memory",
   "note": "Wc/Tc<1 with lambda=1.05: the barrier is a loop effect at strong coupling, so a crossover is equally possible"}

# ---- C: two-phase (bag) balance
gQ, gH = 47.5, 3.0; Tc = (RC*90/PI2/(gQ-gH))**0.25; gl = 14.25
T_v = (RC*30/(PI2*(gQ+gl)))**0.25
out["C_two_phase"] = {"Tc_GeV": Tc, "Tc_over_lattice_156.5MeV": Tc/0.1565, "bag_needed_for_Tc_156.5MeV_GeV4": (gQ-gH)*PI2/90*0.1565**4,
  "rho_c_over_that_bag": RC/((gQ-gH)*PI2/90*0.1565**4), "T_where_rho_c_equals_radiation_g61.75_GeV": T_v,
  "latent_heat_GeV4": 4*RC, "alpha_at_Tc=rho_c/rho_rad": RC/(PI2/30*(gQ+gl)*Tc**4),
  "entropy_ratio_sQ_over_sH_at_Tc": (gQ+gl)/(gH+gl), "efolds_of_coexistence_equilibrium": math.log((gQ+gl)/(gH+gl))/3}
def gw(a, bh, T, g):
    k = a/(0.73+0.083*math.sqrt(a)+a); return {"beta_over_H": bh, "h2Omega_sw_peak": 2.65e-6/bh*(k*a/(1+a))**2*(100/g)**(1/3), "f_peak_Hz": 1.9e-5*bh*(T/100)*(g/100)**(1/6)}
out["C_two_phase"]["GW_if_first_order_(beta/H_is_an_assumption)"] = [gw(out["C_two_phase"]["alpha_at_Tc=rho_c/rho_rad"], b_, Tc, gQ+gl) for b_ in (1e2, 1e3, 1e4)]
tab = []
for T in (0.15, 0.1565, 0.2, 0.25, 0.3): tab.append({"T_GeV": T, "rho_c/rho_rad_g61.75": RC/(PI2/30*61.75*T**4), "rho_c/rho_rad_g17.25": RC/(PI2/30*17.25*T**4), "P_melted_QCD_part_GeV4": gQ*PI2/90*T**4-RC})
out["ratio_table"] = tab
# ---- D: melted phase forced down to 157.3 MeV
Ts = 0.1573; r0 = PI2/30*61.75*Ts**4; Trh = ((r0+RC)*30/(PI2*61.75))**0.25; ent = (Trh/Ts)**3
Dfit = LAM*W0**2/(2*Ts**2)
t = np.linspace(0, math.log(T_v/Ts), 400)
rho = PI2/30*61.75*(T_v*np.exp(-t))**4
out["D_forced_Tc_157"] = {"D_needed": Dfit, "D_needed_over_D_content_A": Dfit/coeff("A"), "D_needed_over_D_content_B": Dfit/coeff("B"),
  "extra_dof_needed_for_pressure_balance": RC*90/PI2/Ts**4, "alpha": RC/r0, "vacuum_dominated_efolds": math.log(T_v/Ts),
  "T_after_GeV": Trh, "T_after_over_Tc": Trh/Ts, "entropy_factor_if_completed_fast": ent,
  "z_eq_without_refit": 3414.6/ent, "f_mat_rescaling_needed_(fit)": ent, "N_eff_change": 0.0,
  "change_of_dN_estimate": math.log(ent)/3, "note": "melted phase at this T has negative pressure; reheats above Tc, so inconsistent as equilibrium physics"}
# dN: radiation temperature is reset, so a given final entropy needs ln(ent)/3 more efolds
# ---- lattice comparison
def lat(T, p=(0.1396, -0.18, 0.035, 1.05, 6.39, -4.72, -0.92, 0.57)):
    h0, h1, h2, f0, f1, f2, g1, g2 = p; t = T/0.2
    return math.exp(-h1/t-h2/t**2)*(h0+f0*(math.tanh(f1*t+f2)+1)/(1+g1*t+g2*t*t))
assert abs(lat(0.3)-2.96) < 0.8
L = [{"T_GeV": T, "lattice_I/T4": lat(T), "4rho_c/T4_if_melted": 4*RC/T**4, "excess": 4*RC/T**4/lat(T)} for T in (0.1565, 0.2, 0.3, 0.4, 0.6, 0.9)]
g = 0.012; sv = 9/32*g; bali = 9/32*0.077
out["QCD_check"] = {"trace_anomaly": L, "table_1407.6387_I/T4": {"0.300": 2.96, "0.400": 1.99}, "p/T4_at_400MeV": 3.782,
  "T_below_which_melted_pressure_negative_GeV": (RC*90/PI2/gQ)**0.25,
  "vacuum_energy_from_G2=0.012_GeV4": sv, "vacuum_energy_from_G2=0.077_GeV4_(1403.6477)": bali, "ratio_rho_c_to_sum_rule": RC/sv, "ratio_rho_c_to_Bali": RC/bali,
  "G2_needed_GeV4": RC*32/9, "sigmas_from_Bali": (RC*32/9-0.077)/0.087, "MIT_bag_145MeV_ratio_(from_memory)": RC/0.145**4, "bag_230MeV_ratio": RC/0.23**4}
# ---- whole cycle
EB = 2.2e16; T = lambda r: EB*(30*r/(PI2*106.75))**0.25
rr, rm = 4.2573872141041097e-134, 3.5052443020705e-126
Hb = EB**2/MPL/math.sqrt(12)
out["whole_cycle"] = {"rho_c_NVG_over_rho_c_bounce": RC/EB**4, "T_radiation_at_next_bounce_eV": EB*(30*rr/(PI2*3.9))**0.25*1e9, "T_needed_to_melt_eV": 0.157e9,
  "matter_at_next_bounce_over_today": rm*EB**4/((1-0.69)*1.5824e-112*EB**4),
  "H_max_over_m_W": Hb/(math.sqrt(2*LAM)*W0), "W_kick_energy_lambda/4(H/2pi)^4_over_rho_c": LAM/4*(Hb/2/math.pi)**4/EB**4, "rho_r_peak": 3.1247e-8,
  "H_at_T157_over_m_W": math.sqrt(PI2/90*61.75)*0.157**2/MPL/(math.sqrt(2*LAM)*W0)}
json.dump(out, open(HERE/"n2_condensate_hot_era.json", "w"), indent=1); print(json.dumps(out, indent=1))
