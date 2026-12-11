#!/usr/bin/env python3
"""Independent checks for group g9 (Frontiers 129-134). Reads only; writes nothing to the repo."""
import json, math, sys, csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

RUN = Path(__file__).resolve().parent / "run" / "verification"
sys.path.insert(0, str(RUN))

ELL = 2.2016728785467903; GM = 1.476625038

# ---------- F132: horizon thresholds ----------
def dmin(a, lm):
    r = np.linspace(0.05, 2.5, 4000)
    m = r**3 / (r**3 + 2 * lm**2)
    return float(np.min(r*r - 2*r*m + a*a))

def dmin_fine(a, lm):
    from scipy.optimize import minimize_scalar
    f = lambda r: r*r - 2*r*(r**3/(r**3+2*lm**2)) + a*a
    res = minimize_scalar(f, bounds=(1e-3, 3.0), method="bounded", options={"xatol": 1e-12})
    return min(res.fun, dmin(a, lm))

print("== F132: threshold remnant mass (Msun) for horizon vs spin")
for a in (0.0, 0.5, 0.6, 0.68, 0.7, 0.8, 0.88, 0.95, 0.99):
    lm_c = brentq(lambda lm: dmin_fine(a, lm), 1e-4, 1.0)
    print(f"  a*={a:.2f}: ell/M_crit={lm_c:.4f} -> M_f threshold={ELL/(GM*lm_c):.3f} Msun")

print("== F132: spin needed to lose horizon for low-mass events")
for name, mf in (("GW170817", 2.8), ("GW190425", 3.23), ("GW230529", 4.826), ("GW200115", 7.2), ("GW230518", 9.1295), ("GW190814", 25.7)):
    lm = ELL / (GM * mf)
    if dmin_fine(0.0, lm) > 0:
        print(f"  {name}: M_f={mf}: horizonless already at a=0"); continue
    a_c = brentq(lambda a: dmin_fine(a, lm), 0.0, 0.99999)
    print(f"  {name}: M_f={mf} ell/M={lm:.4f}: horizonless for a* > {a_c:.4f}")

# ---------- F131: kappa sensitivity of the Bell gates ----------
import importlib
f131 = importlib.import_module("nvg_frontier131_rhic_lhc_open_quantum_bell_concurrence_audit")
f115 = json.loads((RUN / "nvg_frontier115_qgp_shear_bulk_viscosity_kss_elliptic_flow_audit_results.json").read_text())
ts = np.array([r["T_MeV"] for r in f115["temperature_scan"]]); es = np.array([r["eta_over_s"] for r in f115["temperature_scan"]])
print("== F131: eta/s table range T=[%.0f, %.0f] MeV, eta/s=[%.3f, %.3f]" % (ts.min(), ts.max(), es.min(), es.max()))
print("== F131: gate G2 pass vs kappa")
passing = []
for kappa in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
    e7 = f131._evaluate_collision(7.7, ts, es, kappa=kappa)
    e200 = f131._evaluate_collision(200.0, ts, es, kappa=kappa)
    e5020 = f131._evaluate_collision(5020.0, ts, es, kappa=kappa)
    ok = e7["violates_Bell_gt2"] and e7["concurrence"] > 0.7 and (not e200["violates_Bell_gt2"]) and e200["concurrence"] == 0.0 and e5020["S_CHSH"] < 0.05
    passing.append((kappa, ok))
    print(f"  kappa={kappa:4.2f}: C(7.7)={e7['concurrence']:.3f} S(200)={e200['S_CHSH']:.3f} C(200)={e200['concurrence']:.3f} pass={ok}")
# T0 scaling check vs dN/deta-based estimate
print("== F131: T0 = 90 s^0.29: T0(200)/T0(7.7)=%.2f; T0(5020)=%.0f MeV" % ((200/7.7)**0.29, 90*5020**0.29))
print("   (Bjorken T0^3 ~ dN/dy ~ s^0.15 => T0 ratio 200/7.7 ~ %.2f)" % ((200/7.7)**0.05))
# Lambda fraction by the script's own formula
print("== F131: Lambda in-fireball fraction by the same formula: %.2e (script hard-codes 1.0)" % (1 - math.exp(-10/7.89e13)))

# ---------- F133: Page curve dependence on arbitrary inputs ----------
f133 = importlib.import_module("nvg_frontier133_hayward_hawking_temperature_page_curve_remnant_audit")
# Proper T_max on a fine grid
mc = 3*math.sqrt(3)/4
Ms = np.linspace(mc*1.0001, 4.0, 20000)
Ts = np.array([f133._hayward_horizon_and_temp(float(m), 1.0)[1] for m in Ms])
i = int(np.argmax(Ts))
print("== F133: fine-grid T_max=%.6f /ell at M=%.4f ell (script grid: 0.017681 at 1.70)" % (Ts[i], Ms[i]))
# ell=0 control is a hard-coded branch:
print("== F133: ell=0 branch returns 1/(8 pi M) directly -> 'negative control' error is 0 by construction")
# Check first law: dM vs T dS_area along Hayward family (S=pi r+^2)
Mg = np.linspace(1.35, 4.0, 2000)
rp = np.array([f133._hayward_horizon_and_temp(float(m), 1.0)[0] for m in Mg]); T = np.array([f133._hayward_horizon_and_temp(float(m), 1.0)[1] for m in Mg])
S = math.pi * rp**2
dS = np.gradient(S, Mg)
ratio = T * dS
print("== F133: T dS_area/dM (should be 1 if first law with area entropy holds): at M=1.35:%.3f, 2:%.3f, 4:%.3f" % (ratio[0], ratio[np.searchsorted(Mg,2.0)], ratio[-1]))
# Thermal radiation entropy vs BH entropy loss
print("   S_BH(3.5 ell)=%.2f, S_BH(Mcrit)=%.2f, Delta S_BH=%.2f; script S_rad_thermal_final=212.75 (=%.2fx Delta S_BH)" % (math.pi*f133._hayward_horizon_and_temp(3.5,1.0)[0]**2, math.pi*3, math.pi*f133._hayward_horizon_and_temp(3.5,1.0)[0]**2-math.pi*3, 212.748/(math.pi*f133._hayward_horizon_and_temp(3.5,1.0)[0]**2-math.pi*3)))

# Re-run evaporation with finer sampling to get true Page peak (S_avail at t_Page)
def evap(sigma0=3.0e5, dt=0.02, n=1000, s_rem=0.5, sample=1):
    m = 3.5; srad = 0.0; peak = 0.0; tpage=None
    for step in range(n+1):
        rp, th = f133._hayward_horizon_and_temp(m, 1.0)
        savail = max(0.0, math.pi*rp*rp - 3*math.pi) + s_rem
        sp = min(srad, savail)
        if tpage is None and srad >= savail: tpage = step*dt
        if step % sample == 0: peak = max(peak, sp)
        if step < n:
            dm = min(sigma0*4*math.pi*rp*rp*th**4*dt, max(0.0, m-mc))
            if dm > 0 and th > 1e-12: srad += 4/3*dm/th
            m = max(mc, m-dm)
    return tpage, peak, sp, srad, m
for args in ({}, {"sample": 25}, {"sigma0": 3.0e4}, {"sigma0": 3.0e6}, {"s_rem": 5.0}, {"dt": 0.002, "n": 10000}):
    print("   evap", args, "-> t_Page=%s peak=%.2f end=%.3f Srad=%.2f Mend=%.5f" % evap(**args))
