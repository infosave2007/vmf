# Verifier, Q2. Route different from the checker (who used the eps >> 1 Hankel solution with a = const and
# eq. (4.5) of hep-th/0702153):
#  (1) direct numerical integration of the entropy mode in the EXACT two-field scaling background, finite eps;
#  (2) direct numerical integration of the super-horizon conversion equations in a kinetic phase;
#  (3) comparison with formulas read by me in other papers: hep-th/0702154 eq. (5.5), 1001.3125 eq. (64),
#      1310.8133 eq. (26), 1304.3122 eq. (8).
# Units: reduced Planck mass = 1.
import json, math
import numpy as np
from scipy.integrate import solve_ivp
out = {}
# ---------- (1) entropy mode ----------
# background: a = (-t)^p, p = 1/eps, H = p/t; two exponentials, 1/c^2 = 1/c1^2 + 1/c2^2, p = 2/c^2;
# own derivation: V_i-term = A_i/t^2 with A_i = 2(1-3p)/c_i^2, so V = -(A1+A2)/t^2 = -p(1-3p)/t^2,
# V_ss = sin^2(th) V_11 + cos^2(th) V_22 = -2(1-3p)/t^2  (independent of c1/c2).
def P_s_times_t2(eps, k=1.0, ktau_f=2e-4):
    p = 1.0 / eps
    # conformal time tau = -(-t)^(1-p)/(1-p); start deep inside: k|tau| = 400; end far outside: k|tau| = 1e-3..1e-4
    def t_of_tau(tau): return -((1 - p) * (-tau))**(1.0 / (1 - p))
    tau_i, tau_f = -400.0 / k, -ktau_f / k
    # u = a*ds, u'' + (k^2 - a''/a + a^2 V_ss) u = 0 (prime = d/dtau)
    def rhs(tau, y):
        t = t_of_tau(tau); a = (-t)**p
        # a''/a in conformal time: a' = a^2 H = a^2 p/t ; a'' = d/dtau(a^2 p / t) = a*(2 a^2 p^2/t^2 - a^2 p/t^2)
        app_over_a = a * a * (2 * p * p - p) / t**2
        m2 = -2 * (1 - 3 * p) / t**2
        w2 = k * k - app_over_a + a * a * m2
        return [y[2], y[3], -w2 * y[0], -w2 * y[1]]
    y0 = [math.cos(-k * tau_i) / math.sqrt(2 * k), math.sin(-k * tau_i) / math.sqrt(2 * k),
          k * math.sin(-k * tau_i) / math.sqrt(2 * k) * (1), -k * math.cos(-k * tau_i) / math.sqrt(2 * k)]
    # u = e^{-ik tau}/sqrt(2k): Re = cos(k tau), Im = -sin(k tau); with tau<0: cos(-k tau_i) ok, Im = sin(-k tau_i)
    # u' = -ik u : Re' = k sin(k tau)*(-1)... recompute exactly:
    c, s = math.cos(k * tau_i), math.sin(k * tau_i)
    y0 = [c / math.sqrt(2 * k), -s / math.sqrt(2 * k), -k * s / math.sqrt(2 * k), -k * c / math.sqrt(2 * k)]
    sol = solve_ivp(rhs, [tau_i, tau_f], y0, method='DOP853', rtol=1e-11, atol=1e-14)
    ur, ui = sol.y[0, -1], sol.y[1, -1]
    t = t_of_tau(tau_f); a = (-t)**p
    ds2 = (ur * ur + ui * ui) / a**2
    return k**3 * ds2 / (2 * math.pi**2) * t * t, sol.success
rows = {}
for eps in (10, 30, 100, 300, 1000, 1e4):
    # two different k as a scale-invariance check (the tilt of the pure exponential is blue, O(1/eps))
    v1, ok1 = P_s_times_t2(eps, 1.0)
    v2, ok2 = P_s_times_t2(eps, 0.5)
    rows[str(eps)] = {'P_s*t^2*(4 pi^2) at k=1': v1 * 4 * math.pi**2, 'at k=0.5': v2 * 4 * math.pi**2, 'ok': bool(ok1 and ok2)}
out['entropy_mode_exact_background'] = rows
tilt = {}
for eps in (10, 30, 100, 300, 1000):
    p = 1.0 / eps
    f1, _ = P_s_times_t2(eps, 1.0, 2e-3); f2, _ = P_s_times_t2(eps, 1.0, 2e-5)
    n_num = math.log(f1 / f2) / math.log(100.0)
    nu = 1.5 * math.sqrt((1 - 3 * p) * (1 - p / 3)) / (1 - p)
    tilt[str(eps)] = {'n_s-1 numeric (from two end points)': n_num, 'n_s-1 analytic 3-2nu (own)': 3 - 2 * nu, '2/eps (hep-th/0702154 eq. 3.16)': 2 * p,
                      'F after 60 e-folds outside the horizon': math.exp(-60 * (3 - 2 * nu))}
out['tilt_check_pure_exponential'] = tilt
out['tilt_lever_arm'] = {'reading': 'A_s at the CMB pivot = (end-of-ekpyrosis value) * (k_pivot/k_end)^(n_s-1), cf. the factor k^(n_s-1) in 1001.3125 eq. (64). '
                                    'With the observed n_s - 1 = -0.035 and 50..60 e-folds of k the factor is 5.8..8.2 in amplitude, 1.55..1.69 in V_end^(1/4). '
                                    'The band below uses the factor 1 (as the checker did).',
                         'factor_N50': math.exp(0.035 * 50), 'factor_N60': math.exp(0.035 * 60)}
out['entropy_mode_reading'] = ('P_s = F/(4 pi^2 t^2); F tends to 1 for eps >> 1 (the checker\'s formula). In terms of the potential: '
                               '1/t^2 = |V_end|/(p(1-3p)) = eps^2 |V_end|/(eps-3), so P_s = F * eps^2/(eps-3) * |V_end|/(4 pi^2). '
                               'F depends on k at finite eps (blue tilt of about 2/eps of pure exponentials), so the finite-eps prefactor is defined only up to that tilt.')
# ---------- (2) conversion in the kinetic phase, own integration ----------
# super-horizon: ds'' + 3H ds' + 3 thdot^2 ds = 0 (V_ss -> 0), zeta' = -(2H/sigdot) thdot ds;
# kinetic phase: H = 1/(3t), sigdot = sqrt(2/3)/|t| so 2H/sigdot = -sqrt(2/3) (t<0). Linear turn by dtheta during N Hubble times.
def kappa_kinetic(dtheta, n_hubble):
    t0 = -1.0
    # duration in Hubble times: Delta ln|t| ... H dt = dt/(3t); n_hubble = (1/3) ln(t0/t1) -> t1 = t0*exp(-3 n)
    t1 = t0 * math.exp(-3 * n_hubble)
    thdot = dtheta / (t1 - t0)
    def rhs(t, y):
        ds, dsd, z = y
        H = 1 / (3 * t)
        return [dsd, -3 * H * dsd - 3 * thdot**2 * ds, math.sqrt(2.0 / 3.0) * thdot * ds]
    sol = solve_ivp(rhs, [t0, t1], [1.0, 0.0, 0.0], method='DOP853', rtol=1e-11, atol=1e-13)
    return abs(sol.y[2, -1])
conv = {}
for dth in (0.1, 0.5, math.pi / 4, 1.0, math.pi / 2):
    for nH in (0.001, 0.1, 1.0):
        conv[f'dtheta={dth:.3f}, N_Hubble={nH}'] = kappa_kinetic(dth, nH)
out['conversion_kinetic_phase_kappa'] = conv
out['conversion_analytic_fast_turn'] = {f'dtheta={d:.3f}': math.sqrt(2) / 3 * math.sin(math.sqrt(3) * d) for d in (0.1, 0.5, math.pi / 4, 1.0, math.pi / 2)}
out['conversion_reading'] = 'own integration reproduces kappa = (sqrt2/3) sin(sqrt3 dtheta) for a fast turn (max 0.47); a turn lasting one Hubble time gives 0.1..0.4. Literature value 1/5 (1001.3125 eq. 63, 1304.3122 eq. 8).'
# ---------- (3) band of energy scales ----------
MPl = 2.435e18; A_s = 2.1e-9
def E_V(eps, kap, F=1.0):
    V = 4 * math.pi**2 * A_s / (kap**2 * F * eps**2 / (eps - 3))
    return MPl * V**0.25
def E_rho(eps, kap, F=1.0):
    # rho_end = 3 H^2 = 3/(eps^2 t^2); A_s = kap^2 F /(4 pi^2 t^2)
    inv_t2 = 4 * math.pi**2 * A_s / (kap**2 * F)
    return MPl * (3 * inv_t2 / eps**2)**0.25
band = {}
for eps in (10, 30, 100, 300, 1000):
    F = 1.0
    for kap in (0.01, 0.03, 0.1, 0.2, 0.47, 1.0):
        band[f'eps={eps}, kappa={kap}'] = {'V_end^(1/4)_GeV (large-eps formula)': E_V(eps, kap) , 
                                            'rho_end^(1/4)_GeV': E_rho(eps, kap, F)}
out['band_table'] = band
vals = [v['V_end^(1/4)_GeV (large-eps formula)'] for kkey, v in band.items()]
vr = [v['rho_end^(1/4)_GeV'] for v in band.values()]
out['band_V_end_GeV_large_eps'] = [min(vals), max(vals)]
out['band_rho_end_GeV'] = [min(vr), max(vr)]
# checker's formula for comparison: V = 4 pi^2 A_s/(kap^2 eps)
chk = [MPl * (4 * math.pi**2 * A_s / (k_**2 * e_))**0.25 for e_ in (10, 1000) for k_ in (0.01, 1.0)]
out['checker_formula_band_GeV'] = [min(chk), max(chk)]
# literature points read by me
out['literature_points'] = {
  '1001.3125 eq.64: P = eps V/(100 pi^2); V_end^(1/4) for eps=10,100,1000 [GeV]': [MPl * (100 * math.pi**2 * A_s / e_)**0.25 for e_ in (10, 100, 1000)],
  '1001.3125 text: |V_end| ~ (1e-2 M_Pl)^4 [GeV]': 1e-2 * MPl,
  'hep-th/0702154 eq.5.5 (conversion at the end of ekpyrosis): P = dtheta^2 |V_end|/(2 pi^2); V_end^(1/4) for dtheta = pi/4, 0.1 [GeV]':
      [MPl * (2 * math.pi**2 * A_s / d**2)**0.25 for d in (math.pi / 4, 0.1)],
  '1310.8133 eq.26: P = (eps-1)^2 V/(eps_c (eps-3) 4 pi^2), eps_c=3; V_end^(1/4) for eps=10,100 [GeV]':
      [MPl * (A_s * 3 * (e_ - 3) * 4 * math.pi**2 / (e_ - 1)**2)**0.25 for e_ in (10, 100)],
}
# what does 3.20e16 GeV mean in each reading
E = 3.20e16; x = (E / MPl)**4
out['E_3.20e16'] = {'(E/MPl)^4': x, 'kappa^2*eps needed if |V_end| = E^4': 4 * math.pi**2 * A_s / x,
                    'eps needed at kappa = 0.2': 4 * math.pi**2 * A_s / x / 0.04,
                    'dtheta needed in the 0702154 reading': math.sqrt(2 * math.pi**2 * A_s / x),
                    'x/A_s': x / A_s, '128/9': 128 / 9, '3 pi^2/2 (inflation formula at r=1)': 1.5 * math.pi**2}
# linearity and the NVG scale
rhoN = 1.05 * 0.859**4 / 4 / MPl**4
out['NVG_scale'] = {'A_s if |V_end| = rho_c^NVG, kappa^2 eps = 2.78': 2.78 * rhoN / (4 * math.pi**2),
                    'kappa^2*eps needed': 4 * math.pi**2 * A_s / rhoN,
                    'eps needed at kappa=1': 4 * math.pi**2 * A_s / rhoN,
                    'note': 'A_s is linear in |V_end| at fixed eps and kappa; eps of 1e67 is not a fast-roll parameter of any model'}
json.dump(out, open('v2_amplitude.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'band_table'}, indent=1))
