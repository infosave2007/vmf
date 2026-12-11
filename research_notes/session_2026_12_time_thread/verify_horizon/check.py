"""Independent recheck of horizon_sink_regimes.py (a-integrals + mirror symmetry, mpmath)."""
import mpmath as mp
mp.mp.dps = 30
H0 = mp.mpf(67.4)/mp.mpf('977.792')   # 1/Gyr ; c = 1 Gly/Gyr
OR = mp.mpf('9.1e-5')
lP = mp.mpf('1.616255e-35'); LY = mp.mpf('9.4607304725808e15'); GLY = LY*1e9

def model(om, ok, w0, wa, lam_res=0, wcap=None):
    ode = 1 - om - ok - OR - lam_res
    def fde(a):
        if wcap is None:
            return a**(-3*(1+w0+wa))*mp.e**(-3*wa*(1-a))
        # cap w at wcap: after a_c where w=wcap, rho ~ a^{-3(1+wcap)}
        ac = 1 + (wcap - w0)/wa*(-1)  # w0+wa(1-a)=wcap -> a = 1-(wcap-w0)/wa
        ac = 1 - (wcap - w0)/wa
        if a <= ac:
            return a**(-3*(1+w0+wa))*mp.e**(-3*wa*(1-a))
        f = ac**(-3*(1+w0+wa))*mp.e**(-3*wa*(1-ac))
        return f*(a/ac)**(-3*(1+wcap))
    def w(a):
        x = w0 + wa*(1-a)
        return min(x, wcap) if wcap is not None else x
    E2 = lambda a: OR/a**4 + om/a**3 + ok/a**2 + ode*fde(a) + lam_res
    acc = lambda a: -OR/a**4 - om/(2*a**3) - (1+3*w(a))/2*ode*fde(a) + lam_res
    return E2, acc, w, ode

def analyse(om, ok, w0, wa, **kw):
    E2, acc, w, ode = model(om, ok, w0, wa, **kw)
    H = lambda a: H0*mp.sqrt(E2(a))
    r = {}
    r['age'] = mp.quad(lambda a: 1/(a*H(a)), [0, 1e-6, 1e-3, 1])
    r['chi_ph'] = mp.quad(lambda a: 1/(a*a*H(a)), [0, 1e-6, 1e-3, 1])
    # acceleration end
    if acc(mp.mpf(1)) > 0:
        try:
            a_q = mp.findroot(acc, (1.0001, 50), solver='bisect') if acc(50) < 0 else None
        except Exception:
            a_q = None
        if a_q: r['a_acc_end'] = a_q; r['t_acc_end'] = mp.quad(lambda a: 1/(a*H(a)), [1, a_q])
    # turnaround: E2 = 0
    grid = [mp.mpf(10)**(k/20) for k in range(0, 200)]
    amax = None
    for a1, a2 in zip(grid, grid[1:]):
        if E2(a2) <= 0:
            amax = mp.findroot(E2, (a1, a2), solver='anderson'); break
    if amax:
        r['amax'] = amax
        # substitution a = amax(1-u^2) to remove 1/sqrt singularity
        f_t = lambda u: 2*u*amax/(amax*(1-u**2)*H0*mp.sqrt(E2(amax*(1-u**2))))
        f_c = lambda u: 2*u*amax/((amax*(1-u**2))**2*H0*mp.sqrt(E2(amax*(1-u**2))))
        u1 = mp.sqrt(1-1/amax)
        r['t_turn_from_now'] = mp.quad(f_t, [0, u1*0.5, u1*0.9, u1])
        r['eta_now_to_turn'] = mp.quad(f_c, [0, u1*0.5, u1*0.9, u1])
        r['t_crunch_from_now'] = 2*(r['age']+r['t_turn_from_now']) - r['age']
        r['eta_total'] = 2*(r['chi_ph']+r['eta_now_to_turn'])
        r['eta_now_to_crunch'] = r['eta_total'] - r['chi_ph']
        if ok < 0:
            Rc = 1/(H0*mp.sqrt(-ok))
            r['Rc'] = Rc
            r['laps_bang'] = r['eta_total']/(2*mp.pi*Rc)
            r['laps_today'] = r['eta_now_to_crunch']/(2*mp.pi*Rc)
            # event horizon appears when remaining conformal distance < pi Rc
            eta_eh = r['eta_total'] - mp.pi*Rc
            r['eta_EH_appears_over_eta_turn'] = eta_eh/(r['eta_total']/2)
    else:
        # conformal distance remaining up to a = 1e30
        r['chi_future_to_1e8'] = mp.quad(lambda a: 1/(a*a*H(a)), [1, 10, 1e3, 1e8])
        r['chi_future_to_1e30'] = r['chi_future_to_1e8'] + mp.quad(lambda a: 1/(a*a*H(a)), [1e8, 1e16, 1e30])
    return r, H

def show(name, r):
    print('==', name)
    for k, v in r.items():
        print(f'  {k}: {mp.nstr(v, 6)}')

# R1
r1, H1 = analyse(0.315, 0, -1, 0)
chi_eh = mp.quad(lambda a: 1/(a*a*H1(a)), [1, 10, 1e3, mp.inf])
r1['chi_EH'] = chi_eh
r1['vol_frac'] = (chi_eh/r1['chi_ph'])**3
zeh = mp.findroot(lambda z: mp.quad(lambda a: 1/(a*a*H1(a)), [1/(1+z), 1]) - chi_eh, 1.8)
r1['z_EH'] = zeh
R_m = chi_eh*GLY
r1['S_EH_now'] = mp.pi*R_m**2/lP**2
ode1 = 1 - 0.315 - OR
RdS = 1/(H0*mp.sqrt(ode1)); r1['R_dS'] = RdS
r1['S_dS'] = mp.pi*(RdS*GLY)**2/lP**2
r1['dS'] = r1['S_dS'] - r1['S_EH_now']
show('R1 LCDM', r1)
# first-law estimate: matter energy inside event-horizon sphere / T_dS
G = mp.mpf('6.6743e-11'); c = mp.mpf(299792458); hbar = mp.mpf('1.054571817e-34'); kB = mp.mpf('1.380649e-23')
H0si = 67.4e3/3.0856775814913673e22
rho_c = 3*H0si**2/(8*mp.pi*G)
M = 0.315*rho_c*4*mp.pi/3*R_m**3
T_dS = hbar*c/(2*mp.pi*kB*RdS*GLY)
print('  T_dS [K]', mp.nstr(T_dS, 4), ' M_matter inside EH [kg]', mp.nstr(M, 4), ' Mc^2/kT_dS', mp.nstr(M*c**2/(kB*T_dS), 4))
# CMB entropy in observable volume and in EH volume
s_cmb = 4/mp.mpf(3)*mp.mpf('7.5657e-16')*mp.mpf('2.7255')**3/kB
Vobs = 4*mp.pi/3*(r1['chi_ph']*GLY)**3; Veh = 4*mp.pi/3*R_m**3
print('  S_CMB obs', mp.nstr(s_cmb*Vobs, 4), ' S_CMB in EH', mp.nstr(s_cmb*Veh, 4))
print('  ratio dS/2.4e87', mp.nstr(r1['dS']/2.4e87, 4), ' dS / (2.4e87*vol_frac)', mp.nstr(r1['dS']/(2.4e87*r1['vol_frac']), 4))

# R2
r2, H2f = analyse(0.319, 0, -0.752, -0.86); show('R2 DESI flat', r2)
print('  a where w=-1/3:', mp.nstr(1-(-1/3+0.752)/(-0.86), 5), ' a where w=+1:', mp.nstr(1-(1+0.752)/(-0.86), 5), ' a where w=-1 (past):', mp.nstr(1-(-1+0.752)/(-0.86), 5))
# R3
r3, H3 = analyse(0.319, -0.002, -0.752, -0.86); show('R3 DESI closed', r3)
r3c, _ = analyse(0.319, -0.002, -0.752, -0.86, wcap=1); show('R3 with w capped at +1', r3c)
# pure dust closed check
rd, _ = analyse(1.002, -0.002, -1, 0, lam_res=0) if False else (None, None)
OR_save = OR
def dust_closed(Om):
    ok = 1 - Om
    E2 = lambda a: Om/a**3 + ok/a**2
    amax = Om/(-ok)
    eta = 2*mp.quad(lambda a: 1/(a*a*mp.sqrt(E2(a))), [0, 1, amax])
    return eta*mp.sqrt(-ok)/(2*mp.pi)
print('pure dust closed, laps bang->crunch (Om=1.5, 1.002):', mp.nstr(dust_closed(1.5), 10), mp.nstr(dust_closed(mp.mpf('1.002')), 10))
# residual Lambda threshold for recollapse in matter+curvature+Lambda
om, ok = 0.319, 0.002
print('Lambda_crit/rho_c0 = 4|Ok|^3/(27 Om^2) =', mp.nstr(4*ok**3/(27*om**2), 4))
for lr in [1e-9, 1e-8, 1.1e-8, 1.2e-8, 1e-7]:
    rr, _ = analyse(0.319, -0.002, -0.752, -0.86, lam_res=lr)
    print('  residual Lambda', lr, '-> amax', mp.nstr(rr.get('amax', 0), 5), 'laps_bang', mp.nstr(rr.get('laps_bang', 0), 4))
# other DESI DR2 combos
for nm, om_, w0, wa in [('Pantheon+', 0.3114, -0.838, -0.62), ('Union3', 0.3275, -0.667, -1.09), ('DESY5', 0.3191, -0.752, -0.86)]:
    rr, _ = analyse(om_, -0.002, w0, wa)
    print(nm, 'a_acc_end', mp.nstr(rr.get('a_acc_end', 0), 4), 't_acc_end', mp.nstr(rr.get('t_acc_end', 0), 4), 'amax', mp.nstr(rr.get('amax', 0), 5), 't_turn', mp.nstr(rr.get('t_turn_from_now', 0), 5), 'laps_bang', mp.nstr(rr.get('laps_bang', 0), 4))
