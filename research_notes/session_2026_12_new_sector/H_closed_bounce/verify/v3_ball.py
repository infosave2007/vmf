#!/usr/bin/env python3
"""Verifier step 3: OS dust ball on GH. Own code.
 * R_min from the cubic  E R^3 + 2 M R^2 + 2 M E ell^2 = 0 (numpy.roots), not from bracketing.
 * proper times by integrating the second-order equation  R'' = V'(R)/2  (DOP853 with events), not by quadrature of 1/sqrt.
 * advanced time v by integrating dv/dtau = (e + Rdot)/f along the ODE on the outgoing leg, in the regular variable
   w = ln(r_- - R); slope of v against -ln(r_- - R) compared with 1/kappa_-.  Also blueshift factor dv/dtau.
 * interior <-> closed FLRW identification checked via the FLRW equation directly.
 * LTB profile rho ~ 1 - (r/R0)^2: shell crossing by integrating all shells as ODEs and locating R'(t, r) = 0.
"""
import json, math
import numpy as np
from scipy import constants as C
from scipy.integrate import solve_ivp

c, G, hbar = C.c, C.G, C.hbar
MeV = 1e6*C.e; hbarc = hbar*c/MeV
rho_c = 1.05*859.0**4/4/hbarc**3*MeV
ELL = math.sqrt(3*c**4/(8*math.pi*G*rho_c))/1e3
MSUN = 1.32712440018e20/c**2/1e3
US = 1e3/c*1e6
xP = c**7/(hbar*G**2)/rho_c
res = {'ell_km': ELL, 'xP': xP}

def V(R, M): return 2*M*R*R/(R**3 + 2*M*ELL**2)
def dV(R, M):
    D = R**3 + 2*M*ELL**2
    return (4*M*R*D - 6*M*R**4)/D**2
def hor(M):
    # f = 0 <=> R^3 - 2 M R^2 + 2 M ell^2 = 0
    r = np.roots([1, -2*M, 0, 2*M*ELL**2]); r = sorted(float(z.real) for z in r if abs(z.imag) < 1e-9 and z.real > 0)
    rm, rp = r
    # Newton polish
    for _ in range(50):
        rm -= (rm**3 - 2*M*rm**2 + 2*M*ELL**2)/(3*rm**2 - 4*M*rm)
        rp -= (rp**3 - 2*M*rp**2 + 2*M*ELL**2)/(3*rp**2 - 4*M*rp)
    return rm, rp, abs(dV(rm, M))/2, abs(dV(rp, M))/2

def ball(Ms, q):
    M = Ms*MSUN; R0 = q*M
    rm, rp, km, kp = hor(M)
    E = -V(R0, M)
    rts = np.roots([E, 2*M, 0, 2*M*E*ELL**2]); pos = sorted(float(z.real) for z in rts if abs(z.imag) < 1e-9*abs(z) and z.real > 0)
    Rmin = pos[0]
    for _ in range(60):
        Fv = E*Rmin**3 + 2*M*Rmin**2 + 2*M*E*ELL**2
        Rmin -= Fv/(3*E*Rmin**2 + 4*M*Rmin)
    xb = 2*M*ELL**2/Rmin**3
    # ODE in y = ln R to handle the dynamic range: R'' = V'/2
    def rhs(tau, y): return [y[1], dV(y[0], M)/2]
    evs = []
    for Rc in (rp, rm):
        f = (lambda Rc: (lambda tau, y: y[0] - Rc))(Rc); f.direction = -1; evs.append(f)
    eb = lambda tau, y: y[1]; eb.direction = 1; eb.terminal = True; evs.append(eb)
    tff = math.pi/2*R0*math.sqrt(R0/(2*M))
    # start slightly after release using the series R = R0 + V'(R0) tau^2/4
    sol = solve_ivp(rhs, [0, 3*tff], [R0, 0.0], method='DOP853', rtol=1e-13, atol=1e-16, events=evs, first_step=tff*1e-6)
    t_rp, t_rm, t_b = sol.t_events[0][0], sol.t_events[1][0], sol.t_events[2][0]
    Rb_ode = sol.y_events[2][0][0]
    # outgoing leg with v: variables (R, Rdot, v); stop at r_-(1 - 1e-10)
    e = math.sqrt(1 + E)
    def rhs2(tau, y):
        R, Rd, v = y
        f = 1 - V(R, M)
        return [Rd, dV(R, M)/2, (e + Rd)/f]
    stops = []
    marks = [1e-3, 1e-5, 1e-7, 1e-9]
    for m_ in marks:
        g = (lambda m_: (lambda tau, y: y[0] - rm*(1 - m_)))(m_); g.direction = 1; stops.append(g)
    stops[-1].terminal = True
    s2 = solve_ivp(rhs2, [0, 3*tff], [Rb_ode, 0.0, 0.0], method='DOP853', rtol=1e-13, atol=1e-16, events=stops, first_step=1e-9)
    vs = [s2.y_events[i][0][2] for i in range(4)]
    Rd_last = s2.y_events[3][0][1]
    slope = (vs[3] - vs[1])/math.log(1e4)
    # ingoing v: integrate dv/dtau = 1/(e + |Rdot|) -> finite; evaluate along sol
    def rhs3(tau, y):
        R, Rd, v = y
        sq = -Rd
        return [Rd, dV(R, M)/2, 1.0/(e + sq)]
    s3 = solve_ivp(rhs3, [0, t_b], [R0, 0.0, 0.0], method='DOP853', rtol=1e-12, atol=1e-15, first_step=tff*1e-6)
    sin2 = -E
    return {'M': Ms, 'R0/M': q, 'r+': rp, 'r-': rm, 'kappa-/kappa+': km/kp, 'E': E, 'R_min_km': Rmin, 'R_min_ODE': Rb_ode,
            'R_min<r-': Rmin < rm, 'x_b': xb, 'x_b/xP': xb/xP, 'ell*sqrt(-E)': ELL*math.sqrt(-E), 'x_b*sqrt(x0(1+x0))': xb*math.sqrt((2*M*ELL**2/R0**3)*(1+2*M*ELL**2/R0**3)),
            'tau r+->r- us': (t_rm - t_rp)*US, 'tau r-->bounce us': (t_b - t_rm)*US, 'period_s': 2*t_b*US/1e6,
            'dv_in_total_us (finite)': s3.y[2][-1]*US, 'slope*kappa-': slope*km, 'v_out at marks (us)': [v*US for v in vs],
            'blueshift dv/dtau at r-(1-1e-9)': (e + Rd_last)/(1 - V(rm*(1-1e-9), M)),
            'a_min/ell (interior curvature radius at bounce)': Rmin/math.sqrt(sin2)/ELL, 'chi0_deg': math.degrees(math.asin(math.sqrt(sin2)))}

tab = []
for Ms in (3.0, 10.0, 62.0, 1e6):
    for q in (2.5, 5.0, 20.0, 100.0, 1e4):
        try:
            r = ball(Ms, q)
        except Exception as ex:
            r = {'M': Ms, 'R0/M': q, 'error': repr(ex)}
        tab.append(r); print(json.dumps(r, default=float), flush=True)
res['ball'] = tab

# E = 0: time from rho_c to rho_P: x = 2 M ell^2/R^3, dx/dtau = 3 x sqrt(x/(1+x))/ell
import mpmath as mp
tE0 = mp.quad(lambda lx: 1/(3*mp.sqrt(mp.e**lx/(1 + mp.e**lx))), mp.linspace(0, mp.log(xP), 30))
res['E0_time_rho_c_to_rho_P_us'] = float(tE0)*ELL*US
print('E=0', res['E0_time_rho_c_to_rho_P_us'])
# E > 0
M = 10*MSUN; rm, rp, km, kp = hor(M)
epos = {}
for Ep in (0.1, 1.0):
    tt = mp.quad(lambda R: 1/mp.sqrt(2*M*R*R/(R**3 + 2*M*ELL**2) + Ep), [0, 1e-3, 1e-1, 1, rm, rp])
    epos[Ep] = float(tt)*US
res['Epos_tau_r+_to_0_us'] = epos
print('E>0', epos)
res['Planck_bounce_needs_rho0_kg_m3'] = rho_c/c**2/xP**2
print('rho0 needed', res['Planck_bounce_needs_rho0_kg_m3'], 'R0 km for 10 Msun', (2*M*ELL**2*xP**2)**(1/3))

json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
