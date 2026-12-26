"""B with entropy conservation, dark matter mass bound by a momentum integral, moving minimum, M1 numbers."""
from p0 import *
from scipy.integrate import solve_ivp
OM, h = .3130337252243024, .6733811628737679; H0 = h*2.1332e-42; RC = 3*H0**2*MP**2; RM = OM*RC; T0 = 2.3482e-13; s0 = 2*math.pi**2/45*3.931*T0**3
def decay(m, G):
    """physical units, own integration: rho_chi, entropy S=s a^3, X = N_X a^3 per unit branching (one decay gives 2 X of momentum m/2)"""
    y0 = 3*(3e3*G*MP)**2
    def f(N, y):
        r = y[0]; S = y[1]; T = max((S*math.exp(-3*N)*45/2/math.pi**2/10.75)**(1/3), 1e-12)
        for _ in range(30): T = (S*math.exp(-3*N)*45/2/math.pi**2/gs(T))**(1/3)
        H = math.sqrt((r+math.pi**2/30*ge(T)*T**4)/3)/MP; q = G*r/H; return [-3*r-q, q*math.exp(3*N)/T, q*math.exp(3*N)/m*2, q*math.exp(4*N)/m*2, q*math.exp(5*N)/m*2]
    s = solve_ivp(f, (0, 13), [y0, 1e-3*y0**.75, 0, 0, 0], method="LSODA", rtol=1e-8, atol=[1e-30*y0, 1e-12*y0**.75]+[1e-14*y0/m]*3); r, S, n, q1, q2 = s.y[:, -1]
    a0 = (S/s0)**(1/3)                                      # scale factor today
    pm = m/2*q1/n/a0; prms = m/2*math.sqrt(q2/n)/a0; Yn = n/S*s0      # number density today at branching 1
    # thermal relic of 5.3 keV: T_x from Omega h^2=0.12, rms and mean momentum
    mw = 5.3e-6; Tx = (RM*.843/mw/(3*1.2020569/4/math.pi**2*2))**(1/3); vrms, vm = 3.597*Tx/mw, 3.151*Tx/mw
    mx = prms/vrms; return dict(B=(RM/(Yn*m/2)), m_X_min_keV_rms=mx*1e6, m_X_min_keV_mean=pm/vm*1e6, branching_of_decays_at_min=RM*.843/(Yn*mx))
if __name__ == "__main__":
    G0 = (5.96/.7)**2*HS; o = {"matter": []}
    for m, G in ((.05, G0), (2., G0), (2e3, G0), (1.2e4, G0), (2., Hrad(2/3)), (200., Hrad(200/3)), (2e3, Hrad(2e3/3)), (1.2e4, Hrad(4e3))): o["matter"].append(dict(m_GeV=m, T_dec=T_at(G), Gamma=G, **decay(m, G))); print(o["matter"][-1])
    rde = .687*RC; al = lambda m: G0/m; o["moving_minimum"] = []
    for m in (2., 200., 1.2e4):
        for a in (al(m), Hrad(m/3)/m):
            y = math.sqrt(8*math.pi*a/3); Gh = {2.: 3.7e-8, 200.: 1.43}.get(m); mu = math.sqrt(a*m/Gh)*abs(125.2**2-m*m)/246.22 if Gh else math.sqrt(8*math.pi*a)*m
            o["moving_minimum"].append(dict(m_GeV=m, alpha=a, higgs_tree_over_DE=-(mu*CH0)**2/4/.129/rde, higgs_loop_if_other_sign=4*(mu*CH0)**2/64/math.pi**2/rde, yukawa_over_DE=12*(y*CH0)**4/64/math.pi**2/rde)); print(o["moving_minimum"][-1])
    save("p5_matter.json", o)
