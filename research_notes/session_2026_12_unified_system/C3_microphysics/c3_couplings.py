"""Couplings that give Gamma=alpha m, and what the same coupling does before the decay, along the traces of c1."""
from common import *
import sympy as sp
V, MH = 246.22, 125.2
MF = [(5.11e-4, 1), (.10566, 1), (1.777, 1), (.095, 3), (1.27, 3), (4.18, 3), (172.5, 3)]
def higgs_width(m):
    """tree widths of a Higgs of mass m; hadrons as quarks and gluons above 2 GeV, below 2 GeV leading order chiral pions (order of magnitude)"""
    G = 0.
    for i, (f, nc) in enumerate(MF):
        if nc == 3 and m < 2.: continue
        if f == .095 and m < 2: continue
        run = 1. if nc == 1 or f > 100 else (.6 if m > 20 else .8)            # running mass, from memory, 30 percent
        if m > 2*f: G += nc*m*(f*run)**2/8/math.pi/V**2*(1-4*f*f/m/m)**1.5
    if m > 2.: G += (.12/math.pi)**2*m**3/8/math.pi/V**2*(1 if m < 300 else 0)*((.25/.12)**2 if m < 10 else 1)
    if .28 < m < 2.: G += 3*m**3/32/math.pi/V**2*(2/9)**2*(1+11/2*.14**2/m**2)**2*math.sqrt(1-4*.14**2/m**2)
    for M, c in ((80.38, 2), (91.19, 1)):
        if m > 2*M: x = 4*M*M/m/m; G += c*m**3/32/math.pi/V**2*math.sqrt(1-x)*(1-x+.75*x*x)
    return G
def gq(T): return float(np.interp(math.log(T), np.log([1e-3, .02, .15, .5, 5., 200., 1e30]), [3, 3, 6, 15, 21, 25, 25]))
def width_check():
    """a -> gamma gamma from L=-(1/4 Lambda) a F Ftilde: |M|^2 summed = m^4/(2 Lambda^2), Gamma=|M|^2/(16 pi m)/2"""
    m, L = sp.symbols("m Lambda", positive=True); g = 1/L; k1 = sp.Matrix([m/2, 0, 0, m/2]); k2 = sp.Matrix([m/2, 0, 0, -m/2]); s = 0
    lc = lambda a, b, c, d: sp.LeviCivita(a, b, c, d); met = sp.diag(1, -1, -1, -1)
    pol = [sp.Matrix([0, 1, 0, 0]), sp.Matrix([0, 0, 1, 0])]
    for e1 in pol:
        for e2 in pol:
            A = g*sum(lc(a, b, c, d)*k1[a]*e1[b]*k2[c]*e2[d] for a in range(4) for b in range(4) for c in range(4) for d in range(4)); s += A**2
    G = sp.simplify(s/(16*sp.pi*m)/2); return str(G), bool(sp.simplify(G-m**3/(64*sp.pi*L**2)) == 0)
q6 = json.load(open(os.path.join(HERE, "..", "verify_H2_one_action_cycle", "v6_quanta.json")))["chi_quanta:E_b=2.2e16 C=249 (variant C)"]
KS = 10.**np.arange(-2.5, 1.0, .1)[:len(q6["n"])]; NK = np.array(q6["n"][:len(KS)])
def quanta_energy(n, m): p = KS*UNIT*math.exp(-n); return float(np.trapezoid((KS*UNIT)**3*NK/2/math.pi**2*np.sqrt(p*p+m*m), np.log(KS)))*math.exp(-3*n), float(KS[np.argmax(KS**3*NK)]*UNIT*math.exp(-n))
def point(p):
    m, al = p["m_GeV"], p["alpha"]; G = al*m; d = np.load(os.path.join(WORK, f"tr_{m:g}_{p['case']}.npz"))["t"]; n, H, T, chi, rc = d[:, 0], d[:, 1], d[:, 2], d[:, 3], d[:, 4]
    i0 = int(np.argmax(H < m)); idec = int(np.argmax(H < G)); s = slice(i0, idec); N = n[s]; Ts, Hs = T[s], H[s]; amp = np.sqrt(2*rc[s])/m; I = lambda r: float(np.trapezoid(r/Hs, N))
    o = {k: p[k] for k in ("m_GeV", "case", "alpha", "Gamma_GeV", "T_dec_Gamma_eq_H", "T_RH_Gamma_eq_3H")}; o["T_max_no_blocking"] = float(Ts.max()); o["vacuum_decay_integral"] = I(np.full_like(Hs, G))
    L = math.sqrt(m**3/64/math.pi/G); o["P"] = dict(Lambda=L, g_GeV_inv=1/L, chi0_over_Lambda=.5*MPL/L, evaporation_Primakoff=I(np.array([1.105e-3*t**3*gq(t)/L**2 for t in Ts])))
    Lg = math.sqrt(8)*L; as_ = np.interp(np.log(Ts), np.log([1., 10., 100., 1e4, 1e7]), [.45, .2, .12, .07, .045]); o["P_gluon"] = dict(Lambda=Lg, evaporation_sphaleron=I(100*as_**3*4*math.pi**2*Ts**3/Lg**2*(Ts > 1.)))
    o["S"] = dict(Lambda=L, chi0_over_Lambda=.5*MPL/L, tadpole_over_amplitude_max=float((.6*Ts**4/L/m**2/amp).max()))
    y = math.sqrt(8*math.pi*al/3); ln2 = 2*.05*as_**2*Ts**4/amp**2/m**2
    o["Y"] = dict(y_for_3_colours=y, fermion_mass_from_chi0_GeV=y*.5*MPL, open_when_chi_below_GeV=m/2/y, H_when_decay_opens_over_Gamma=float(np.interp(-(m/2/y), -amp, Hs)/G) if amp[-1] < m/2/y else None, thermal_mass2_over_m2_max=float((y*y*Ts**2/2/m**2).max()), evaporation=I(.1*y*y*as_*Ts), log_potential_over_m2_max=float(ln2.max()),
                  fermion_preheating_energy_fraction=float(y*.5*MPL*(y*.5*MPL*m)**1.5/(math.pi**2*3)*6/(m*m*(.5*MPL)**2/2)), loop_CW_over_tree=float(12*y**4*(.5*MPL)**4/64/math.pi**2/(m*m*(.5*MPL)**2/2)))
    if m < 2*MH:
        Gh = higgs_width(m); th = math.sqrt(G/Gh); mu = th*abs(MH**2-m*m)/V if abs(MH**2-m*m) > 100 else float("nan")
    else: th = None; Gh = None; mu = math.sqrt(8*math.pi*al)*m
    if th is not None and th > 1: o["H"] = dict(sin_theta=th, Gamma_h=Gh, fail="needs mixing above 1")
    else:
        lam = .129; yf = np.interp(np.log(Ts), np.log([.02, .2, 1., 5., 40., 100., 1e9]), [2e-6, 4e-4, 6e-3, .018, .03, .9, .9])
        rate = np.where(Ts > 130., .03*mu**2/np.maximum(Ts, m), ((th or mu*V/max(m*m, MH**2))**2)*yf**2*.02*Ts) if mu == mu else np.zeros_like(Ts)
        o["H"] = dict(sin_theta=th, Gamma_h=Gh, mu_GeV=mu, max_higgs_vev_from_chi0=math.sqrt(mu*.5*MPL/2/lam), higgs_energy_over_chi_energy=mu**2/2/lam/m**2, tadpole_over_amplitude_max=float((mu*Ts**2/6/m**2/amp).max()), evaporation=I(rate))
    eq, pk = quanta_energy(n[idec], m); o["bounce_quanta"] = dict(energy_over_condensate_at_decay=eq/rc[idec-1]*1., peak_momentum_over_m_at_decay=pk/m); o["amplitude_at_decay_over_MPl"] = float(amp[-1]/MPL)
    return o
if __name__ == "__main__":
    out = {"width_check": width_check(), "quanta_charge_check_should_be_1": quanta_energy(0., 0.)[0]/EB**4/R0C, "points": []}; print(out)
    print("Gamma_h(125.2) MeV (without WW*, ZZ*: 3.2 expected)", higgs_width(125.2)*1e3)
    for p in json.load(open("c1_background.json"))["points"]:
        if p["case"] == "old" or "fail" in p: continue
        r = point(p); out["points"].append(r); f = lambda x: "%.2g" % x if isinstance(x, float) else x
        print(f(r["m_GeV"]), r["case"], "Tmax", f(r["T_max_no_blocking"]), "vac", f(r["vacuum_decay_integral"]), *[k+":"+",".join(f"{q[:14]}={f(z)}" for q, z in r[k].items()) for k in ("P", "P_gluon", "S", "Y", "H", "bounce_quanta")], sep=" | ")
    save("c3_couplings.json", out)
