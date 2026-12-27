"""Q2. Equations of chi and phi with N, symbolic conservation; size of the difference from F Gamma chidot of the code in every phase."""
from dlib import *
import sympy as sp
t = sp.symbols("t"); f = lambda n: sp.Function(n)(t); ph, ch, a, rN, Ps, J = f("phi"), f("chi"), f("a"), f("rN"), f("Psi"), f("J"); mu, mm = sp.symbols("mu M", positive=True)
F, V, A, m, U = [sp.Function(n) for n in "FVAmU"]; pN = f("pN"); D = lambda x: sp.diff(x, t); H = D(a)/a
Lf = a**3*(D(ph)**2/2-V(ph)+F(ph)*D(ch)**2/2-F(ph)*m(ph)**2*(ch-A(ph))**2/2); de = sp.sqrt(F(ph))*(ch-A(ph))
# S_N[delta]: the variation with respect to delta gives a^3 J; J=-<i y Nbar gamma5 N> (P) or -(1/a^3) d(a^3 J5^0)/dt/f (D)
E = lambda q: D(sp.diff(Lf, D(q)))-sp.diff(Lf, q)-a**3*J*sp.diff(de, q)
sol = sp.solve([E(ph), E(ch)], [D(D(ph)), D(D(ch))], dict=True)[0]
W = F(ph)*m(ph)**2*(ch-A(ph))**2/2; K = D(ph)**2/2+F(ph)*D(ch)**2/2; rho = K+V(ph)+W; p = K-V(ph)-W
drN = -3*H*(rN+pN)-J*D(de)                               # nabla_mu T_N^{mu nu}=-J d^nu delta
psi1 = -3*H*mu**2/sp.diff(U(Ps), Ps)*D(Ps)                 # cuscuton (Psidot>0): 3H mu^2+U'=0, density U, pressure mu^2 Psidot-U
cus = sp.diff(U(Ps), Ps)*D(Ps)+3*H*mu**2*D(Ps)            # rhodot+3H(rho+p); zero on the constraint
tot = sp.simplify((D(rho)+3*H*(rho+p)).subs(sol)+drN+3*H*(rN+pN)); cus0 = sp.simplify(cus.subs(sp.Derivative(U(Ps), Ps), -3*H*mu**2))
Gam = sp.symbols("Gamma"); Q = sp.expand((-J*D(de)).subs(J, -Gam*D(de))); q2 = sp.simplify(Q-Gam*D(de)**2)
chi_force = sp.simplify((a**3*J*sp.diff(de, ch)/a**3).subs(J, -Gam*D(de))); code = -Gam*F(ph)*D(ch); diff = sp.simplify(chi_force-code)
exp_diff = -Gam*F(ph)*D(ph)*(sp.diff(F(ph), ph)/F(ph)/2*(ch-A(ph))-sp.diff(A(ph), ph))
out = dict(total_conservation_residual=str(tot), cuscuton_residual=str(cus0), Q_minus_Gamma_deltadot2=str(q2), chi_force_minus_code_minus_formula=str(sp.simplify(diff-exp_diff)),
  equations=dict(chi="(1/a^3) d(a^3 F chidot)/dt + F m^2 (chi-A) + sqrt(F) Gamma deltadot = 0", phi="phiddot+3H phidot+V'-F' chidot^2/2+d_phi W+(F' delta/(2F)-sqrt(F) A') Gamma deltadot = 0", N="rho_N'+3H(rho_N+p_N) = Gamma deltadot^2", deltadot="sqrt(F)(chidot-A' phidot)+F' delta phidot/(2F)", covariant="nabla_mu T_N^{mu nu} = -J d^nu delta, J=-Gamma u^mu d_mu delta"))
print(out)
if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "C4_joint_point")); import jlib; from jlib import vbg
    rows = []
    for mc, al in ((1e-14, 2.4e-23), (1e-14, 3e-20), (3.6e-14, 1e-21), (1.3e-13, 1.85e-24), (1.3e-13, 1.85e-21)):
        U, I, o, r = jlib.bg(mc, al, fit="pd_d1"); T = U.cyc(I["phase"], .5, trace=True); H0 = I["H0"]; q = U.P/40; row = dict(m=mc, alpha=al, P=U.P)
        # hot era
        s = T["field"]; y = s.y; n = s.t; F_ = np.array([U.lnF(p) for p in y[0]]); w = y[3]*np.exp(-3*n-F_[:, 0]); v = y[1]*np.exp(-3*n); M = np.array([U.mass(p)[0] for p in y[0]]); G = al*M
        rho = np.array([v[i]**2/2+U.V(y[0, i])[0]+np.exp(F_[i, 0])*(w[i]**2/2+M[i]**2*y[2, i]**2/2) for i in range(len(n))])+y[4]*np.exp(-4*n); Hh = np.array([U.H(x) for x in rho]); sF = np.exp(F_[:, 0]/2)
        dd = sF*(w+F_[:, 1]*v*y[2]/2); step = F_[:, 1] != 0; i0 = np.argmax(M > Hh)
        row["phi_where_m_equals_H"] = y[0, i0]; row["F_minus_1_there"] = math.expm1(F_[i0, 0]); row["phi_end_of_step_of_F"] = 4.; row["phi_mass_full"] = 6*q
        row["max_Gamma_over_H_while_F_varies"] = float((G/Hh)[step].max()); row["energy_lost_fraction_while_F_varies_derived"] = float(np.trapezoid((G*dd**2/rho/Hh)[step], n[step])); row["same_code"] = float(np.trapezoid((G*sF**2*w**2/rho/Hh)[step], n[step]))
        row["extra_force_on_phi_over_Vprime_plus_3Hphidot_max"] = float(np.max(np.abs(F_[:, 1]*sF*y[2]/2*G*dd/(3*Hh*v+1e-300))[step]))
        # after today: tracking, F falling, switch-off
        L = T["late"]; nn = np.linspace(L.t[0], L.t[-1], 40001); Y = L.sol(nn); ph_ = Y[0]; k = ph_ > 24*q; nn, ph_ = nn[k], ph_[k]; g = np.array([U.G(p)[0] for p in ph_]); v = Y[1][k]*np.exp(-3*nn)/g; S = [vbg.ramp(p, *U.Aw, U.S) for p in ph_]; A1 = .5*np.array([z[1] for z in S]); lf = np.array([U.lnF(p) for p in ph_]); m_ = np.array([U.mass(p)[0] for p in ph_])
        rh = g*v*v/2+np.array([U.V(p)[0] for p in ph_])+o["R"]*np.exp(-4*nn)+o["M"]*np.exp(-3*nn); HH = np.array([U.H(x) for x in rh]); cd = A1*v; cdd = np.gradient(cd, nn)*HH
        lagI = (cdd+(3*HH+lf[:, 1]*v)*cd); act = (A1 != 0) & (m_ > 0)
        row["H_over_H0_at_24_26_31_31.5_33"] = [float(np.interp(z*q, ph_, HH))/H0 for z in (24, 26, 31, 31.5, 33)]; row["Gamma_over_H_tracking_min_max"] = [float((al*m_/HH)[act].min()), float((al*m_/HH)[act].max())]
        row["lag_chi_minus_A_from_inertia_max"] = float(np.max(np.abs(lagI[act]/m_[act]**2))); row["lag_added_by_code_friction_max"] = float(np.max(np.abs(al*cd[act]/m_[act])))
        row["omega_drive_over_2M_N(M_N=m/4)"] = float(np.max(np.abs(np.gradient(np.log(np.abs(cd[act])+1e-300), nn[act])*HH[act])[5:-5])/(U.m/2)); row["N_from_today_to_release"] = float(nn[-1]-I["N0"])
        fr = .5*(ph_ > 31.5*q)*np.where(m_ > 0, 1, 0); z = np.array([1-vbg.ramp(p, *U.off, U.S)[0] for p in ph_]); row["threshold_crossing_phi_in_P40_units_for_M_N/m"] = {str(x): float(np.interp(-2*x, -z[ph_ > 31.5*q], ph_[ph_ > 31.5*q]/q)) for x in (.1, .25, .4, .45)}
        rows.append(row); print(json.dumps(slim(row)), flush=True)
    out["phases"] = rows; save("d2_covariant.json", out)
