"""V7. Mass of delta from relic neutrinos; is delta -> -delta exact; Majorana N. Mass matrices diagonalised with 80 digits; x=y delta/M (M=1)."""
import os, json, math
import mpmath as mp
mp.mp.dps = 80; HERE = os.path.dirname(os.path.abspath(__file__)); pi = math.pi; out = {}
def sv(A):  # singular values
    return sorted([mp.sqrt(abs(e)) for e in mp.eigh(A.H*A)[0]])
def dirac(x, a, U, th=pi/2, muL=0):
    """basis nu, N_R^c, N_L; a: neutrino Majorana mass of other origin; coupling phase th; muL: Majorana mass of N_L"""
    mD = mp.mpf(U); C = 1+mp.expj(mp.mpf(th) if th != pi/2 else mp.pi/2)*x; return mp.matrix([[a, mD, 0], [mD, 0, C], [0, C, muL]])
def majorana(x, a, U, ph=0): mD = mp.mpf(U); return mp.matrix([[a*mp.expj(ph), mD], [mD, 1+1j*x]])
h = mp.mpf("1e-12")
def der(f): a, b, c = f(-h), f(mp.mpf(0)), f(h); return b, (c-a)/(2*h)/b, (c-2*b+a)/h**2/b
rows = []
for U2 in ("1e-4", "1e-6"):
    U = mp.sqrt(mp.mpf(U2)); a = mp.mpf("1e-9")
    for name, f in {"Dirac N, neutrino mass from elsewhere": lambda x: sv(dirac(x, a, U))[0], "Dirac N, mass of N_L (inverse seesaw)": lambda x: sv(dirac(x, 0, U, muL=mp.mpf("1e-3")))[0], "Dirac N, coupling phase 80 degrees": lambda x: sv(dirac(x, a, U, th=80*pi/180))[0], "Majorana N, plus other mass 0.3 of its share, phase 1": lambda x: sv(majorana(x, mp.mpf(".3")*U*U, U, 1.))[0], "Dirac N with N_L mass and other mass, phase 1": lambda x: sv(dirac(x, mp.expj(1.)*mp.mpf("1e-3")*U*U, U, muL=mp.mpf("1e-3")))[0]}.items():
        m0, d1, d2 = der(f); rows.append(dict(case=name, U2=float(U2), m_light=float(m0), dlnm_dx=float(d1), d2lnm_dx2=float(d2), d2_over_2U2=float(d2/(2*U*U)))); print(rows[-1], flush=True)
out["derivatives"] = rows
# loop of all states: sum m_i^2 and sum m_i^4: odd part in x?
def odd(f, x=mp.mpf("0.01")): g = lambda z: mp.fsum([m**4*mp.log(m) for m in sv(f(z)) if m > 0]); return float((g(x)-g(-x))/(g(x)+g(-x)))
U = mp.mpf("1e-3"); out["odd_part_of_loop"] = {"Dirac, other mass with phase": odd(lambda x: dirac(x, mp.expj(1.)*mp.mpf("1e-9"), U)), "Majorana N, other mass with phase": odd(lambda x: majorana(x, mp.mpf(".3")*U*U, U, 1.))}; print(out["odd_part_of_loop"])
H0 = 1.44e-42; hbc = 1.973e-14; res = []; mnu = 5e-11
for m, al, U2, nr, J in ((1.988, 2.4e-23, 1e-7, 3.82, 8.8e-127), (1.988, 2e-20, 1e-8, 3.81, 9.3e-127), (25.84, 1.85e-24, 1e-11, 3.71, 2.0e-126), (25.84, 3e-19, 1e-11, 3.70, 2.1e-126)):
    M = m/4; y2 = 8*pi*al; n = 112*hbc**3*math.exp(-3*nr); base = n*mnu*y2/M**2
    res.append(dict(m_GeV=m, alpha=al, U2=U2, mu_over_H0_if_N_makes_the_mass=-math.sqrt(base)/H0, mu_over_H0_if_other_origin_Dirac_N=math.sqrt(2*U2*base)/H0, allowed_share_of_neutrino_mass=(.0145*H0)**2/base, seesaw_mass_of_single_Majorana_N_eV=U2*M*1e9, share_that_N_would_make=U2*M/mnu, allowed_mass_of_N_L_relative=(.0145*H0)**2/(2*base)*mnu/(U2*M),
        cos_phase_max_Dirac=J/(n*mnu*2*U2*math.sqrt(y2)/M), J_from_Majorana_over_limit_at_share_1=n*mnu*math.sqrt(y2)/M/J)); print(res[-1])
out["cosmology"] = res; json.dump(out, open(os.path.join(HERE, "v6_neutrino.json"), "w"), indent=0, default=float)
