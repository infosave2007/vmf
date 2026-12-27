"""Edges in alpha for the P channel: reheating, hadronic, T_dec<m/3, one-loop correction to W."""
from hnl import *
from chain import GMIN
from scipy.optimize import brentq
CH0 = .5*MPL
GT = np.array([[1e-3, 10.75], [.05, 11.], [.1, 17.], [.15, 26.], [.2, 45.], [.4, 61.75], [1., 72.], [4., 82.], [10., 86.25], [100., 100.], [200., 106.75], [1e6, 106.75]])   # effective number of degrees of freedom, rough, from memory
gs = lambda T: np.interp(np.log(T), np.log(GT[:, 0]), GT[:, 1])
Hr = lambda T: np.sqrt(np.pi**2*gs(T)/90)*T*T/MPL
def T_dec(G): return brentq(lambda l: math.log(Hr(math.exp(l))/G), math.log(1e-5), math.log(1e8))   # ln T at Gamma=H
def Ghad(m):
    """limit of arXiv:2610.03455 eq. (13), 3 sigma, decay to b bbar, Gamma=H with g*=10.75; fitted there for 20 to 100 GeV, extrapolated below"""
    T = (10.3-.42*math.log10(m))*1e-3; return math.sqrt(math.pi**2*10.75/90)*T*T/MPL
def a_lo(m): return max(GMIN, Ghad(m))/m
def a_T(m): return float(Hr(m/3))/m
beta = lambda m, M: math.sqrt(1-4*(M/m)**2)
def loop(m, al, M):
    """-4/(64 pi^2) Meff^4 (ln(Meff^2/m^2)-3/2), Meff^2=M_N^2+y^2 delta^2, minus the value and the slope in delta^2 at zero (vacuum energy and mass of delta), over m^2 chi_0^2/2"""
    y2 = 8*math.pi*al/beta(m, M); s = y2*CH0**2; f = lambda q: -(4/64/math.pi**2)*q*q*(math.log(q/m/m)-1.5); return (f(M*M+s)-f(M*M)+(4/64/math.pi**2)*s*2*M*M*(math.log(M*M/m/m)-1))/(m*m*CH0**2/2)
def a_loop(m, M):
    g = np.geomspace(1e-26, 1e-12, 1500); v = np.array([abs(loop(m, a, M)) for a in g]); return float(g[np.argmax(v > .1)])
