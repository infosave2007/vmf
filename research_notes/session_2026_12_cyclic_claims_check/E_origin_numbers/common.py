"""Shared constants (CODATA via scipy.constants) and cosmology inputs."""
import math
from scipy import constants as C

c = C.c
G = C.G
hbar = C.hbar
kB = C.k
eV = C.e
GeV = 1e9 * eV
m_p = C.m_p
e_ch = C.e
eps0 = C.epsilon_0
alpha = C.fine_structure

Mpc = 3.0856775814913673e22       # m (IAU)
yr = 365.25 * 86400.0             # Julian year, s
Gyr = 1e9 * yr
ly = c * yr
Gly = 1e9 * ly
L_sun = 3.828e26                  # W, IAU nominal
M_sun = 1.98841e30                # kg

# Planck units
m_P = math.sqrt(hbar * c / G)                 # non-reduced Planck mass, kg
l_P = math.sqrt(hbar * G / c**3)
t_P = l_P / c
m_P_GeV = m_P * c**2 / GeV                    # 1.2209e19 GeV
M_Pl_red_GeV = m_P_GeV / math.sqrt(8 * math.pi)  # reduced, 2.435e18 GeV

# cosmology (main set)
H0_kms = 67.4
H0 = H0_kms * 1e3 / Mpc
Omega_m = 0.315
T_cmb = 2.7255
N_eff = 3.046
h = H0_kms / 100.0
Omega_gamma = 2.4728e-5 / h**2 * (T_cmb / 2.7255)**4
Omega_r = Omega_gamma * (1 + 0.22710731766 * N_eff)
Omega_L = 1.0 - Omega_m - Omega_r
rho_c = 3 * H0**2 / (8 * math.pi * G)
R_H = c / H0
AGE = 13.8 * Gyr


def summary():
    return dict(c=c, G=G, hbar=hbar, kB=kB, m_p_kg=m_p, m_P_kg=m_P, l_P_m=l_P, t_P_s=t_P,
                m_P_GeV=m_P_GeV, M_Pl_reduced_GeV=M_Pl_red_GeV,
                H0_km_s_Mpc=H0_kms, H0_SI=H0, Omega_m=Omega_m, Omega_r=Omega_r, Omega_L=Omega_L,
                rho_c_kg_m3=rho_c, R_H_m=R_H, R_H_Gly=R_H / Gly, Gyr_s=Gyr, ly_m=ly,
                L_sun_W=L_sun, age_s=AGE)
