import math, json
G=6.6743e-11; c=2.99792458e8; Msun=1.98847e30; Mpc=3.0856775814913673e22; mp=1.67262192e-27; sT=6.6524587e-29
out={}
# --- 3.2a PBH Bondi-Hoyle feedback (own algebra, cgs-free SI)
H0=72.1483; h=H0/100; obh2=0.0228207; och2=0.1338742
Om=(obh2+och2+0.06/93.14)/h**2; fb=obh2/h**2/Om; fc=och2/h**2/Om
H0s=H0*1e3/Mpc; rc0=3*H0s**2/(8*math.pi*G)
z=0.5; E2=Om*(1+z)**3+1-Om; rcz=rc0*E2; Hz=H0s*math.sqrt(E2)
M=1e14*Msun; R=(3*M/(4*math.pi*200*rcz))**(1/3); v=math.sqrt(G*M/R)
m=1.94*Msun; rho_g=200*fb*rcz
mdot=4*math.pi*0.1*(G*m)**2*rho_g/v**3
L=0.1*mdot*c**2; Ledd=4*math.pi*G*m*mp*c/sT
N=0.05*fc*1e14/1.94
tdyn=1/(math.sqrt(200)*Hz)
Eb=0.6*fb*G*M**2/R
out['pbh']=dict(v_vir_kms=v/1e3,mdot_kg_s=mdot,L_W=L,L_over_Ledd=L/Ledd,N=N,E_bind_J=Eb,ratio_tdyn=N*L*tdyn/Eb,ratio_hubble=N*L/Hz/Eb, ratio_if_all_at_Eddington_tdyn=N*Ledd*tdyn/Eb)
# --- 3.2b axiogenesis: Y_theta = Y_B / (c_B (T/f_a)^2) ; rho_a/s = C m_a Y_theta, C = 2 (Co-Harigaya)
eta=6.12e-10; YB=eta/7.04
fa=1.075e11; ma_eV=5.691e-6*1e12/fa; T=131.7
rc_over_s_eV = 3.6445e-9*1e9/ (1)  # rho_c/s0 = 3.64e-9 h^2 GeV -> eV
for label,Y in (('repo_uses_eta_as_nB_over_s',eta),('correct_nB_over_s',YB)):
    for cB in (1,0.1):
        Yth=Y/(cB*(T/fa)**2)
        Oh2=2*ma_eV*Yth/(3.6445)   # eV / (3.6445 eV) : rho_c/(s0 h^2)=3.6445e-9 GeV=3.6445 eV
        out[f'axio_{label}_cB{cB}']=dict(Omega_h2=Oh2,over=Oh2/0.12)
# --- 3.2c Salpeter growth
def age(z,H0,Om):  # flat LCDM, matter+Lambda
    OL=1-Om; return 2/(3*math.sqrt(OL))*math.asinh(math.sqrt(OL/Om)*(1+z)**-1.5)/(H0*1e3/Mpc)/3.15576e13  # Myr
for name,H0_,Om_ in (('NVG',72.1483,0.302236),('Planck',67.4,0.315)):
    for tgt,Mt,zt in (('GNz11',1.6e6,10.6),('UHZ1',4e7,10.1)):
        for zs in (30,1e6):
            dt=age(zt,H0_,Om_)-age(zs,H0_,Om_)
            tS=450*0.1/(1-0.1)   # Myr e-fold
            fE=math.log(Mt/1.94)*tS/dt
            out[f'grow_{name}_{tgt}_zstart{zs:g}']=dict(dt_Myr=dt,fEdd=fE,M_at_fEdd1=1.94*math.exp(dt/tS))
json.dump(out,open('v32_exclusions.json','w'),indent=1); print(json.dumps(out,indent=1))
