import numpy as np, math
G=6.67430e-11; c=299792458.0; Ms=1.98847e30; Mpc=3.0856775814913673e22
f=np.linspace(20,5000,200000); D=40*Mpc
def asd(f,d):
    if d=="O4": return 4.5e-24*np.sqrt((28/f)**7+(180/f)**1.4+0.65+(f/290)**2)
    if d=="A#": return 2.0e-24*np.sqrt((22/f)**7+(170/f)**1.4+0.55+(f/320)**2)
    return 3.5e-25*np.sqrt((8/f)**8+(70/f)**1.8+0.5+(f/850)**1.8)
M=4.8; R=0.5; dF=1966.705
env=np.exp(-0.5*((f-2400)/1100)**2); g=max(22.0,dF*(1-R)/(math.pi*math.sqrt(R)))
comb=sum(1/(1+((f-n*dF)/g)**2) for n in range(1,5)); raw=env*comb
dEdf=0.004*R*R*M*Ms*c*c*raw/np.trapezoid(raw,f)
print("E_echo/(Mc^2)=",0.004*R*R, " E_echo [Msun c^2]=",0.004*R*R*M)
for d in ("O4","A#","ET"):
    I=np.trapezoid(dEdf/(f*f*asd(f,d)**2),f)
    s_auth=math.sqrt(4*G/(5*math.pi*c**3*D*D)*I); s_FH=math.sqrt(2*G/(5*math.pi**2*c**3*D*D)*I)
    print(f"{d}: ASD(2kHz)={asd(np.array([2000.]),d)[0]:.3g}  SNR author-prefactor={s_auth:.2f}  Flanagan-Hughes angle-avg={s_FH:.2f}  ratio={s_auth/s_FH:.3f} (sqrt(2pi)={math.sqrt(2*math.pi):.3f}); horizon(SNR=8) FH={40*s_FH/8:.1f} Mpc")
