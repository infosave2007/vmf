import math, numpy as np
hbar=1.054571817e-34; h=2*math.pi*hbar; c=299792458; eV=1.602176634e-19
# Hydrogen 2p
tau=1.5961e-9; G=1/tau
lam=121.567e-9
E=10.2*eV; E_exact=h*c/lam
print("E_LyA eV", E_exact/eV, "Gamma",G,"Gamma/2pi MHz",G/2/math.pi/1e6)
print("ML/Lloyd rate 2E/(pi hbar), E=10.2eV:", 2*E/(math.pi*hbar))
print("orthogonalisation rate for equal superposition E/(pi hbar):", E/(math.pi*hbar))
print("Q = omega/Gamma:", (E_exact/hbar)/G)
mH=1.00782503*1.66053906660e-27
print("Lloyd with rest energy m c^2:", 2*mH*c**2/(math.pi*hbar))
step=30*0.1/G
print("input step ns",step*1e9,"inputs/s",1/step, "ML ops per input step (10.2 eV)", 2*E/(math.pi*hbar)*step)
print("ratio ML rate / input rate", 2*E/(math.pi*hbar)*step)
def Isat(lam,G): return math.pi*h*c*G/(3*lam**3)
print("Isat H Lya W/cm2", Isat(lam,G)/1e4)
# Omega = 2 Gamma -> s=2 Omega^2/Gamma^2 = 8 ; I = s*Isat/2? I/Isat = 2 Omega^2/Gamma^2
s=2*(2.0)**2; print("I/Isat for Omega=2Gamma", s, "I W/cm2", s*Isat(lam,G)/1e4)
# Rb D2
tRb=26.2348e-9; GRb=1/tRb; lRb=780.241e-9
print("Rb Gamma/2pi MHz",GRb/2/math.pi/1e6,"Isat(2-level formula) mW/cm2",Isat(lRb,GRb)/1e4*1e3)
stepRb=3/GRb; print("Rb input step ns",stepRb*1e9,"inputs/s",1/stepRb,"node time ns",0.1/GRb*1e9, "node mod freq GHz",GRb/0.1/1e9)
print("H node time ps",0.1/G*1e12,"node rate GHz",G/0.1/1e9)
# photons per node per atom-run
for eta in (0.01,0.05,0.3):
    for pe in (0.3,):
        n=0.1*pe*eta
        # equivalent of binomial N shots: std sqrt(f(1-f)/N), relative r = sqrt((1-f)/(f N)); Poisson n counts: 1/sqrt(n)
        for N in (100,1e4):
            ncounts=N*pe/(1-pe)
            print(f"eta={eta} pe={pe} counts/node/run={n:.2e}; N_eq={N:g} needs {ncounts:.0f} counts -> {ncounts/n:.2e} repetitions/atoms")
print("photons emitted per input step (pe~0.3):", G*0.3*step)
# Holevo
print("Holevo: 1 qubit -> <=1 bit per copy; per input step <= 1 bit from projective readout of 1 atom")
