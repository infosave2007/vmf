"""Sensitivity of F79 Nb SNR to the asserted 1e-8 shield factor, B_resid, Cu conductivity."""
import sys, math
sys.path.insert(0,'/home/user/vmf/verification'); sys.dont_write_bytecode=True
import nvg_frontier79_laserless_meissner_dp_and_unitary_li6_audit as f79
f74=f79.f74; HBAR=f74.HBAR
R=1e-6; dx=1e-6; m=4/3*math.pi*R**3*8570
gdp=f74._dp_self_energy_J(m,R,dx)/HBAR
ggas=f74._gas_decoherence_rate_Hz(1e-14,4.0,R,dx)
print("Gamma_DP=%.1f Hz Gamma_gas=%.2f Hz"%(gdp,ggas))
for sigma in (6e7,6e9):
  for B in (1e-4,1e-5,1e-6):
    for att in (1.0,1e-4,1e-8):
      gm=f79._magnetic_johnson_noise_Hz(sigma,4.0,5e-3,R,B,-1.0,dx,shield_attenuation=att)
      print(f"sigma={sigma:.0e} B={B:.0e} atten={att:.0e}: Gamma_mag={gm:.3e} Hz  SNR={gdp/(ggas+gm):.3g}")
# gas sat. rate vs pressure for SNR=3
print("P_max for SNR=3 (gas only):", 1e-14*(gdp/3)/ggas)
# wavepacket coherence length after free expansion from ground state of 100 Hz trap
w=2*math.pi*100; s0=math.sqrt(HBAR/(2*m*w)); t=0.1
print("sigma0=%.2e m, coherence length after 0.1s ~ hbar t/(2 m s0)=%.2e m"%(s0,HBAR*t/(2*m*s0)))
print("time to open dx=1um by free expansion from sigma0: %.2e s"%(dx*2*m*s0/HBAR))
