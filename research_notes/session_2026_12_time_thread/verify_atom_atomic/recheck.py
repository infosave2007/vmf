import math
h=6.62607015e-34;hb=h/2/math.pi;c=299792458;e=1.602176634e-19;me=9.1093837015e-31;mp=1.67262192369e-27;a=7.2973525693e-3
Ry=13.605693122994; mu=me*mp/(me+mp); RyH=Ry*mu/me
T1=h/(2*Ry*e); print("lap n=1",T1,"=h/(2Ry); Compton ticks/lap",me*c**2/h*T1,"1/alpha^2",1/a**2)
T1H=T1*me/mu; print("lap with reduced mass",T1H)
print("Lya E (R_inf) vs (R_H)",0.75*Ry,0.75*RyH, "f_H",0.75*RyH*e/h)
for nm,tau,n in [("2p",1.5961e-9,2),("3p",5.27e-9,3),("2s Klarsfeld 8.2283/s",1/8.2283,2),("2s script",0.1222,2)]:
  T=T1*n**3; print(nm,"tau",tau,"pop horizon laps",tau/T,"amp horizon laps",2*tau/T,"gamma/lap",math.exp(-T/tau/2))
nuSr=429.228004229873e12
for tau in (150,118):
  print("Sr tau",tau,"Q",2*math.pi*nuSr*tau)
print("Sr eV",h*nuSr/e)
nuTh=2020407384335e3; print("Th Q 630s",2*math.pi*nuTh*630, "eV",h*nuTh/e)
print("g/c2",9.80665/c**2, "Boulder g 9.796",9.796/c**2)
print("ZB r",hb/(2*me*c),"omega",2*me*c**2/hb,"reduced Compton",hb/me/c)
fL=0.75*RyH*e/h; lf=1.8e-44
print("BH: years per Lya cycle",1/(fL*lf)/3.15576e7,"redshifted wavelength m",c/fL/lf,"Hubble radius ~4.4e26")
print("4GM/c^3 10Msun s",4*6.674e-11*10*1.989e30/c**3)
print("b/m neutron",1e-33/0.93957, "Allmendinger 8.4e-34/m_n",8.4e-34/0.93957)
print("boost suppression v_CMB/c",369.8e3/c)
