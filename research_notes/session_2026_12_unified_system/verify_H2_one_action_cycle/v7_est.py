import math
# entropy conservation: photons+3.044 nu after e+e- annihilation; rho_x/rho_r at g*=106.75 (g_s=g)
gs0=2+7/8*2*3*4/11; fac=(106.75/gs0)**(4/3)/ (106.75/2)      # rho_x/rho_gamma today = ratio*...
rg=lambda r: r*106.75/2*(gs0/106.75)**(4/3)
print("N_eff per ratio", rg(1.)/(7/8*(4/11)**(4/3)))
hb=lambda E:(E/2.435e18)**4
for n,E,m,V,al in (("A 2.2e16",2.2e16,7.336e-11,6.011e-111,1e-6),("A joint",5.777e15,7.336e-11,6.011e-111*(2.2e16/5.777e15)**4,1e-6),("B joint",2.474e15,2.714e-11,6.011e-111*(2.2e16/2.474e15)**4,1e-6)):
    unit=E*E/2.435e18; print(n,"m GeV",m*unit,"Gamma GeV",m*al*unit,"loop/V_DE",hb(E)*m**4/64/math.pi**2/V)
