#!/usr/bin/env python3
"""v1: arithmetic of the quoted numbers, own script (mpmath, 50 digits)."""
import json
import mpmath as mp
mp.mp.dps = 50
o = {}
dN = mp.mpf('73.4161')
o['exp(-3*73.4161)'] = mp.nstr(mp.exp(-3*dN), 6)
o['exp(73.4)'] = mp.nstr(mp.exp(mp.mpf('73.4')), 5); o['exp(73.4161)'] = mp.nstr(mp.exp(dN), 5)
r1 = mp.mpf('4.93e-12')/mp.mpf('2.03e-15'); r2 = mp.mpf('4.93e-8')/mp.mpf('2.16e-11')
o['lattice ratios'] = [mp.nstr(r1, 6), mp.nstr(r2, 6)]
o['ratio of final values (1e4 expected if linear)'] = mp.nstr(mp.mpf('2.16e-11')/mp.mpf('2.03e-15'), 6)
o['e-folds per cycle from ratio 1 (a^-2): 7 and 8 cycles'] = [mp.nstr(mp.log(r1)/2/7, 4), mp.nstr(mp.log(r1)/2/8, 4)]
o['e-folds per cycle from ratio 1 (a^-4): 7 and 8 cycles'] = [mp.nstr(mp.log(r1)/4/7, 4), mp.nstr(mp.log(r1)/4/8, 4)]
o['decline of rho_grad per cycle (8 cycles)'] = mp.nstr(r1**(mp.mpf(1)/8), 5)
o['8 x 73.4161 e-folds'] = mp.nstr(8*dN, 7)
o['log10 of a^-2 after 8 x 73.4161'] = mp.nstr(-2*8*dN/mp.log(10), 6)
o['log10 of a^-2 after 1 x 73.4161'] = mp.nstr(-2*dN/mp.log(10), 6)
o['smallest positive double (denormal) log10'] = -323.3
o['4.93e-12 decoded'] = {'k^2 A^2/2 with L=20, A=1e-5': mp.nstr((2*mp.pi/20)**2*mp.mpf('1e-10')/2, 5),
                         'k^2 A^2/4 with L=10 sqrt2': mp.nstr((2*mp.pi/(10*mp.sqrt(2)))**2*mp.mpf('1e-10')/4, 5),
                         'k^2 A^2/4 with L=20': mp.nstr((2*mp.pi/20)**2*mp.mpf('1e-10')/4, 5)}
x = mp.mpf('1e-4')
o['LQC at x=1e-4: G_F = 1-x, G_R = 1-2x'] = [mp.nstr(1 - x, 15), mp.nstr(1 - 2*x, 15)]
o['law 1 - x^n at 1e-4, printed %.12f'] = {str(n): '%.12f' % float(1 - x**n) for n in (1, 2, 3, 4)}
o['G_R = 1 - (n+1) x^n printed %.12f'] = {str(n): '%.12f' % float(1 - (n + 1)*x**n) for n in (1, 2, 3, 4)}
o['x needed for 12 digits in LQC (1 - x rounds to 1.000000000000)'] = 'x < 5e-13'
o['contrast needed if 1e-4 is rho in units where rho_c = 1e-4/5e-13'] = mp.nstr(mp.mpf('1e-4')/mp.mpf('5e-13'), 3)
json.dump(o, open(__file__.replace('.py', '.json'), 'w'), indent=1); print(json.dumps(o, indent=1))
