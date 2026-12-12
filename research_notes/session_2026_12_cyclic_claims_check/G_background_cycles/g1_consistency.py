#!/usr/bin/env python3
"""X1: internal consistency of the quoted numbers. Pure arithmetic, 60 digits."""
import json
import mpmath as mp
mp.mp.dps = 60
out = {}
dN = mp.mpf('73.4161')
g = mp.e**(-3*dN)
out['gamma'] = {'quoted': '2.23e-96', 'exp(-3*73.4161)': mp.nstr(g, 8),
                'range from rounding of dN (73.41605..73.41615)': [mp.nstr(mp.e**(-3*(dN+mp.mpf('5e-5'))), 6), mp.nstr(mp.e**(-3*(dN-mp.mpf('5e-5'))), 6)],
                'log10': mp.nstr(mp.log10(g), 8)}
out['growth'] = {'quoted': '7e31', 'exp(73.4)': mp.nstr(mp.e**mp.mpf('73.4'), 6), 'exp(73.4161)': mp.nstr(mp.e**dN, 6)}
# lattice numbers
lat = {}
for A, r0, r1, ncyc in (('1e-5', '4.93e-12', '2.03e-15', 8), ('1e-3', '4.93e-8', '2.16e-11', None)):
    ratio = mp.mpf(r0)/mp.mpf(r1)
    lat[A] = {'ratio': mp.nstr(ratio, 6), 'ln(ratio)': mp.nstr(mp.log(ratio), 6),
              'total net e-folds if rho_grad ~ a^-2 (frozen mode)': mp.nstr(mp.log(ratio)/2, 5),
              'total net e-folds if rho_grad ~ a^-4 (oscillating mode)': mp.nstr(mp.log(ratio)/4, 5),
              'per cycle for 7 and 8 cycles (a^-2)': [mp.nstr(mp.log(ratio)/2/7, 4), mp.nstr(mp.log(ratio)/2/8, 4)],
              'per cycle for 7 and 8 cycles (a^-4)': [mp.nstr(mp.log(ratio)/4/7, 4), mp.nstr(mp.log(ratio)/4/8, 4)]}
lat['initial ratio 4.93e-8/4.93e-12'] = mp.nstr(mp.mpf('4.93e-8')/mp.mpf('4.93e-12'), 6) + ' = (1e-3/1e-5)^2: quadratic in amplitude, consistent'
lat['final ratio 2.16e-11/2.03e-15'] = mp.nstr(mp.mpf('2.16e-11')/mp.mpf('2.03e-15'), 6) + ' (1e4 expected in the linear regime on the same background and the same number of cycles; deviation 6.4 percent)'
k20 = 2*mp.pi/20
lat['initial value decoded'] = {'(2 pi/20)^2 * A^2 / 2 at A=1e-5': mp.nstr(k20**2*mp.mpf('1e-10')/2, 6),
                                '(2 pi/20)^2 * A^2 / 4 (spatial mean of a sine)': mp.nstr(k20**2*mp.mpf('1e-10')/4, 6),
                                'k needed if spatial mean k^2 A^2/4': mp.nstr(mp.sqrt(4*mp.mpf('4.93e-12')/mp.mpf('1e-10')), 6),
                                'note': '4.93e-12 = pi^2/200 * 1e-10 to 3 digits: a round box (L = 20 with rho_grad = k^2 A^2/2, or L = 10 sqrt 2 with the mean). Inferred, not given.'}
tot = 8*dN
lat['8 cycles of 73.4161 e-folds'] = {'total e-folds': mp.nstr(tot, 7), 'a^-2 factor': mp.nstr(mp.e**(-2*tot), 5), 'log10': mp.nstr(-2*tot/mp.log(10), 6),
                                      'a^-4 factor log10': mp.nstr(-4*tot/mp.log(10), 6),
                                      'double precision floor': 'exp(-2*587) = 1e-510 underflows IEEE double (min 5e-324): the quoted final value 2.03e-15 cannot come from a 73 e-fold cycle'}
lat['verdict'] = 'the lattice background had a net expansion of about 0.49 e-folds per cycle (a^-2 law, 8 cycles) or 0.24 (a^-4 law): not the 73 e-fold cycle'
out['lattice'] = lat
out['cycles'] = {'realistic cycle': 4, 'lattice': '7-8', 'note': 'different runs on different backgrounds; the summary does not say so'}
# effective coupling for the LQC law
def lqc(x):
    x = mp.mpf(x)
    return {'G_F = 3H^2/rho = 1 - x': mp.nstr(1 - x, 15), 'G_R = -2 Hdot/(rho+p) = 1 - 2x': mp.nstr(1 - 2*x, 15)}
out['G_eff_LQC'] = {'x = rho/rho_c = 1e-4': lqc('1e-4'), 'x = 1/4000 (dark energy if contrast = rho_c/rho_DE)': lqc(mp.mpf(1)/4000),
                    'x = 1e-6': lqc('1e-6'), 'x needed for 12 digits (1 - x rounds to 1.000000000000)': 'x < 5e-13',
                    'digits of agreement at 1e-4': 4}
gen = {}
for n in (1, 2, 3, 4, 5):
    x = mp.mpf('1e-4')
    gen[f'n={n}'] = {'1 - x^n': mp.nstr(1 - x**n, 18), 'printed with 12 decimals': mp.nstr(1 - x**n, 13, strip_zeros=False) if n < 4 else '%.12f' % float(1 - x**n),
                     'G_R = 1 - (n+1) x^n': mp.nstr(1 - (n+1)*x**n, 18)}
gen['smallest integer n with |1-G_F| < 5e-13 at x=1e-4'] = 4
gen['exponential screening example exp(-1/x) at x=1e-4'] = mp.nstr(mp.e**(-mp.mpf(10)**4), 5)
out['G_eff_generalised 3H^2 = rho (1 - (rho/rho_c)^n)'] = gen
out['alternative reading'] = ('If 1e-4 is not rho/rho_c in units of the bounce density but, for example, a density in units where rho_c is 1e8 or larger, the LQC law itself gives 12 digits. '
                              'With the quoted contrast 4000 between bounce and plateau the LQC law gives 1 - 2.5e-4 at the plateau. So either the law is not LQC or the number refers to another scale.')
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
