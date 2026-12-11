# Is Hayward H3 special? Compare generic algebraic soft-clipper x/(1+|x|^n)^(1/n) for n=2..8 (same THD protocol as F46 study 1B)
import numpy as np, math
N=4096;k0=85;s=np.sin(2*math.pi*k0*np.arange(N)/N)
def thd(y):
    sp=np.abs(np.fft.rfft(y));return 100*math.sqrt(np.sum(sp[2*k0::k0]**2))/sp[k0]
for a in (0.35,0.5,0.7):
    x=a*s
    print(a,{n:round(thd(x/(1+np.abs(x)**n)**(1/n)),4) for n in (1,2,3,4,6,8)}, 'tanh',round(thd(np.tanh(x)),4))
