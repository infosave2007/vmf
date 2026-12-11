import numpy as np
from scipy.integrate import solve_ivp
H0=67.4/977.8  # 1/Gyr
def run(Om,Ok,w0,wa):
    Ode=1-Om-Ok
    def H2(a): return Om/a**3+Ok/a**2+Ode*a**(-3*(1+w0+wa))*np.exp(-3*wa*(1-a))
    # integrate t(a) until H2<=0
    a=np.geomspace(1,1e6,200001); h2=H2(a)
    neg=np.where(h2<=0)[0]
    if len(neg)==0: return None
    at=a[neg[0]]; aa=a[:neg[0]]
    t=np.trapezoid(1/(aa*H0*np.sqrt(H2(aa))),aa)
    return at,t
for case in [(0.31,0.0023,-0.752,-0.86),(0.31,0.0,-0.752,-0.86),(0.31,-0.002,-0.752,-0.86),(0.31,-0.002,-1,0)]:
    print(case,run(*case))
