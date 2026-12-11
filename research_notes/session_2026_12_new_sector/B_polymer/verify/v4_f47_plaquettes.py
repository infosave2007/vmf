"""V4: area-gap residuals of Frontier-47 db,dc using the analytic AOS solution (verifier)."""
import math, json
from scipy.optimize import brentq
def analyze(M, db, dc_builder):
    inv = dc_builder/(4*M)           # delta_c * sc(0), L_o-invariant
    u0 = (1-math.sqrt(1-inv**2))/inv  # 2u/(1+u^2)=inv, small root
    m = M/math.sqrt(1+u0**2); dc = 8*m*u0
    TT = -0.5*math.log(8*m/dc)
    pc = lambda T: 4*m*m*(math.exp(2*T)+dc*dc/(64*m*m)*math.exp(-2*T))
    bo = math.sqrt(1+db*db)
    bT = math.acos(bo*math.tanh((bo*TT+2*math.atanh(1/bo))/2))/db
    sb = math.sin(db*bT)/db
    pbT = 2*sb*(1/dc)*pc(TT)/(sb*sb+1)
    return 4*math.pi*db*db*pc(TT), 2*math.pi*db*dc*pbT
out=[]
for M in (1.0,2.0,5.0,10.0,100.0):
    db=(1/(2*M))**(1/3); dcb=1/(2*M)**(1/3)
    out.append([M]+list(analyze(M,db,dcb)))
print(json.dumps(out,indent=1)); json.dump(out,open('v4_results.json','w'))
