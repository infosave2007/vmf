"""V3 (verifier): AOS interior from the ANALYTIC AOS solution (gamma absorbed, L_o=1, ell=1),
not ODE integration. Hamilton eqs verified by finite differences. Conditions:
 (i) 4 pi db^2 pc(T_T) = 1, (ii) 2 pi db dc |pb(T_T)| = 1. Kretschmann from a sympy-derived
curvature of ds^2=-N^2 dT^2 + A^2 dx^2 + R^2 dOmega^2 with N = sqrt(pc)/sb (AOS lapse)."""
import sympy as sp, numpy as np, math, json
from scipy.optimize import fsolve
ELL_KM=2.201672755768569; MS=1.476625038050125/ELL_KM
T,m,db,dc=sp.symbols('T m db dc',real=True)
bo=sp.sqrt(1+db**2)
b=sp.acos(bo*sp.tanh((bo*T+2*sp.atanh(1/bo))/2))/db
c=2/dc*sp.atan(dc/(8*m)*sp.exp(-2*T))
pc=4*m**2*(sp.exp(2*T)+dc**2/(64*m**2)*sp.exp(-2*T))
sb=sp.sin(db*b)/db; sc=sp.sin(dc*c)/dc
pb=-2*sb*sc*pc/(sb**2+1)
N=sp.sqrt(pc)/sb
# Hamiltonian (N=1 form) and Hamilton eqs check
B,PB,C,PC=sp.symbols('B PB C PC')
SB=sp.sin(db*B)/db; SC=sp.sin(dc*C)/dc
H=-sp.Rational(1,2)*((SB**2+1)*PB/sp.sqrt(PC)+2*SB*SC*sp.sqrt(PC))
eqs={'b':sp.diff(H,PB),'pb':-sp.diff(H,B),'c':2*sp.diff(H,PC),'pc':-2*sp.diff(H,C)}
sub={B:b,PB:pb,C:c,PC:pc}
fun={'b':b,'pb':pb,'c':c,'pc':pc}
chk={}
vals={m:3.0,db:0.3,dc:0.2}
for k in eqs:
    lhs=sp.lambdify(T,sp.diff(fun[k],T).subs(vals)); rhs=sp.lambdify(T,(N*eqs[k].subs(sub)).subs(vals))
    Ts=np.linspace(-3.5,-0.2,7)
    chk[k]=float(max(abs(lhs(t)-rhs(t))/(abs(lhs(t))+1e-12) for t in Ts))
# Kretschmann for generic diag metric
t_,x_,th,ph=sp.symbols('t x th ph')
Nf,Af,Rf=[sp.Function(n)(t_) for n in ('N','A','R')]
g=sp.diag(-Nf**2,Af**2,Rf**2,Rf**2*sp.sin(th)**2)
X=[t_,x_,th,ph]; gi=g.inv()
Gam=[[[sum(gi[a,d]*(sp.diff(g[d,b_],X[c_])+sp.diff(g[d,c_],X[b_])-sp.diff(g[b_,c_],X[d]))/2 for d in range(4)) for c_ in range(4)] for b_ in range(4)] for a in range(4)]
def Riem(a,b_,c_,d):
    e=sp.diff(Gam[a][b_][d],X[c_])-sp.diff(Gam[a][b_][c_],X[d])
    e+=sum(Gam[a][c_][k]*Gam[k][b_][d]-Gam[a][d][k]*Gam[k][b_][c_] for k in range(4))
    return e
Rm={}
for a in range(4):
  for b_ in range(4):
    for c_ in range(4):
      for d in range(4):
        if c_<d: Rm[(a,b_,c_,d)]=sp.simplify(Riem(a,b_,c_,d))
gd=[g[i,i] for i in range(4)]; gu=[gi[i,i] for i in range(4)]
Kexpr=0
for (a,b_,c_,d),v in Rm.items():
    if v==0: continue
    # R_abcd R^abcd = sum R^a_bcd R^a_bcd * g_aa g^bb g^cc g^dd ; factor 2 for c<d
    Kexpr+=2*v**2*gd[a]*gu[b_]*gu[c_]*gu[d]
Kexpr=sp.simplify(Kexpr)
# substitute
A_=sp.sqrt(pb**2/pc); R_=sp.sqrt(pc)
reps={}
Ksub=Kexpr
for F,ex in ((Nf,N),(Af,A_),(Rf,R_)):
    for k in (2,1):
        Ksub=Ksub.subs(sp.Derivative(F,(t_,k)),sp.diff(ex,T,k))
    Ksub=Ksub.subs(F,ex)
Kfun=sp.lambdify((T,m,db,dc),Ksub,'mpmath')
f_pc=sp.lambdify((T,m,db,dc),pc); f_pb=sp.lambdify((T,m,db,dc),pb)
def TT(mv,dcv): return -0.5*math.log(8*mv/dcv)
def TWH(dbv):
    bov=math.sqrt(1+dbv**2); return -4*math.atanh(1/bov)/bov
def solve(Mbh,guess):
    def F(p):
        mv,dbv,dcv=np.exp(p)
        tT=TT(mv,dcv)
        return [math.log(math.sqrt(f_pc(0,mv,dbv,dcv))/2/Mbh),
                math.log(4*math.pi*dbv**2*f_pc(tT,mv,dbv,dcv)),
                math.log(2*math.pi*dbv*dcv*abs(f_pb(tT,mv,dbv,dcv)))]
    s,info,ier,msg=fsolve(F,np.log(guess),full_output=True,xtol=1e-14)
    return np.exp(s),max(abs(np.array(F(s))))
import mpmath as mp
rows=[]
for Mbh in [0.6707,1.0,2.0,10.0,100.0,1000.0,1e4]:
    g0=[Mbh,(1/(math.sqrt(2*math.pi)*Mbh))**(1/3),(1/(4*math.pi**2*Mbh))**(1/3)]
    best=None
    for fac in [1,0.7,1.4,0.5,2]:
        try:
            s,res=solve(Mbh,[g0[0],g0[1]*fac,g0[2]*fac])
        except Exception: continue
        if res<1e-10 and (best is None): best=(s,res)
    if best is None: rows.append({"M":Mbh,"solved":False}); continue
    (mv,dbv,dcv),res=best
    tT=TT(mv,dcv); tW=TWH(dbv)
    Ts=np.linspace(tW*0.995,-0.01,4001)
    Ks=[float(mp.re(Kfun(t,mv,dbv,dcv))) for t in Ts[::8]]
    KT=float(mp.re(Kfun(tT,mv,dbv,dcv)))
    MWH=math.sqrt(f_pc(tW,mv,dbv,dcv))/2
    u0=dcv/(8*mv); inv=2*u0/(1+u0**2)
    rows.append({"M_ell":Mbh,"M_Msun":Mbh/MS,"res":res,"m":mv,"db":dbv,"dc_sc0_invariant":inv,
      "builder_equiv_dc":inv*4*Mbh,"eps":math.sqrt(1+dbv**2)-1,"R_T":math.sqrt(f_pc(tT,mv,dbv,dcv)),
      "R_T_over_M13":math.sqrt(f_pc(tT,mv,dbv,dcv))/Mbh**(1/3),"K_T":KT,"K_max_scan":max(Ks),"MWH_over_M":MWH/Mbh})
out={"hamilton_eq_check_rel":chk,"rows":rows}
print(json.dumps(out,indent=1)); json.dump(out,open('v3_results.json','w'),indent=1)
