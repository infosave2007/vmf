"""Independent checks for block 4: Polder mu_eff at FMR, 1D emission of a uniformly driven slab (closed form),
LLG trace identity (2x2 complex linear solve), sphere sidereal control, stack length, DP fringe spacing, seismic limit."""
import numpy as np, cmath, math, json
out={}
g=1.76085963023e11; mu0=4e-7*math.pi; c=299792458.0
f=12.8153e9; w=2*math.pi*f; B0=w/g
def polder(muMs,dH_T,eps,label):
    # tangential slab: Kittel w^2=g^2 B(B+muMs)
    B=0.5*(-muMs+math.sqrt(muMs**2+4*B0**2))
    alpha=g*dH_T/(2*w)
    w0=g*B+1j*alpha*w    # e^{-i w t} convention: w0 -> w0 - i alpha w gives decaying; use e^{+iwt}: w0 + i alpha w
    wm=g*muMs
    chi=w0*wm/(w0**2-w**2); kap=w*wm/(w0**2-w**2)
    mu=1+chi; mueff=(mu*mu-kap*kap)/mu
    n=cmath.sqrt(eps*mueff)
    if n.imag>0: n=n.conjugate()  # choose decaying branch for e^{+iwt}: n = n' - i n''
    k0=w/c; depth=1/(k0*abs(n.imag)); dB=20*math.log10(math.e)*1.5e-3/depth
    eddy=lambda rho: math.sqrt(2*rho/(w*mu0))
    r=dict(B_ext_T=B,alpha=alpha,mu_eff=[mueff.real,mueff.imag],n=[n.real,n.imag],field_depth_mm=depth*1e3,dB_per_1p5mm=dB,lambda_medium_mm=2*math.pi/(k0*n.real)*1e3)
    # analytic leading order: Im mu_eff = wm (w0+wm) / (alpha w (2 w0+wm))
    r['Im_mueff_analytic']=muMs*(B+muMs)/((dH_T/2)*(2*B+muMs))
    # 1D emission of uniformly driven slab: T/a = i Zr tan(th) (s/mueff)/(1 - i Zr tan th), s=(mueff-1) a
    Zr=cmath.sqrt(mueff/eps)
    if Zr.real<0: Zr=-Zr
    k=k0*n
    res={}
    for d in (0.02e-3,0.05e-3,0.1e-3,0.2e-3,0.5e-3,1.5e-3,5e-3):
        th=k*d/2; t=cmath.tan(th)
        # e^{+iwt}: outgoing e^{-ik0 z}; boundary gives T = -i Zr tan(th) A cos..., sign-independent magnitude
        T1=(1j*Zr*t)/(1-1j*Zr*t)*(mueff-1)/mueff; T2=(-1j*Zr*t)/(1+1j*Zr*t)*(mueff-1)/mueff
        T=T1 if abs(T1)<abs(T2) or True else T2
        # pick the physically passive branch: |T| must stay finite and saturate; evaluate both
        Prad1=376.730313668*abs(T1)**2; Prad2=376.730313668*abs(T2)**2   # both faces, per |a|^2 (a in A/m), per m^2
        Pmax=w*mu0*abs(mueff.imag)*d/8                                   # matched-load max from volume, per |a|^2, per m^2
        res[f'{d*1e3:g}mm']=dict(absT_branch1=abs(T1),absT_branch2=abs(T2),Prad_over_Pmax_b1=Prad1/Pmax,Prad_over_Pmax_b2=Prad2/Pmax)
    r['emission_1D']=res
    r['eddy_depth_m_rho1e10']=eddy(1e10); r['eddy_depth_m_rho1e6']=eddy(1e6)
    out['polder_'+label]=r
polder(0.245,20e-4,15.0,'polyYIG'); polder(0.450,40e-4,13.0,'LiZn')
# ---- 4.5 LLG trace identity: solve linearised LLG (e^{iwt}) for ellipsoid with demag (Nx,Ny,Nz), bias z
def chi_llg(B,muMs,dH_T,N,wdrive=None):
    Nx,Ny,Nz=N; Hx=B+(Nx-Nz)*muMs; Hy=B+(Ny-Nz)*muMs
    wr=g*math.sqrt(Hx*Hy); ww=wr if wdrive is None else wdrive
    alpha=g*dH_T/(2*ww)
    # i w mx = -g(Hy my - muMs hy) - i w alpha my ; i w my = g(Hx mx - muMs hx) + i w alpha mx
    A=np.array([[1j*ww, g*Hy+1j*ww*alpha],[-(g*Hx+1j*ww*alpha),1j*ww]])
    chi=np.linalg.solve(A,np.array([[0,g*muMs],[-g*muMs,0]],dtype=complex))
    return chi,wr,Hx,Hy
tr={}
for name,muMs,dH in (('YIG',0.245,20e-4),('LiZn',0.450,40e-4)):
    for geo,N in (('sphere',(1/3,1/3,1/3)),('tangential_slab',(1,0,0)),('normal_slab',(0,0,1)),('ellipsoid',(0.5,0.3,0.2))):
        # choose B so that resonance is at w
        Nx,Ny,Nz=N; dx=(Nx-Nz)*muMs; dy=(Ny-Nz)*muMs; s=dx+dy; p=dx*dy-B0**2; B=0.5*(-s+math.sqrt(s*s-4*p))
        chi,wr,Hx,Hy=chi_llg(B,muMs,dH,N)
        sxx=-chi[0,0].imag; syy=-chi[1,1].imag; tgt=2*muMs/dH
        tr[f'{name}_{geo}']=dict(B=B,f_res_GHz=wr/2/math.pi/1e9,chi_xx=sxx,chi_yy=syy,sum=sxx+syy,target=tgt,rel_dev=(sxx+syy)/tgt-1,share_y=syy/(sxx+syy),gain_y_vs_sphere=syy/(tgt/2)-1)
out['trace_identity']=tr
# ---- 4.3a sphere control
def contrast(wx,wy,wz,lat=45.0):
    al=math.radians(318); de=math.radians(48); ph=math.radians(lat); P=[]
    for t in np.linspace(0,2*math.pi,2400,endpoint=False):
        H=t-al; uE=-math.cos(de)*math.sin(H); uN=math.sin(de)*math.cos(ph)-math.cos(de)*math.sin(ph)*math.cos(H); uZ=math.sin(de)*math.sin(ph)+math.cos(de)*math.cos(ph)*math.cos(H)
        P.append(wx*uZ**2+wy*uE**2+wz*uN**2)
    P=np.array(P); return dict(contrast=float((P.max()-P.min())/(P.max()+P.min())),Pmin=float(P.min()),Pmax=float(P.max()),mean=float(P.mean()))
out['sidereal']={'sphere_1/3':contrast(1/3,1/3,1/3),'sphere_magnetised_1/2_1/2_0':contrast(.5,.5,0),'YIG_slab':contrast(.371,.629,0),'LiZn_slab':contrast(.279,.721,0)}
# ---- 4.3b stack length
out['stack_mm']={'67x1.5+66x13.595':67*1.5+66*13.595,'67 gaps':67*1.5+67*13.595,'zero_gap':67*1.5}
# ---- 4.7 DP fringes
h=6.62607015e-34; hbar=h/2/math.pi; G=6.6743e-11
R=1e-6; rho=8570; m=4/3*math.pi*R**3*rho; d=1e-6; t=0.1
out['dp']=dict(m_kg=m,fringe_m=h*t/(m*d),t_for_1um_s=1e-6*m*d/h,t_for_1um_yr=1e-6*m*d/h/3.15576e7)
# DP rate for homogeneous sphere, separation d<2R: E_G = (G m^2/R)(6/5 - ... ) use exact overlap formula U(d) for uniform spheres, lam=d/(2R)
lam=d/(2*R); # interaction energy of two uniform spheres at separation d<2R: U = -(G m^2/R)(6/5 - 2 lam^2 + 3/2 lam^3 - 1/5 lam^5)
EG=G*m*m/R*(2*lam**2-1.5*lam**3+0.2*lam**5)
out['dp'].update(E_G_J=EG,Gamma_EG_over_hbar_Hz=EG/hbar,tau_ms=1e3*hbar/EG,Gamma_2EG=2*EG/hbar)
# ---- 4.8 seismic
out['seismic']=dict(limit=hbar/(m*d*t**1.5),ref_displacement_m=hbar/(m*d))
json.dump(out,open('v4_haloscope_dp.json','w'),indent=1); print(json.dumps(out,indent=1))
