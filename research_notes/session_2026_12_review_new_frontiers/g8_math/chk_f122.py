"""Reviewer check F122: monotonicity of Delta_f(ell), noise MC over seeds, mass-uncertainty propagation."""
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/vmf/research_notes/session_2026_12_review_new_frontiers/g8_math/run")
import numpy as np
import nvg_frontier122_math_inverse_spectral_echo_reconstruction_audit as f
M,a=4.80,0.88
ells=np.linspace(1.9,3.0,1101)
df=np.array([f._kerr_hayward_echo_comb_hz(M,a,e) for e in ells])
pos=df>0
d=np.diff(df[pos]); print("ell range with comb:",ells[pos][0],ells[pos][-1]," monotone increasing:",bool(np.all(d>0))," #non-increasing steps:",int(np.sum(d<=0)))
i0=np.argmin(abs(ells-f.ELL_TRUE_KM)); 
e1,e2=f.ELL_TRUE_KM*0.99,f.ELL_TRUE_KM*1.01
s=(np.log(f._kerr_hayward_echo_comb_hz(M,a,e2))-np.log(f._kerr_hayward_echo_comb_hz(M,a,e1)))/(np.log(e2)-np.log(e1))
print("df_true",f._kerr_hayward_echo_comb_hz(M,a,f.ELL_TRUE_KM)," dln(df)/dln(ell) =",s)
# Noise MC
for sig in (0.01,0.05):
    errs=[]
    for seed in range(200):
        rng=np.random.default_rng(seed); fc=np.arange(1,9)*f._kerr_hayward_echo_comb_hz(M,a,f.ELL_TRUE_KM)
        try: errs.append(f._inverse_reconstruct_ell(fc*(1+rng.normal(0,sig,8)),M,a)["rel_error_pct"])
        except Exception as ex: errs.append(np.nan)
    errs=np.array(errs); print(f"noise {sig*100:.0f}%: median err {np.nanmedian(errs):.4f}%  68%-ile {np.nanpercentile(errs,68):.4f}%  95%-ile {np.nanpercentile(errs,95):.4f}%  failures {np.isnan(errs).sum()}")
# mass mis-specification: true M=4.8, analyst assumes M*(1+dm)
fc=np.arange(1,9)*f._kerr_hayward_echo_comb_hz(M,a,f.ELL_TRUE_KM)
for dm in (0.01,0.05,0.10):
    for sgn in (+1,-1):
        try: r=f._inverse_reconstruct_ell(fc,M*(1+sgn*dm),a); print(f"assumed M off by {sgn*dm*100:+.0f}%: ell_rec={r['ell_reconstructed_km']:.4f} err={r['rel_error_pct']:.3f}%")
        except Exception as ex: print(f"assumed M off by {sgn*dm*100:+.0f}%: inversion fails ({type(ex).__name__})")
for da in (0.02,-0.02):
    try: r=f._inverse_reconstruct_ell(fc,M,a+da); print(f"assumed a off by {da:+.2f}: ell_rec={r['ell_reconstructed_km']:.4f} err={r['rel_error_pct']:.3f}%")
    except Exception as ex: print(f"assumed a off by {da:+.2f}: inversion fails ({type(ex).__name__})")
