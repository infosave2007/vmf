"""Verifier 5.4: own evaluation of f107 phi alignment formula (lines 71-106) and solve for c_flu hitting STAR mean."""
import json, math
from scipy.optimize import brentq
W0=859.0; g_omega=12.207573350244255; ms=486.0; g=g_omega/2.2
def thermo(rs):
    mu=1308.0/(1+0.273*rs); T=max(135.0,min(165.0,165.0-25.0*(mu/500.0)**1.5)); nb=0.08+1.85*(7.7/max(rs,2.4))**0.88
    return T,nb
def mean_phi(c):
    v=[]
    for rs in (11.5,19.6,27.0,39.0,62.4):
        T,nb=thermo(rs)
        d=min(4*g*g/(15*ms*ms*T*T)*c*W0**4*nb**0.72*(150.0/T)**2,0.08)
        v.append(1/3+d)
    return sum(v)/len(v)
import re
src=open("/home/user/vmf/verification/nvg_frontier107_star_phi_spin_alignment_hepdata_bell_audit.py").read()
consts={k:float(v) for k,v in re.findall(r"^(STAR_\w+|UNPOL_BASELINE)\s*=\s*([0-9.eE+\-/ ]+?)\s*(?:#.*)?$",src,re.M) if re.fullmatch(r"[0-9.eE+\-]+",v)}
print(consts)
tgt=consts.get("STAR_PHI_AVG_RHO00",0.3512); err=consts.get("STAR_PHI_AVG_ERR")
out=dict(consts=consts, mean_at_3p20e5=mean_phi(3.20e-5), mean_at_2p9e3_comment_value=mean_phi(2.9e-3),
         c_flu_exact=brentq(lambda c:mean_phi(c)-tgt,1e-6,1e-4),
         mean_c2e5=mean_phi(2e-5), mean_c5e5=mean_phi(5e-5), mean_c0=mean_phi(0.0),
         opens_data_file=bool(re.search(r"hepdata.*\.json|read_text|open\(",src.split("def main")[1].split("payload")[0])))
if err: out["z_at_3p20e5"]=(out["mean_at_3p20e5"]-tgt)/err; out["z_null"]=(1/3-tgt)/err
json.dump(out,open("v54_spin.json","w"),indent=1); print(out)
