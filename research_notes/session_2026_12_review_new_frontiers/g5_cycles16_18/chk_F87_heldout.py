"""Held-out test of the F20/F87 cross-section model (calibrated only on 48Ca+249Cf->294Og 3n = 500 fb)
against measured reactions. Measured values (approx., peak):
 48Ca+244Pu: 3n ~1.7 pb, 4n ~5 pb (Oganessian et al. 2004/2022)
 48Ca+248Cm: 4n ~3.3 pb, 3n ~1 pb (Oganessian 2004)
 50Ti+244Pu -> 290Lv (4n): 0.44 (+0.58 -0.28) pb (Gates et al., PRL 133, 172502 (2024))"""
import sys, io, contextlib
sys.path.insert(0, sys.argv[1])
import nvg_frontier20_z120_synthesis_cross_sections as f20
og = f20._reaction_excitation_curve("48Ca",20,48,"249Cf",98,249,p_cn_norm=1.0,use_shell_bf=True)
cal = 500.0/og["peak_sigma_3n_fb"]
print("p_cn_cal =", cal)
for pr,z1,a1,tg,z2,a2 in [("48Ca",20,48,"249Cf",98,249),("48Ca",20,48,"244Pu",94,244),("48Ca",20,48,"248Cm",96,248),("50Ti",22,50,"244Pu",94,244),("50Ti",22,50,"249Cf",98,249),("54Cr",24,54,"248Cm",96,248)]:
    r = f20._reaction_excitation_curve(pr,z1,a1,tg,z2,a2,p_cn_norm=cal,use_shell_bf=True)
    print(f"{pr}+{tg}: " + ", ".join(f"{k}={r[k]:.3g}" for k in r if k.startswith("peak_sigma")))
