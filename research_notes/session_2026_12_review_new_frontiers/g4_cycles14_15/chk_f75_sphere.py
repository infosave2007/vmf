"""F75: sphere control uses w_z=1/3 (longitudinal) although spin-wind drives only transverse precession."""
import sys; sys.path.insert(0,'/home/user/vmf/verification'); sys.dont_write_bytecode=True
import nvg_frontier75_haloscope_halbach_tmatrix_sidereal_audit as f
for w in [(1/3,1/3,1/3),(0.5,0.5,0.0),(0.279,0.721,0.0)]:
    r=f._sidereal_wind_profile(*w,"horizontal_slab_y_East"); print(w, round(r["sidereal_contrast_frac"],4), round(r["P_mean_rel"],4))
import json
d=json.load(open('/home/user/vmf/verification/nvg_frontier75_haloscope_halbach_tmatrix_sidereal_audit_results.json'))
pb=d['part_b_tmatrix_mc_tolerances']
print('open67 base', pb['arch1_open_67slab_bragg_PolyYIG']['baseline'], pb['arch1_open_67slab_bragg_PolyYIG']['optimal_gap_mm'])
for r in pb['arch1_open_67slab_bragg_PolyYIG']['mc_rows']: print(r)
print('cell', pb['arch3_slotted_67cell_combiner_PolyYIG']['baseline'], pb['arch3_slotted_67cell_combiner_PolyYIG']['max_sigma_d_mm_90pct_retention'])
for r in pb['arch3_slotted_67cell_combiner_PolyYIG']['mc_rows']: print(r)
