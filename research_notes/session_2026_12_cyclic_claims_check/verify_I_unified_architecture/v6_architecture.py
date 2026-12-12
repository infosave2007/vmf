# Verifier, Q7: is a "universal" 2.2 km core scale compatible with a cosmology whose curvature reaches the GUT scale? Own numbers.
import json, math
hbarc_GeV_m = 1.973269804e-16
MPl = 2.435e18
l = 2201.673
E = 3.2015e16                      # unrounded value implied by the quoted 7.35e66 and 3.57e-67
out = {}
H_core = hbarc_GeV_m / l           # c/l in GeV: de Sitter rate of the Hayward core, and H of FLRW at rho = rho_c^NVG
H_bounce = E**2 / (math.sqrt(12) * MPl)
out['c_over_l_GeV'] = H_core
out['check: sqrt(rho_c^NVG/3)/M_Pl_GeV'] = math.sqrt(1.05 * 0.859**4 / 4 / 3) / MPl
out['H_max_GUT_cuscuton_GeV'] = H_bounce
out['H_max_GUT / (c/l)'] = H_bounce / H_core
out['curvature ratio (H^2)'] = (H_bounce / H_core)**2
# temperature at which the FLRW curvature equals the core curvature 1/l^2 (rho = rho_c^NVG), g = 61.75
out['T_where_H = c/l (GeV)'] = (30 * 1.05 * 0.859**4 / 4 / (math.pi**2 * 61.75))**0.25
out['reading'] = ('The Hayward core is de Sitter with rate c/l; flat FLRW has the same curvature at rho = rho_c^NVG (T about 0.29 GeV). '
                  'In Blocks 1/2 the universe passes through curvature 1.8e66 times larger (H 1.4e33 times larger) with unmodified GR plus cuscuton. '
                  'So l cannot be a universal limiting curvature of the same gravity. It can only be a property of the source (matter model) or pure metric phenomenology.')
verd = {
 'Q1': ['PARTLY_TRUE', 'PARTLY_TRUE'], 'Q2': ['PARTLY_TRUE', 'PARTLY_TRUE'], 'Q3': ['FALSE', 'FALSE'], 'Q4': ['PARTLY_TRUE', 'PARTLY_TRUE'],
 'Q5': ['NOT_CHECKABLE', 'NOT_CHECKABLE'], 'Q6': ['PARTLY_TRUE', 'PARTLY_TRUE'], 'Q7': ['PARTLY_TRUE', 'PARTLY_TRUE'], 'Q8': ['NOT_CHECKABLE', 'NOT_CHECKABLE']}
out['verdicts [checker, verifier]'] = verd
out['overall'] = 'CONFIRMED_WITH_CAVEAT'
json.dump(out, open('v6_architecture.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
