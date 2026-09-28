"""
Case definition for the DM / Z' luminosity pipeline.

Pure declaration only: variable assignments, no logic, no side effects.
The driver imports this, snapshots it into the case folder, and runs the stages.
Copy this file, edit the values, and you have a new case.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Case identity
# ---------------------------------------------------------------------------
case_name = "case3_vary_dm_heavy_mZ_hot_v3_rcut_fine"  # names the top-level results/<case_name>/ folder
model     = "hot"                    # "hot" | "cold"  -> selects the SN profile

# ---------------------------------------------------------------------------
# Masses  (mchi_list MUST be the same length as mphi_list; paired one-to-one)
# Physics note: resonant production needs mphi > 2*mchi, else that pair's
# production rate is zero (handled gracefully, no crash).
# ---------------------------------------------------------------------------
mchi_list = np.array([0.1,0.5,1.0,5.0,10.0,25.0,40.0,55.0,70.0,85.0,100.0,200.0,300.0,400.0,500.0,600.0,700.0]) #np.array([1.38653430e+01, 1.92247737e+01, 2.66558082e+01]) np.array([1.36598191e+02, 1.89398077e+02, 2.62606931e+02, 3.64113518e+02,5.04855883e+02, 7.00000000e+02]) 
print("mchi grid: ", mchi_list)
mphi_list = np.array([10e3,10e3,10e3,10e3,10e3,10e3,10e3,10e3,10e3,10e3,10e3,10e3,10e3,10e3,10e3,10e3,10e3])

# ---------------------------------------------------------------------------
# Coupling grid  (native numpy, computed in-file)
# ---------------------------------------------------------------------------
_low          = np.logspace(-3.5, np.log10(4e-1), 18)
coupling_grid = _low #np.unique(np.concatenate((_low, np.logspace(-3.5, 0, 9))))
print('coupling grid: ', coupling_grid)
g0            = 1e-6                  # reference coupling the scattering rate is computed at

# ---------------------------------------------------------------------------
# Run mode
#   "full"      -> coupling_scan (needs scattering) -> solid contour
#   "reference" -> coupling_scan_reference_sweep (no scattering) -> dashed contour
# ---------------------------------------------------------------------------
mode         = "full"                # "full" | "reference"
plot_channel = "no_app"                # "live" | "no_app"  (ignored in reference mode)
stats        = "fd"                  # Fermi-Dirac

# Set mu_numu -> 0: the muon-neutrino channels then equal the tau (nu_x) channel,
# so only electron + tau are computed and the total is  e + 2*tau  (production
# and scattering). Exact under this assumption, ~1/3 cheaper. Tagged in the
# results folder (__zeronumu) and the fingerprint.
zero_mu_numu = True

# --- production rate method -------------------------------------------------
#   "full" : compute the off-shell integral at every coupling (default, exact)
#   "fit"  : sample a few couplings, fit  Gamma(g) = A*g^2 + B*g^4  per (r,p)
#            cell, reconstruct the grid where the fit holds, fall back to the
#            full integral where it doesn't.  A per-mass gate short-circuits
#            heavy mediators (unfittable everywhere) straight to full.
production_mode      = "fit"        # "full" | "fit"
nwa_sample_couplings = 4             # couplings sampled with the full integral (fit inputs)
nwa_holdout_couplings = 2            # extra couplings computed but NOT fit, used to validate
nwa_fit_rtol         = 0.05          # held-out reconstruction error -> fit vs fallback
nwa_gsq_margin       = 0.05          # if g^4 term at g_max < this * g^2 term -> pure g^2,
                                     #   skip the held-out couplings (crossover above grid)
nwa_probe_cells      = 8             # cells used for the per-mass gate
nwa_probe_maxfail    = 0.5           # >this fraction of probe cells failing -> whole mass = full

# coupling scaling powers (production ~ g^n, scattering ~ g^m) and solver options,
# lifted from the original run_transport call so the transport matches it exactly.
coupling_power_n = 2
coupling_power_m = 4

# vegas Monte-Carlo samples for the production/annihilation integral.
# 20000 is the accurate default; 10000 is ~40% faster with ~0.2% typical
# (<=3% worst-case) difference -- well under nwa_fit_rtol. Lower with care
# (noise grows ~1/sqrt(neval)). neval_train is the adaptation pass.
production_neval       = 10000
production_neval_train = 2000

# vegas samples for the (batched) elastic scattering integral. The transport
# rate is the noisier component; 5000 keeps its scatter ~<1%. Batching made
# scattering cheap, so this is affordable.
scattering_neval       = 5000

solver_kwargs = dict(
    n_iter=30,
    tol_vef=1e-6, 
    w_fEdd=1.0, use_kappa_star=True, pauli_blocking_chi=True,
    n_core=20, verbose=True,
)

# ---------------------------------------------------------------------------
# Geometry
#   r_cut_km + vacuum_beyond_rcut: zero the rates beyond r_cut (True) or keep
#                                  them out to the full 100 km grid (False).
#   r_ns_km:  neutrinosphere radius; snapped to the nearest grid node internally,
#             and the actual snapped radius is echoed into the config snapshot.
# ---------------------------------------------------------------------------
r_ns_km            = 22.0
r_cut_km           = 22.0 
vacuum_beyond_rcut = True

# ---------------------------------------------------------------------------
# Plotting
#   reference_luminosity: contour level [erg/s]
#   overlays: external limit curves, drawn if present, skipped if empty.
#             Each entry: {"path": ..., "label": ..., "style": ...}
# ---------------------------------------------------------------------------
reference_luminosity = 5e52
overlays = [
     {"path": "cappiello_upper_bound_heavy_mediator.csv", "label":None, "style": "-"},
     {"path": "cappiello_lower_bound_heavy_mediator.csv", "label":None, "style": "-"},
]

# ---------------------------------------------------------------------------
# Data locations (no hardcoded absolute paths in the pipeline code)
#   The SN profile is selected by `model`.  Overlay paths above are resolved
#   relative to data_dir if not absolute.
# ---------------------------------------------------------------------------
data_dir = "data_dir"
profiles = {
    "hot":  "hydro-SFHo-s20.0-MUONS-T=1.0001127.txt",
    "cold": "hydro-SFHo-s18.80-MUONS-T=1.0001996.txt",
}
