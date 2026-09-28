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
case_name = "case1_light_dm_hot_v5_rcut"     # names the top-level results/<case_name>/ folder
model     = "hot"                    # "hot" | "cold"  -> selects the SN profile

# ---------------------------------------------------------------------------
# Masses  (mchi_list MUST be the same length as mphi_list; paired one-to-one)
# Physics note: resonant production needs mphi > 2*mchi, else that pair's
# production rate is zero (handled gracefully, no crash).
# ---------------------------------------------------------------------------
mphi_list = np.array([3, 5, 10, 20, 30, 40, 50, 75, 100, 150, 300, 450, 600, 750, 900, 1000])
mchi_list = np.array([1, 1, 1,  1,  1,  1,  1,  1,   1,   1,   1,   1,   1,   1,   1,   1])

# ---------------------------------------------------------------------------
# Coupling grid  (native numpy, computed in-file)
# ---------------------------------------------------------------------------
_low          = np.logspace(-10, -4, 18)
coupling_grid = np.concatenate((_low, np.logspace(-3.5, 0, 9)))
g0            = 1e-6                  # reference coupling the scattering rate is computed at

# ---------------------------------------------------------------------------
# Run mode
#   "full"      -> coupling_scan (needs scattering) -> solid contour
#   "reference" -> coupling_scan_reference_sweep (no scattering) -> dashed contour
# ---------------------------------------------------------------------------
mode         = "reference"                # "full" | "reference"
plot_channel = "no_app"              # "live" | "no_app"  (ignored in reference mode)
stats        = "fd"                  # Fermi-Dirac

# Set mu_numu -> 0: the muon-neutrino channels then equal the tau (nu_x) channel,
# so only electron + tau are computed and the total is  e + 2*tau  (production
# and scattering). Exact under this assumption, ~1/3 cheaper. Tagged in the
# results folder (__zeronumu) and the fingerprint.
zero_mu_numu = False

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
r_cut_km           = 26.0
vacuum_beyond_rcut = True
r_ns_km            = 26.0

# ---------------------------------------------------------------------------
# Plotting
#   reference_luminosity: contour level [erg/s]
#   overlays: external limit curves, drawn if present, skipped if empty.
#             Each entry: {"path": ..., "label": ..., "style": ...}
# ---------------------------------------------------------------------------
reference_luminosity = 1.2e53 #according to their code
overlays = [
     {"path": "Camalich_Zprime_upper_limit_hot_model.csv", "label": "Camalich upper", "style": "-"},
     {"path": "Camalich_Zprime_lower_limit_hot_model.csv", "label": "Camalich lower", "style": "-"},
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
