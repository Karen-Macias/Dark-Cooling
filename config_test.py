"""
End-to-end test case for the DM / Z' proto-neutron-star cooling pipeline.

One mass pair (m_chi = 1 MeV, m_Z' = 3 MeV, case 1) over couplings 1e-9 to 1e-4, with the same
rate and solver settings as the case-1 production runs. Run it with

    python driver.py --config config_test.py
    python check_test.py --config config_test.py

and compare with expected_test.csv (see README_test.md).
"""

import numpy as np

# ---------------------------------------------------------------------------
# Case identity
# ---------------------------------------------------------------------------
case_name = "test_case1_mchi1_mZ3"   # own results folder, never mixed with real runs
model     = "hot"

# ---------------------------------------------------------------------------
# One mass pair [MeV]
# ---------------------------------------------------------------------------
mphi_list = np.array([3.0])
mchi_list = np.array([1.0])

# ---------------------------------------------------------------------------
# Couplings: 1e-9 to 1e-4, 3 points per decade
# ---------------------------------------------------------------------------
coupling_grid = np.logspace(-9, -4, 16)
g0            = 1e-6
coupling_power_m = 4

# ---------------------------------------------------------------------------
# Run mode
# ---------------------------------------------------------------------------
mode            = "full"
reference_cases = ("ann",)
stats           = "fd"
zero_mu_numu    = False

# ---------------------------------------------------------------------------
# Production rates (as in the case-1 runs)
# ---------------------------------------------------------------------------
production_mode       = "fit"
nwa_sample_couplings  = 4
nwa_holdout_couplings = 2
nwa_fit_rtol          = 0.05
nwa_gsq_margin        = 0.05
nwa_probe_cells       = 8
nwa_probe_maxfail     = 0.5

production_neval       = 5000
production_neval_train = 2000
scattering_neval       = 5000

nproc = None                         # worker processes for the rates (None: all cores)

# ---------------------------------------------------------------------------
# Transport solver (as in the case-1 runs)
# ---------------------------------------------------------------------------
solver_kwargs = dict(
    n_iter=60,
    tol_vef=1e-6,
    w_fEdd=1.0,
    use_kappa_star=True,
    pauli_blocking_chi=True,
    n_core=20,
    verbose=True,
)

# r_nu, L_ref and r_cut = r_nu + 10 km are computed by the driver from the profile and the
# signal files (thermal spectral fit)

overlays      = []
extra_configs = []

# ---------------------------------------------------------------------------
# Data locations (relative to data_dir)
# ---------------------------------------------------------------------------
data_dir = "data_dir"
profiles = {
    "hot":  "hydro-SFHo-s20.0-MUONS-T=1.0001127.txt",
    "cold": "hydro-SFHo-s18.80-MUONS-T=1.0001996.txt",
}
signal_dirs = {
    "hot":  "luminosities_SFHo-s20.0-MUONS",
    "cold": "luminosities_SFHo-s18.8-MUONS",
}
