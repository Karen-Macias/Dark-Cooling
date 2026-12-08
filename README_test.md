# End-to-end test

This test runs the whole pipeline (rates, full VEF transport, bound and plots) for one mass pair over a reduced coupling grid, and compares the result with reference values.

| Setting | Value |
|---|---|
| masses | m_chi = 1 MeV, m_Z' = 3 MeV |
| couplings | 16 values, 1e-9 to 1e-4 (3 per decade) |
| profile | Garching SFHo-s20.0-MUONS ("hot"), t = 1 s |
| rates | fit mode, vegas neval = 5000 (as in the production runs) |
| reference | effective neutrinosphere and local neutrino luminosity from the signal files (thermal spectral fit) |

**Table 1.** Settings of the test case (`config_test.py`).

## 1. Requirements

Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib`, `vegas` and `tqdm`:

```bash
pip install numpy scipy pandas matplotlib vegas tqdm
```

## 2. Files

Put these in one folder:

```
driver.py
rates.py
transport.py
neutrinosphere_from_signal.py
config_test.py
check_test.py
expected_test.csv
data_dir/
    hydro-SFHo-s20.0-MUONS-T=1.0001127.txt          # PNS profile
    luminosities_SFHo-s20.0-MUONS/                  # neutrino signal files
        neutrino_signal_nu_e_*.txt, neutrino_signal_nu_ebar_*.txt, ...
```

The profile and the signal files are not part of the code; see the main README for where to obtain them.

## 3. Run

```bash
python driver.py --config config_test.py
```

The run has three stages, printed as it goes:

1. **Rates.** Production (with and without the partner blocking), annihilation and scattering on the native radial grid. This takes most of the time: about 5 to 10 minutes per production channel when the fit holds, three channels.
2. **Transport.** The full VEF solve at each of the 16 couplings. Each coupling prints its iterations, its convergence, and the luminosity at the neutrinosphere.
3. **Plots.** The excluded band and the luminosity against coupling.

Every stage skips what already exists on disk, so an interrupted run continues where it stopped. Use `--force-rates` or `--force-transport` to recompute.

Outputs, under `results/test_case1_mchi1_mZ3__fit/`:

| Path | Content |
|---|---|
| `rates/` | rate arrays |
| `full/transport/DM/results_mChi1_mZ3.npy` | one result dictionary per coupling (L, L_diffusion, J, H, F, F_prod, spheres, convergence) |
| `full/plots/bounds_test_case1_mchi1_mZ3_vef_fit.csv` | lower and upper couplings g_lo, g_hi |
| `full/plots/mass_vs_coupling_*.png` | excluded band (one mass: a vertical segment between g_lo and g_hi) |
| `full/plots/luminosity_vs_coupling_*.png` | L_tot = 2 L_chi at the neutrinosphere against the coupling, with L_ref |
| `full/config_snapshot.py` | the config as run, with r_nu, L_ref, r_cut and the numerical settings |

**Table 2.** Outputs of the test run.

## 4. Check

```bash
python check_test.py --config config_test.py
```

It compares the run with `expected_test.csv` and ends with `TEST PASSED` or `TEST FAILED`:

| Quantity | Tolerance |
|---|---|
| r_nu, L_ref | 1e-4 (relative; deterministic) |
| L_tot(r_nu) at each coupling with L_tot >= 1e-3 L_ref | 5% |
| g_lo, g_hi | 3% |

**Table 3.** Tolerances of the check. The rates are Monte Carlo integrals, so the luminosity carries a few-percent noise between runs; the couplings move less.

The convergence of every coupling (`converged`, `verify_dL`) is printed for information.

## 5. What the luminosity plot should look like

L_tot rises with the coupling while the dark fermions stream freely, reaches a maximum, and falls once they are trapped. It crosses L_ref twice: at the lower coupling g_lo and at the upper coupling g_hi. The full VEF curve and the curve with the diffusion post-processing coincide except in the trapped regime.
