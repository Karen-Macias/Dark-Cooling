# DarkCooling: dark fermion cooling bounds from a core-collapse supernova
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/2612.15469v1)

DarkCooling computes supernova cooling bounds on a Dirac dark fermion $\chi$ coupled to neutrinos through a vector mediator $Z'$, with $g=\sqrt{g_\nu g_\chi}$. It solves the stationary Boltzmann transport of $\chi$ through the profile of a core-collapse supernova simulation of choice, energy-resolved, and finds the couplings at which the dark luminosity exceeds the neutrino luminosity at the neutrinosphere.

Processes included in full mode:

- Any $s$-channel pair production and annihilation. In this case, $\nu\bar\nu\leftrightarrow\chi\bar\chi$, through the $Z'$ on- and off-shell.
- Any $t/u$-channel elastic scattering. In our case, $\chi\nu\to\chi\nu$.

The bound for each mass pair $(m_\chi, m_{Z'})$ is the interval of couplings $g_{\rm lo}<g<g_{\rm hi}$ where

$$
L_{\rm tot}(r_\nu)=2L_\chi(r_\nu)>L_{\rm ref},
$$

with $L_\chi$ the luminosity per particle ($\chi$, and $\bar\chi$ contributes the same), $r_\nu$ the effective neutrinosphere and $L_{\rm ref}$ the local total neutrino luminosity there. The lower coupling $g_{\rm lo}$ is set by free-streaming emission, the upper coupling $g_{\rm hi}$ by trapping.

---

## 1. Files

| File | Content |
|---|---|
| `driver.py` | entry point: grids, rates, transport, bound and plots, folders and fingerprints |
| `rates.py` | production, annihilation and scattering rates (vegas Monte Carlo) |
| `transport.py` | variable-Eddington-factor (VEF) transport solver and reference sweeps |
| `neutrinosphere_from_signal.py` | effective neutrinosphere $r_\nu$ and $L_{\rm ref}$ from the neutrino signal, also a standalone diagnostic |
| `config_test.py` | test case (one mass pair), also the template for new cases |
| `check_test.py` | compares a test run with `expected_test.csv` |
| `expected_test.csv` | reference values of the test case |

**Table 1.** Files of the code.

## 2. Installation

Clone the repository and install the Python packages:

```bash
git clone https://github.com/Karen-Macias/Dark-Cooling
cd Dark-Cooling
pip install numpy scipy pandas matplotlib vegas tqdm
```

Minimum versions: Python 3.8 and scipy 1.6 (`scipy.integrate.trapezoid`). numpy 1.x and 2.x both work.

The rates run in parallel with `multiprocessing` (number of processes: `nproc` in the config, all cores by default).

## 3. Input data

Two inputs per core-collapse supernova simulation of choice. These data files are not distributed with the code. Our results use the SFHo-s20.0-MUONS model at $t=1$ s with permission from the Garching Core-Collapse Supernova Data Archive (https://wwwmpa.mpa-garching.mpg.de/ccsnarchive/):

- **Profile**: a text file with 5 header lines and 25 columns (radius in cm, temperature, chemical potentials $\mu_{\nu_e}$ and $\mu_{\nu_\mu}$, gravitational lapse, ...), at one post-bounce time.
- **Neutrino signal**: files `neutrino_signal_nu_<flavour>_*.txt` with columns time, luminosity in units of $10^{51}$ erg/s, $\langle E\rangle$, $\langle E^2\rangle$ for an observer at infinity, for $\nu_e$, $\bar\nu_e$, $\nu_\mu$, $\bar\nu_\mu$, $\nu_\tau$, $\bar\nu_\tau$.

Paths are set in the config, relative to `data_dir`:

```python
data_dir = "data_dir"
profiles    = {"hot": "hydro-SFHo-s20.0-MUONS-T=1.0001127.txt", ...}
signal_dirs = {"hot": "luminosities_SFHo-s20.0-MUONS", ...}
model = "hot"
```
We invite the user to request the files to the Garching Archive, or provide files of their own with the same format.

```
data_dir/
    hydro-SFHo-s20.0-MUONS-T=1.0001127.txt
    luminosities_SFHo-s20.0-MUONS/
        neutrino_signal_nu_e_*.txt, neutrino_signal_nu_ebar_*.txt, ...
```

## 4. Quick start: the test case

The test runs the whole pipeline (rates, full VEF transport, bound and plots) for one mass pair over a reduced coupling grid and compares the result with reference values. Run it first to check an installation.

| Setting | Value |
|---|---|
| masses | $m_\chi=1$ MeV, $m_{Z'}=3$ MeV |
| couplings | 16 values from $10^{-9}$ to $10^{-4}$ (3 per decade) |
| profile | Garching SFHo-s20.0-MUONS, $t=1$ s |
| rates | fit mode, vegas `production_neval = 5000` |
| reference | effective neutrinosphere and local neutrino luminosity from the signal files (thermal spectral fit) |

**Table 2.** Settings of the test case (`config_test.py`).

**Run:**

```bash
python driver.py --config config_test.py
```

The run has three stages, printed as it goes:

1. **Rates.** Production (with and without the partner blocking), annihilation and scattering on the native radial grid. This takes most of the time: about 5 to 10 minutes per production channel when the fit holds, with three channels.
2. **Transport.** The full VEF solve at each of the 16 couplings. Each coupling prints its iterations, its convergence, and the luminosity at the neutrinosphere.
3. **Plots.** The excluded band and the luminosity against the coupling.

Every stage skips results already on disk, so an interrupted run continues where it stopped (the transport also checkpoints each coupling). Use `--force-rates` or `--force-transport` to recompute.

**Check:**

```bash
python check_test.py --config config_test.py
```

It compares the run with `expected_test.csv` and ends with `TEST PASSED` or `TEST FAILED`:

| Quantity | Tolerance |
|---|---|
| $r_\nu$, $L_{\rm ref}$ | $10^{-4}$ (relative, deterministic) |
| $L_{\rm tot}(r_\nu)$ at each coupling with $L_{\rm tot}\ge10^{-3}L_{\rm ref}$ | 5% |
| $g_{\rm lo}$, $g_{\rm hi}$ | 3% |

**Table 3.** Tolerances of the check. The rates are Monte Carlo integrals, so the luminosity carries a few-percent noise between runs. The couplings move less.

The convergence of every coupling (`converged`, `verify_dL`) is printed for information.

**Results** are in `results/test_case1_mchi1_mZ3__fit/full/` (Sec. 8). In `plots/`, the luminosity plot shows $L_{\rm tot}$ rising with the coupling while the dark fermions stream freely, reaching a maximum, and falling once they are trapped. It crosses $L_{\rm ref}$ twice, at the lower coupling $g_{\rm lo}$ and at the upper coupling $g_{\rm hi}$. The curve with the diffusion post-processing is drawn only at the couplings where the luminosity at the neutrinosphere is mostly diffusive (Sec. 8). With one mass, the bound plot shows the excluded interval between $g_{\rm lo}$ and $g_{\rm hi}$ at that mass.

## 5. Running your own case

Copy `config_test.py`, give it a new `case_name`, and set the mass pairs and the coupling grid (Sec. 7). Then

```bash
python driver.py --config my_case.py
```

Options:

| Option | Meaning |
|---|---|
| `--mode full` | full VEF solve at every coupling of the grid (default) |
| `--mode full_bracketed` | full VEF solve only at the couplings that bracket the bound, starting from the crossings of the reference sweeps (run first if missing). Unsolved couplings are stored as NaN |
| `--mode reference` | reference sweeps only (`reference_cases` in the config) |
| `--force-rates`, `--force-transport` | recompute instead of reusing what is on disk |
| `--extra-config a.py b.py` | merge extra runs (more masses or couplings) into the plots and bound tables |
| `--signal-dir DIR` | signal folder, overriding `signal_dirs` |

**Table 4.** Command-line options of `driver.py`.

The cost grows with the number of mass pairs (rates and transport) and couplings (transport, and rates in `full` production mode). `full_bracketed` solves only the couplings near the bound.

## 6. What the code does

### 6.1 Reference radius and luminosity

`neutrinosphere_from_signal.reference_values` fits each flavour's spectrum at infinity with a Fermi-Dirac distribution (temperature and degeneracy from $\langle E\rangle$ and $\langle E^2\rangle$), redshifts it to the local frame with the lapse, and finds the radius where the profile temperature equals the fitted temperature. The effective neutrinosphere is the luminosity-weighted mean over flavours,

$$
r_\nu=\frac{\sum_i w_i L_i r_{\nu,i}}{\sum_i w_i L_i},
$$

and $L_{\rm ref}$ is the total neutrino luminosity at infinity divided by the squared lapse at $r_\nu$. The flavour weights $w_i$ follow the code's convention: $\nu_e+\bar\nu_e+\nu_\mu+\bar\nu_\mu+2\nu_x$, or $\nu_e+\bar\nu_e+4\nu_x$ with `zero_mu_numu = True`.

Beyond $r_{\rm cut}=r_\nu+10$ km every rate is set to zero (vacuum), because the neutrino distribution outside the neutrinosphere is not thermal.

### 6.2 Rates (`rates.py`)

On a coarse native radial grid (36 shells to 100 km) and a 50-point momentum grid per mass:

- **Production** $\Gamma_{\rm prod}$, twice: with the Pauli blocking of the partner $\bar\chi$ at its thermal occupation, and without it. The transport combines the two with the actual partner occupation (Sec. 6.3).
- **Annihilation**, from the same Monte Carlo samples.
- **Scattering**, computed once at $g_0$ and scaled by $(g/g_0)^4$: the isoenergetic total and transport opacities, which the full VEF transport uses, and the non-isoenergetic scatter-as-absorption opacity (energy transfer allowed), which only the `scatabs` reference sweep uses.

Production modes: `full` evaluates the integral at every coupling. `fit` evaluates it at a few couplings, fits $\Gamma(g)=Ag^2+Bg^4$ per cell (on-shell plus off-shell), validates the fit on held-out couplings over the whole grid, and recomputes the integral where it misses.

### 6.3 Transport (`transport.py`)

For each coupling, the stationary transport equation of $\chi$ is solved per momentum bin on a fine radial grid (201 nodes) with the VEF method:

- a formal solution along tangent rays gives the closures, the Eddington factor $f_{\rm Edd}=K/J$ and the flux factor $H/J$,
- a coupled two-moment solve for $J$ and $H$, closed by $f_{\rm Edd}$, gives the moments,
- the two are iterated to convergence from a local-equilibrium start.

The collision term contains production, annihilation rate $\Gamma_{\rm ann}=\Gamma_{\rm prod}\left(1/f_{\rm eq}-1\right)$ (detailed balance with a thermal partner) rescaled by the ratio $F$ of the actual to the thermal partner occupation, and isoenergetic scattering truncated at Legendre order $\ell\le1$. Production uses the actual partner occupation through

$$
\Gamma_{\rm prod}=\left(1-F_{\rm prod}\right)\Gamma_{\rm prod}^{\rm no\,blocking}+F_{\rm prod}\,\Gamma_{\rm prod}^{\rm blocking}.
$$

The luminosity per particle is

$$
L_\chi(r)=4\pi r^2\,\frac{g_s}{2\pi^2}\int dE\;E\,p^2\,H(r,p),\qquad g_s=2 .
$$

**Reference sweeps** (`reference_cases`) are single ray sweeps with fixed closures (the partner thermal, no in-scattering):

| Case | Label in the plots | Physics |
|---|---|---|
| `ann` | Reference annihilation | production and annihilation only, local equilibrium |
| `scatloss` | Reference isoenergetic scattering | plus scattering as a pure loss at the isoenergetic total opacity |
| `scatloss_tr` | Reference isoenergetic transport | plus scattering as a pure loss at the isoenergetic transport opacity |
| `scatabs` | Reference scattering | plus scattering as a pure loss at the non-isoenergetic scatter-as-absorption opacity (any scattering removes the dark fermion, energy transfer allowed) |

**Table 5.** Reference sweeps.

They are cheap, bracket the bound for `full_bracketed`, and serve as comparisons. Only `scatabs` uses a non-isoenergetic rate. The full VEF transport, and so the bound, is isoenergetic.

### 6.4 Approximations

- Scattering is isoenergetic, with the kernel truncated at $\ell\le1$. A positivity-driven $\delta$-M scaling keeps the truncated kernel non-negative (the transport opacity is unchanged).
- The anisotropic source is clipped so that the source stays non-negative in every direction, and $|H|\le J$ is enforced after each moment solve.
- $F$ and $F_{\rm prod}$ use the angle-integrated vacuum Breit-Wigner kernel (no neutrino Pauli blocking in the final state) and isotropic partners.
- The neutrino background is the unperturbed profile, thermal inside $r_{\rm cut}$.
- The profile is taken at a single post-bounce time.

## 7. Configuration

A config file is pure variable assignments. Copy `config_test.py` and edit it.

| Name | Meaning |
|---|---|
| `case_name`, `model` | results folder name, profile and signal key |
| `mchi_list`, `mphi_list` | mass pairs [MeV], paired one-to-one |
| `coupling_grid`, `g0` | couplings, coupling of the scattering rates |
| `coupling_power_m` | scattering scales as $(g/g_0)^{m}$ (4) |
| `mode`, `reference_cases` | run mode (Table 4), reference sweeps |
| `stats`, `zero_mu_numu` | Fermi-Dirac statistics, set $\mu_{\nu_\mu}=0$ (muon channels equal to the tau channel, cheaper) |
| `production_mode`, `nwa_*` | rate method and fit settings (Sec. 6.2) |
| `production_neval`, `production_neval_train`, `scattering_neval` | vegas samples |
| `nproc` | worker processes for the rates |
| `solver_kwargs` | transport: `n_iter`, `tol_vef`, `w_fEdd`, `use_kappa_star`, `pauli_blocking_chi`, `n_core`, `verbose` |
| `overlays` | external limit curves (CSV: mass, coupling) drawn in grey |
| `extra_configs` | extra runs merged into the plots |
| `data_dir`, `profiles`, `signal_dirs` | input data (Sec. 3) |

**Table 6.** Configuration settings.

Numerical settings that are not physics choices (radial interpolation of the rates, optional adaptive radial grid, grid-convergence checks, $r_{\rm cut}$ offset) are constants at the top of `driver.py`.

## 8. Outputs

```
results/<case_name>__<production_mode>[__zeronumu]/
    rates/production/                   <channel>_gamma_em_<tag>_production[_noblock].npy, ..._annihilation.npy
    rates/scattering/{DM,antiDM}/       scattering rates
    full/  (or full_bracketed/, reference/)
        config_snapshot.py              the config as run, plus r_nu, L_ref, r_cut and the numerical settings
        transport/DM/results_<tag>.npy  full VEF results
        transport/L_<tag>_<suffix>.npy  reference sweeps (reference/ folder, ann -> trap)
        plots/
            bounds_<case>_<kind>_<production_mode>.csv/.npy    mchi, mphi, g_lo, g_hi (+ F_diffusion_g_hi for the full VEF)
            mass_vs_coupling_*.png/.pdf                        excluded band
            luminosity_vs_coupling_*.png/.pdf                  L_tot(g) per mass
```

`<tag>` is `mChi<m_chi>_mZ<m_Z'>` (MeV). `results_<tag>.npy` is a list with one dictionary per coupling (`np.load(f, allow_pickle=True)`):

| Key | Content |
|---|---|
| `g`, `ig` | coupling and its grid index |
| `L` | $L_\chi(r)$ per particle [MeV$^2$]. The bound uses $2L_\chi$ at the neutrinosphere node |
| `L_diffusion`, `H_diffusion` | $L_\chi(r)$ and the flux with the diffusion post-processing in optically thick bins (diagnostic) |
| `J`, `H`, `K`, `f_Edd`, `f_flux` | moments and closures, $[N_r, N_p]$ |
| `F`, `F_prod` | partner-occupation ratios |
| `f_eq`, `chi_ray`, `tau_avg` | equilibrium occupation, extinction, optical depth |
| `r_number`, `r_scatter`, `r_transport`, `tau_ann`, `tau_sc`, `tau_ray` | decoupling spheres and optical depths per momentum |
| `converged`, `n_iter_outer`, `unconv_bins`, `err_*`, `verify_dH`, `verify_dL`, `R_tail` | convergence diagnostics |
| `skipped` | `True` for couplings not solved in `full_bracketed` mode (NaN arrays) |

**Table 7.** Content of each result dictionary.

**Diffusive share.** The share of the luminosity at the neutrinosphere carried by momentum bins in a diffusion regime (`regime > 0`) is

$$
\mathcal{F}_{\rm diffusion}=\frac{\int dE\,E\,p^2\,H_{\rm diffusion}(r_\nu,p)\,\big|_{\rm diffusive\ bins}}{\int dE\,E\,p^2\,H_{\rm diffusion}(r_\nu,p)} .
$$

The plots draw the curve with the diffusion post-processing only when is greater than 0.5 (`F_DIFFUSION_MIN` in `driver.py`). The run prints it per coupling, and the full VEF bound table stores its value at $g_{\rm hi}$ (`F_diffusion_g_hi`, linear in $\log g$ between the solved couplings): whether the upper coupling is set in a diffusive regime.

Conversion: $L\,[{\rm erg/s}]=L\,[{\rm MeV}^2]\,/\,(\hbar\,[{\rm MeV\,s}]\times{\rm erg2MeV})$, available in the driver as `_L_TO_ERGS`. The radial grid is not stored. It is rebuilt by `driver.build_grids(cfg)` (`r_fine`, with `n_in` the neutrinosphere node).

## 9. Safeguards

- **Fingerprints.** Each rates and transport folder stores the inputs it was built with (`fingerprint.json`). A run with different physics or numerical inputs in the same folder stops with the list of differences. Change `case_name` for a new case, or use `--force-*` to overwrite.
- **Config snapshot.** Every run copies its config, with the derived $r_\nu$, $L_{\rm ref}$ and $r_{\rm cut}$, into its folder.
- **Convergence.** Each coupling reports its per-bin convergence and an undamped verification pass (`verify_dL`: the change of $L$ in one more iteration).

## 10. Adding masses or couplings

Write a small config with the extra masses or couplings (same model and settings, its own `case_name`), run it, and list it in `extra_configs` of the main config (or pass `--extra-config`). The plots and bound tables then merge all runs per mass by coupling value, and the merged files carry `_merged`.

## 11. Standalone diagnostic

```bash
python neutrinosphere_from_signal.py --config config.py
```

prints and plots, per flavour, the Fermi-Dirac and pinched ($\alpha$) spectral fits, the neutrinosphere radii, the grey factor, and the effective neutrinosphere and $L_{\rm ref}$ of both fits.
