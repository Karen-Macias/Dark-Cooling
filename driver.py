"""
Driver for the DM / Z' proto-neutron-star cooling pipeline.

    python driver.py --config config.py [--mode full|full_bracketed|reference]
                     [--force-rates] [--force-transport]
                     [--extra-config extra1.py ...]

Stages
    1. rates      (rates.py): production with and without the partner blocking, annihilation, and
                  chi-nu scattering on the native radial shells; production_mode 'full' or 'fit'.
    2. transport  (transport.py), on the fine radial grid:
         mode 'full'           : full VEF solve at every coupling of the grid (default)
         mode 'full_bracketed' : full VEF solve only at the couplings that bracket the bound,
                                 starting from the crossings of the reference sweeps (run first if
                                 their results are not on disk); unsolved couplings are NaN
         mode 'reference'      : reference sweeps only (cfg.reference_cases)
    3. plots      : the excluded band in the (mass, coupling) plane with its bound tables, and a
                    mosaic of L(g) per mass.

Reference radius and luminosity
    r_nu: effective (luminosity-weighted) neutrinosphere, where each flavour's thermal (Fermi-Dirac)
    spectral temperature equals the profile temperature; L_ref: the local total neutrino luminosity
    there, from the neutrino signal files (neutrinosphere_from_signal.reference_values).
    The bound is read at r_nu: L_tot = 2 L_chi (chi + chibar) at the node nearest r_nu, crossed
    with L_ref. Beyond r_cut = r_nu + R_CUT_OFFSET_KM every rate is zeroed (vacuum).

Outputs (results/<case>__<production_mode>[__zeronumu]/)
    rates/production, rates/scattering/{DM,antiDM}       rate arrays (shared by all modes)
    <mode>/transport/DM/results_<tag>.npy               list of result dicts, one per coupling
        (L, L_diffusion, J, H, f_Edd, f_flux, F, F_prod, spheres, convergence diagnostics; per
        particle, L in MeV^2 -- erg/s = L / erg2MeV / hbar)
    <mode>/plots/                                        bound plot, bound tables, L(g) mosaic

Scattering is particle-independent (chi/chibar x nu/nubar cross sections are equal) and
production/annihilation are particle-symmetric, so the transport runs once for chi and the
factor 2 for chibar is applied when L is read.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import importlib.util
import json
import shutil
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d, make_interp_spline, PchipInterpolator
from scipy.integrate import cumulative_trapezoid
import matplotlib.ticker as mticker
from matplotlib import rcParams
from matplotlib.lines import Line2D

rcParams.update({'font.size': 12, 'font.family': 'serif'})
rcParams["savefig.dpi"] = 200
rcParams["figure.dpi"] = 200
rcParams["axes.labelsize"] = 12
rcParams["xtick.labelsize"] = 12
rcParams["ytick.labelsize"] = 12
plt.rcParams['xtick.major.width'] = 1.2
plt.rcParams['ytick.major.width'] = 1.2
plt.rcParams['xtick.minor.width'] = 1
plt.rcParams['ytick.minor.width'] = 1
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

from rates import (
    compute_production_rates,
    compute_scattering_rates,
    tag,
    prod_channel_weights,
    scat_total_weights,
)

from transport import (
    coupling_scan,
    coupling_scan_reference_sweep,
    REFERENCE_CASES,
    CHI_CELL,
    safe_feq,
)

# --- units (exact) ------------------------------------------------------------
km2invmev = 1e5 / 1.973269804e-11      # 1 km in MeV^-1   (hbar c = 1.973269804e-11 MeV cm)
erg2MeV   = 6.241509074e5              # 1 erg in MeV
invs2MeV  = 6.582119569e-22            # 1 s^-1 in MeV    (hbar = 6.582119569e-22 MeV s)
_L_TO_ERGS = 1.0 / erg2MeV * 1.0 / invs2MeV     # L [MeV^2] -> erg/s

# --- physics setting ----------------------------------------------------------
# vacuum beyond r_cut = r_nu + R_CUT_OFFSET_KM: every rate is zeroed there, the moment solve ends
# at the cut with the flux-factor boundary condition
R_CUT_OFFSET_KM = 10.0

# --- numerical settings (copied onto cfg at run time so the fingerprint covers them) ----------
# Rates between the native shells: "logbeta" = ln(Gamma) linear in beta = 1/T(r) (profile T),
# falling back to r in a shell where beta is not monotonic; "logr" = ln(Gamma) linear in r.
RATE_INTERP    = "logbeta"
# Version of the transport numerics, recorded in the fingerprint.
TRANSPORT_VERSION = "1.0"
# Radial grid of the production runs: False = the standard r_fine of build_grids (201 nodes);
# True = the adaptive grid below. The grid checks always compare against the adaptive grid
# (GRID_DLN_MAX if the production grid is standard, GRID_DLN_MAX/2 if it is already adaptive).
GRID_ADAPTIVE  = False
# Adaptive radial grid, per mass and per run, from the optical depth to the cut,
#   tau(r,p;g) = (E/p) int_r^{r_cut} chi dr',  chi = the extinction(s) that run solves with.
# A (g, p) constrains the cell size at r if tau <= GRID_TAU_THICK (deeper, f = f_eq to e^-GRID_TAU_THICK
# whatever the cell) AND the cell it asks for is not optically thin: (E/p) chi h >= GRID_DTAU_MIN, with
# h = GRID_DLN_MAX / max|d ln chi/dr, d ln S/dr| (an optically thin cell is a quadrature of the emission,
# which the standard grid resolves). Where constrained, every cell has |d ln chi|, |d ln S| <= GRID_DLN_MAX.
# Nodes are ADDED to the standard r_fine (at most one per auxiliary cell), so all saved arrays stay on the
# standard nodes.
GRID_DTAU_MIN  = 0.1
GRID_TAU_THICK = 30.0
GRID_DLN_MAX   = 0.5
GRID_N_AUX     = 4000        # auxiliary radial grid on which tau and the scale heights are evaluated
GRID_MAX_ADD   = 800         # warn above this many added nodes (cost ~ N_r^2)
# Grid convergence checks (off by default; ~15-20x the standard-grid cost): rerun on the check grid
# (see GRID_ADAPTIVE) and report |dL/L| at r_nu; warn above GRID_CHECK_TOL.
#   GRID_CHECK_REF : reference mode, every coupling with a refinement window
#   FULL_GRID_CHECK: full modes, the couplings either side of each crossing of L_ref
GRID_CHECK_REF  = False
FULL_GRID_CHECK = False
GRID_CHECK_TOL  = 0.01
# mode "full_bracketed": solve only the couplings near the bounds (set in main)
FULL_BRACKET    = False


# ===========================================================================
# config + case folders
# ===========================================================================
def load_config(path):
    spec = importlib.util.spec_from_file_location("case_config", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    assert len(cfg.mchi_list) == len(cfg.mphi_list), "mchi_list and mphi_list must match length"
    return cfg


def case_dirs(cfg, bracketed=False):
    """Folder tree of a case; returns the paths dict.
    results/<case_name>__<production_mode>[__zeronumu]/
        rates/production, rates/scattering/{DM,antiDM}           (shared by every mode)
        full[_bracketed]/{transport/DM, plots}   (full VEF results)
        reference/{transport, plots}             (reference sweeps)
    The root carries production_mode, so runs with a different rate method never overwrite each
    other."""
    pmode = getattr(cfg, "production_mode", "full")
    sig = "__zeronumu" if getattr(cfg, "zero_mu_numu", False) else ""
    root = os.path.join("results", f"{cfg.case_name}__{pmode}{sig}")
    full = os.path.join(root, "full_bracketed" if bracketed else "full")
    ref  = os.path.join(root, "reference")
    d = {
        "root":          root,
        "prod":          os.path.join(root, "rates", "production"),
        "scat_DM":       os.path.join(root, "rates", "scattering", "DM"),
        "scat_antiDM":   os.path.join(root, "rates", "scattering", "antiDM"),
        "full_root":     full,
        "full_DM":       os.path.join(full, "transport", "DM"),
        "full_plots":    os.path.join(full, "plots"),
        "ref_root":      ref,
        "ref_transport": os.path.join(ref, "transport"),
        "ref_plots":     os.path.join(ref, "plots"),
    }
    for k, p in d.items():
        if k not in ("full_root", "ref_root"):
            os.makedirs(p, exist_ok=True)
    return d


# ===========================================================================
# shared setup: profile, radial + momentum grids, r_ns -> n_in
# ===========================================================================
def build_grids(cfg):
    prof_path = cfg.profiles[cfg.model]
    if not os.path.isabs(prof_path):
        prof_path = os.path.join(cfg.data_dir, prof_path)
    cols = ['radius','mass coordinate','density','internal_energy','temperature','entropy',
            'radial_velocity','grav_lapse','mu_nu','mu_e','mu_n','mu_p','mu_mu','mu_numu',
            'X_n','X_p','X_alpha','X_Light','X_Heavy','Y_e','Y_mu','U_n','U_p','m*_n','m*_p']
    df = pd.DataFrame(np.loadtxt(prof_path, skiprows=5), columns=cols)
    df['radius'] *= 1e-5   # cm -> km (Garching)

    T_interp    = interp1d(df['radius'], df['temperature'], kind='linear')
    mu_e_interp = interp1d(df['radius'], df['mu_nu'],   kind='linear')
    mu_m_interp = interp1d(df['radius'], df['mu_numu'], kind='linear')

    # native (coarse) radial grid the rates are computed on
    r_core = np.linspace(df['radius'].min(), 27, 28) * km2invmev
    r_tail = np.linspace(28, 100, 8) * km2invmev
    r_native = np.concatenate((r_core, r_tail))
    T_native = T_interp(r_native / km2invmev)

    # fine radial grid the transport runs on
    n_zones = 200
    r_min, r_max = r_native.min() / km2invmev, r_native.max() / km2invmev

    r_fine = np.geomspace(r_min, r_max, n_zones + 1) * km2invmev
    T_fine = T_interp(r_fine / km2invmev)


    # r_ns_km -> nearest node
    n_in = int(np.argmin(np.abs(r_fine / km2invmev - cfg.r_ns_km)))
    r_ns_snapped = r_fine[n_in] / km2invmev

    # per-mass momentum grid, shared by production and scattering
    Tmax = np.max(T_native)
    pchi_prod = lambda mc, mZ: np.logspace(np.log10(max(1e-3*mc, 1e-3*Tmax)), np.log10(max(25*Tmax, min(5*mZ,5000.0))), 50)
    pchi_scat = lambda mc, mZ: np.logspace(np.log10(max(1e-3*mc, 1e-3*Tmax)), np.log10(max(25*Tmax, min(5*mZ,5000.0))), 50)
    p_prod = np.array([pchi_prod(mc, mZ) for mc, mZ in zip(cfg.mchi_list, cfg.mphi_list)])
    p_scat = np.array([pchi_scat(mc, mZ) for mc, mZ in zip(cfg.mchi_list, cfg.mphi_list)])

    return dict(df=df, T_interp=T_interp, mu_e_interp=mu_e_interp, mu_m_interp=mu_m_interp,
                r_native=r_native, T_native=T_native,
                mu_e_native=mu_e_interp(r_native/km2invmev),
                mu_m_native=mu_m_interp(r_native/km2invmev),
                r_fine=r_fine, T_fine=T_fine, n_in=n_in, r_ns_snapped=r_ns_snapped,
                p_prod=p_prod, p_scat=p_scat, p_of=pchi_prod)


def snapshot_config(cfg_path, dirs, extra):
    """Freeze the config into the case folder + append what was actually used."""
    dst = os.path.join(dirs["root"], "config_snapshot.py")
    shutil.copy(cfg_path, dst)
    with open(dst, "a") as f:
        f.write("\n\n# --- resolved by driver (provenance) ---\n")
        for k, v in extra.items():
            f.write(f"# {k} = {v}\n")


# ===========================================================================
# fingerprint guard  (prevents silent stale reuse when a physics input changes
# but the file/folder names stay identical)
# ===========================================================================
def _canonical(cfg, keys):
    """Build a JSON-stable dict of the given config fields (arrays -> lists)."""
    out = {}
    for k in keys:
        v = getattr(cfg, k)
        out[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return out


RATES_FP_KEYS     = ["model", "mchi_list", "mphi_list", "coupling_grid", "g0", "stats",
                     "zero_mu_numu",
                     "production_mode", "nwa_sample_couplings", "nwa_holdout_couplings",
                     "nwa_fit_rtol", "nwa_gsq_margin", "nwa_probe_cells", "nwa_probe_maxfail",
                     "production_neval", "production_neval_train", "scattering_neval"]
TRANSPORT_FP_KEYS = RATES_FP_KEYS + ["r_cut_km", "r_cut_offset_km", "coupling_power_m",
                                     "rate_interp", "grid_dtau_min", "grid_tau_thick",
                                     "grid_dln_max", "grid_n_aux", "chi_cell",
                                     "grid_adaptive", "transport_version"]


def fingerprint_guard(folder, cfg, keys, force, label):
    """Compare current config fingerprint to the one stored in `folder`.
    match -> proceed; missing -> write and proceed; differ -> stop."""
    path = os.path.join(folder, "fingerprint.json")
    current = _canonical(cfg, keys)
    if force or not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(current, f, indent=2, sort_keys=True)
        return
    stored = json.load(open(path))
    if stored != current:
        diffs = [f"    {k}: {stored.get(k)!r} -> {current.get(k)!r}"
                 for k in keys if stored.get(k) != current.get(k)]
        raise SystemExit(
            f"\n[fingerprint] {label} in {folder}\n"
            f"was built with different inputs than the current config:\n"
            + "\n".join(diffs) +
            f"\nBump `case_name` for a fresh case, or re-run with --force to overwrite.\n")


# ===========================================================================
# STAGE 2: transport
# ===========================================================================
def _beta_weights(r_native, r_to, T_interp, n_mono=64):
    """(w0, w1, i): weights of native shells i, i+1 at radii r_to with ln(Gamma) linear in
    beta = 1/T(r) (T from the profile). In a shell where beta is not strictly monotonic
    (e.g. the one holding the temperature maximum) the radial weight is used instead."""
    rn = np.asarray(r_native, float)
    rt = np.clip(np.asarray(r_to, float), rn[0], rn[-1])
    i = np.clip(np.searchsorted(rn, rt, side="right") - 1, 0, len(rn) - 2)
    t = (rt - rn[i]) / (rn[i + 1] - rn[i])
    pts = rn[:-1, None] + np.linspace(0.0, 1.0, n_mono)[None, :] * np.diff(rn)[:, None]
    b = 1.0 / T_interp(pts / km2invmev)
    d = np.diff(b, axis=1)
    mono = ((np.all(d > 0, axis=1) | np.all(d < 0, axis=1))
            & (np.abs(b[:, -1] - b[:, 0]) > 1e-12 * np.abs(b[:, 0])))
    bn = 1.0 / T_interp(rn / km2invmev)
    bt = 1.0 / T_interp(rt / km2invmev)
    with np.errstate(divide="ignore", invalid="ignore"):
        tb = (bt - bn[i]) / np.where(mono[i], bn[i + 1] - bn[i], 1.0)
    w1 = np.where(mono[i], np.clip(tb, 0.0, 1.0), t)
    return 1.0 - w1, w1, i


def _interp_radial(gamma, r_native, r_fine, r_axis, T_interp=None):
    """Log-linear interpolation onto the fine grid (floor->0, clip>=0).
    Ported from run_transport; scattering now shares the production momentum grid,
    so BOTH prod [N_g,N_r,N_p] (r_axis=1) and scat [N_r,N_p] (r_axis=0) interpolate
    in radius only.
    v6.1: with RATE_INTERP = "logbeta" and T_interp given, ln(Gamma) is linear in
    beta = 1/T(r) between the native shells instead of linear in r (the Boltzmann
    factors of the rates are then followed exactly between shells, and Gamma_E/f_eq
    keeps detailed balance at every radius)."""
    floor = 1e-300
    gamma = np.nan_to_num(gamma, nan=0.0, posinf=0.0, neginf=0.0)   # never feed inf/nan to log
    lg = np.log(np.maximum(gamma, floor))
    if RATE_INTERP == "logbeta" and T_interp is not None:
        w0, w1, i = _beta_weights(r_native, r_fine, T_interp)
        lg_m = np.moveaxis(lg, r_axis, 0)
        shp = (-1,) + (1,) * (lg_m.ndim - 1)
        out = np.exp(np.moveaxis(w0.reshape(shp) * lg_m[i] + w1.reshape(shp) * lg_m[i + 1], 0, r_axis))
    else:
        log_i = make_interp_spline(r_native, lg, axis=r_axis, k=1)
        out = np.exp(log_i(r_fine))
    out = np.where(out <= floor * 1.0001, 0.0, out)
    return np.maximum(out, 0.0)


def _adaptive_r_grid(cfg, grids, p, mass, gamma_prod, extra_opac, dln_max=None, label=""):
    """Per-mass radial grid for one run: the standard r_fine plus nodes where some (g, p) has
    tau <= GRID_TAU_THICK and a non-thin cell, (E/p) chi h >= GRID_DTAU_MIN, spaced so that
    |d ln chi| and |d ln S| <= dln_max per cell (S = f_eq and Gamma_E/chi) for every such (g, p);
    at most one added node per auxiliary cell.

    gamma_prod : [N_g, N_native, N_p] production rate (native shells)
    extra_opac : list of [N_native, N_p] opacities at g0 (scaled by (g/g0)^m), one window
                 per entry with chi = Gamma_E/f_eq + (g/g0)^m * opac; [] -> chi = Gamma_E/f_eq
    Returns (r_m, idx_std, info): r_m the grid, idx_std the indices of the standard nodes in it."""
    dln_max = GRID_DLN_MAX if dln_max is None else dln_max
    Tf = grids["T_interp"]
    r_std, rn = grids["r_fine"], grids["r_native"]
    r_aux = np.unique(np.concatenate([np.geomspace(rn[0], rn[-1], GRID_N_AUX), r_std]))
    T_aux = Tf(r_aux / km2invmev)
    prod_a  = _interp_radial(gamma_prod, rn, r_aux, r_axis=1, T_interp=Tf)
    extra_a = [_interp_radial(k, rn, r_aux, r_axis=0, T_interp=Tf) for k in extra_opac]
    r_end = cfg.r_cut_km * km2invmev
    inside = (r_aux <= r_end)[:, None]

    E = np.sqrt(p**2 + mass**2)
    EoP = E / p
    f_eq = safe_feq(E, T_aux)                                          # [N_aux, N_p]
    dlnf = np.abs(np.gradient(np.log(np.maximum(f_eq, 1e-300)), r_aux, axis=0))

    need = np.zeros(len(r_aux))          # max |d ln chi/dr|, |d ln f_eq/dr| over the active (g, p)
    active_g = np.zeros(len(cfg.coupling_grid), dtype=bool)
    for ig, g in enumerate(cfg.coupling_grid):
        gm = (g / cfg.g0) ** cfg.coupling_power_m
        chi_a = prod_a[ig] / np.maximum(f_eq, 1e-300)
        for chi in ([chi_a] if not extra_a else [chi_a + gm * k for k in extra_a]):
            chi = np.where(inside, chi, 0.0)
            c = cumulative_trapezoid(chi, r_aux, axis=0, initial=0.0)
            tau = (c[-1] - c) * EoP[None, :]
            pos = chi > 0
            both = pos & np.roll(pos, 1, axis=0) & np.roll(pos, -1, axis=0)   # no gradient across a zero (cut)
            lnchi = np.log(np.where(pos, chi, 1.0))
            dlnchi = np.where(both, np.abs(np.gradient(lnchi, r_aux, axis=0)), 0.0)
            S = np.where(pos, prod_a[ig] / np.where(pos, chi, 1.0), 0.0)        # Gamma_E/chi (= f_eq for 'ann')
            lnS = np.log(np.where(S > 0, S, 1.0))
            dlnS = np.where(both & (S > 0), np.abs(np.gradient(lnS, r_aux, axis=0)), 0.0)
            grad = np.maximum(dlnchi, np.maximum(dlnS, dlnf))
            with np.errstate(divide="ignore", invalid="ignore"):
                h = np.where(grad > 0, dln_max / grad, np.inf)                  # cell size asked for
            with np.errstate(invalid="ignore"):
                dtau_h = np.where(np.isfinite(h), EoP[None, :] * chi * h, 0.0)
            act = (tau <= GRID_TAU_THICK) & inside & (dtau_h >= GRID_DTAU_MIN)
            if not act.any():
                continue
            active_g[ig] = True
            need = np.maximum(need, np.where(act, grad, 0.0).max(axis=1))

    # node density 1/h = need/dln_max, at most one node per auxiliary cell; nodes where the
    # cumulative count crosses an integer
    dens = need / dln_max
    dens_max = 1.0 / np.gradient(r_aux)
    capped = dens > dens_max
    dens = np.minimum(dens, dens_max)
    ncum = cumulative_trapezoid(dens, r_aux, initial=0.0)
    k = np.arange(1, int(np.floor(ncum[-1])) + 1, dtype=float)
    j = np.clip(np.searchsorted(ncum, k, side="left"), 1, len(r_aux) - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(ncum[j] > ncum[j - 1], (k - ncum[j - 1]) / (ncum[j] - ncum[j - 1]), 0.0)
    r_new = r_aux[j - 1] + w * (r_aux[j] - r_aux[j - 1])
    # drop new nodes closer than half an auxiliary cell to a standard node (no sliver cells)
    if r_new.size:
        half_aux = 0.5 * np.interp(r_new, r_aux[1:], np.diff(r_aux))
        d_std = np.min(np.abs(r_new[:, None] - r_std[None, :]), axis=1)
        r_new = r_new[d_std > half_aux]
    r_m = np.unique(np.concatenate([r_std, r_new]))
    idx_std = np.searchsorted(r_m, r_std)
    assert np.allclose(r_m[idx_std], r_std), "standard nodes lost from the adaptive grid"

    info = dict(n_add=int(len(r_m) - len(r_std)), active_g=active_g, n_capped=int(capped.sum()),
                r_lo_km=float(r_new.min() / km2invmev) if r_new.size else np.nan,
                r_hi_km=float(r_new.max() / km2invmev) if r_new.size else np.nan,
                dr_min_km=float(np.min(np.diff(r_m)) / km2invmev), dln_max=dln_max)
    print(f"  [grid] {label}: +{info['n_add']} nodes"
          + (f" in [{info['r_lo_km']:.2f}, {info['r_hi_km']:.2f}] km, min dr {info['dr_min_km']*1e3:.1f} m"
             if r_new.size else "") + f" (dln_max {dln_max:g}; {int(active_g.sum())} couplings with a window)")
    if info["n_capped"]:
        print(f"  [grid] WARNING {label}: requested spacing below the auxiliary grid at {info['n_capped']} points "
              f"([{r_aux[capped].min()/km2invmev:.2f}, {r_aux[capped].max()/km2invmev:.2f}] km); "
              f"capped at one node per auxiliary cell (GRID_N_AUX = {GRID_N_AUX})")
    if info["n_add"] > GRID_MAX_ADD:
        print(f"  [grid] WARNING {label}: {info['n_add']} added nodes > GRID_MAX_ADD = {GRID_MAX_ADD} "
              f"(cost ~ N_r^2 = {len(r_m)}^2)")
    return r_m, idx_std, info


def _grids_on(grids, r_m, idx_std):
    """Copy of grids on the radial grid r_m (n_in = the standard r_ns node inside r_m)."""
    g = dict(grids)
    g["r_fine"] = r_m
    g["T_fine"] = grids["T_interp"](r_m / km2invmev)
    g["n_in"] = int(idx_std[grids["n_in"]])
    return g


def _on_std_nodes(res, idx_std, n_r):
    """A full-mode result dict with every radial array taken at the standard nodes."""
    out = {k: (v[idx_std] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_r else v)
           for k, v in res.items()}
    if "i_cut" in res:
        out["i_cut"] = int(np.searchsorted(idx_std, int(res["i_cut"]), side="right") - 1)
    return out


def _load_sum(folder, channels, tagstr, suffix, drop_lead=False):
    """Weighted sum of channel .npy files: <chan>_<suffix with {tag}>.npy.
    `channels` is a list of (chan, weight) pairs; a bare list is treated as
    weight 1 each. Weights carry the e + 2*tau counting when mu_numu is zeroed."""
    total = None
    for item in channels:
        chan, w = item if isinstance(item, tuple) else (item, 1.0)
        arr = np.load(os.path.join(folder, f"{chan}_{suffix.format(tag=tagstr)}"))
        if drop_lead:
            arr = arr[0]                     # scattering saved as [1, N_r, N_p]
        arr = w * arr
        total = arr if total is None else total + arr
    return total


def _load_scat_total(cfg, dirs, tagstr, suffix):
    """Weighted sum of the independent scattering channels across both sign
    folders (nu_* in scat_DM, antinu_* in scat_antiDM; shared nu_x in scat_DM).
    Particle-independent: the chi/chibar x nu/nubar cross sections are all equal,
    so this single opacity applies to both chi and chibar. Files are [1,N_r,N_p]."""
    total = None
    for chan, dkey, w in scat_total_weights(cfg):
        arr = np.load(os.path.join(dirs[dkey], f"{chan}_{suffix.format(tag=tagstr)}"))
        arr = w * arr[0]
        total = arr if total is None else total + arr
    return total


def _apply_vacuum_cut(cfg, grids, prod_int, sc_int, tr_int):
    """Vacuum beyond r_cut: zero the rates there ([N_g, N_r, N_p] production-type arrays and
    [N_r, N_p] scattering arrays; None entries are skipped)."""
    mask = grids["r_fine"] > cfg.r_cut_km * km2invmev
    if prod_int is not None:
        prod_int[:, mask, :] = 0.0
    if sc_int is not None:
        sc_int[mask, :] = 0.0
    if tr_int is not None:
        tr_int[mask, :] = 0.0
    return prod_int, sc_int, tr_int


def _full_start_couplings(cfg, dirs, grids, ts):
    """Grid indices to start the full solve with: for every reference case on disk for this mass,
    the couplings either side of each crossing of L_ref (L at n_in, x2, erg/s), widened by one grid
    step on each side. Without any crossing: the reference peak and its neighbours. Without
    reference files: the whole grid."""
    cg = np.asarray(cfg.coupling_grid, float)
    n = len(cg)
    Ls = []
    for suf in ("trap", "scatabs", "scatloss", "scatloss_tr"):
        f = os.path.join(dirs["ref_transport"], f"L_{ts}_{suf}.npy")
        if os.path.exists(f):
            arr = np.load(f)
            if arr.shape[0] == n:
                L = 2.0 * arr[:, grids["n_in"]] * _L_TO_ERGS
                bad = ~np.isfinite(L)
                if bad.all():         # unusable, skipped
                    print(f"  [full] {ts}: WARNING {os.path.basename(f)} is NaN/inf at every coupling -> ignored")
                    continue
                if bad.any():
                    print(f"  [full] {ts}: WARNING {os.path.basename(f)} is NaN/inf at couplings "
                          f"{np.where(bad)[0].tolist()} -> those are skipped when locating the crossings")
                Ls.append((suf, L))
    if not Ls:
        print(f"  [full] {ts}: no reference results in {dirs['ref_transport']} -> whole coupling grid")
        return list(range(n))
    Lref = cfg.reference_luminosity
    lo, hi, peaks = [], [], []
    for suf, L in Ls:
        s = L - Lref
        peaks.append(int(np.nanargmax(L)))
        for i in range(n - 1):
            if s[i] < 0 <= s[i + 1]:
                lo.append(i)
            elif s[i] >= 0 > s[i + 1]:
                hi.append(i)
    idx = set()
    for grp in (lo, hi):
        if grp:
            idx |= set(range(max(min(grp) - 1, 0), min(max(grp) + 2, n - 1) + 1))
    if not idx:
        for k in peaks:
            idx |= {max(k - 1, 0), k, min(k + 1, n - 1)}
    print(f"  [full] {ts}: reference cases {[s_ for s_, _ in Ls]} -> start couplings {sorted(idx)}")
    return sorted(idx)


def _full_extend(solved, L_of, Lref, n):
    """Next grid indices so that both crossings of L_ref are bracketed by SOLVED neighbours.
    Lower edge: the lowest solved coupling with L >= L_ref needs its lower neighbour solved
    (or is index 0); upper edge: the highest one needs its upper neighbour (or is n-1). If no
    solved coupling reaches L_ref, walk towards the largest solved L until it is a local max.
    Couplings between the two edges are not solved: L(g) is taken to stay above L_ref there
    (one band per mass, as in the bound plots)."""
    ks = sorted(solved)
    L = {k: L_of(solved[k]) for k in ks}
    above = [k for k in ks if L[k] >= Lref]
    add = []
    if above:
        k0, k1 = min(above), max(above)
        if k0 > 0 and (k0 - 1) not in solved:
            add.append(k0 - 1)
        if k1 < n - 1 and (k1 + 1) not in solved:
            add.append(k1 + 1)
    else:
        km = max(ks, key=lambda k: L[k])
        add = [k for k in (km - 1, km + 1) if 0 <= k < n and k not in solved]
    return sorted(set(add))


def _full_placeholder(tmpl, i, g):
    """A result dict for an unsolved coupling: the keys of a solved one, float arrays NaN."""
    out = {}
    for k, v in tmpl.items():
        if isinstance(v, np.ndarray):
            out[k] = np.full(v.shape, np.nan) if np.issubdtype(v.dtype, np.floating) else np.zeros_like(v)
        elif isinstance(v, (float, np.floating)):
            out[k] = np.nan
        else:
            out[k] = v
    out.update(g=float(g), ig=int(i), skipped=True)
    return out


def run_transport_full(cfg, dirs, grids, force=False):
    """Full VEF scan, run once for chi (chibar is identical; the factor 2 is applied when L is read).
    Production uses the actual partner occupation: the rates with and without the partner blocking
    are both passed. Saves, per mass, the list of result dicts of coupling_scan (one per coupling;
    with FULL_BRACKET the unsolved couplings are NaN placeholders with skipped = True) to
    <full_DM>/results_<tag>.npy, and per-coupling checkpoints next to it."""
    out = dirs["full_DM"]
    print(" Running VEF [full" + (", bracketed]" if FULL_BRACKET else "]"))
    for mc, mZ, p in zip(cfg.mchi_list, cfg.mphi_list, grids["p_prod"]):
        ts = tag(mc, mZ)
        f_res = os.path.join(out, f"results_{ts}.npy")
        if not force and os.path.exists(f_res):
            print(f"  [full] {ts}: results on disk, skipped")
            continue
        t0 = time.time()
        # production (weighted flavour sum) [N_g, N_r, N_p], with and without the partner blocking;
        # scattering [N_r, N_p]
        prod = _load_sum(dirs["prod"], prod_channel_weights(cfg), ts, "gamma_em_{tag}_production.npy")
        nb   = _load_sum(dirs["prod"], prod_channel_weights(cfg), ts, "gamma_em_{tag}_production_noblock.npy")
        sc   = _load_scat_total(cfg, dirs, ts, "gamma_sc_out_{tag}_total_elastic.npy")
        tr   = _load_scat_total(cfg, dirs, ts, "gamma_sc_out_{tag}_transport_elastic.npy")

        # per-mass adaptive grid from the extinctions the full solve uses
        # (rays: Gamma_E/f_eq + kappa_sc; flux: Gamma_E/f_eq + kappa_tr), F = 1 as the LTE seed
        if GRID_ADAPTIVE:
            r_m, idx_std, _ginfo = _adaptive_r_grid(cfg, grids, p, mc, prod, [sc, tr], label=f"{ts} full")
        else:
            r_m, idx_std = grids["r_fine"], np.arange(len(grids["r_fine"]))
        Tf = grids["T_interp"]

        def _on_grid(r_x, idx_x):
            """(grids, prod, noblock, sc, tr) interpolated onto the radial grid r_x, vacuum beyond r_cut."""
            g_x  = _grids_on(grids, r_x, idx_x)
            pr_x = _interp_radial(prod, grids["r_native"], r_x, r_axis=1, T_interp=Tf)
            nb_x = _interp_radial(nb,   grids["r_native"], r_x, r_axis=1, T_interp=Tf)
            sc_x = _interp_radial(sc,   grids["r_native"], r_x, r_axis=0, T_interp=Tf)
            tr_x = _interp_radial(tr,   grids["r_native"], r_x, r_axis=0, T_interp=Tf)
            pr_x, sc_x, tr_x = _apply_vacuum_cut(cfg, g_x, pr_x, sc_x, tr_x)
            nb_x, _, _ = _apply_vacuum_cut(cfg, g_x, nb_x, None, None)
            return g_x, pr_x, nb_x, sc_x, tr_x

        g_m, prod_i, nb_i, sc_i, tr_i = _on_grid(r_m, idx_std)
        r_cut_m = cfg.r_cut_km * km2invmev
        cg = np.asarray(cfg.coupling_grid, float)

        def solve(i, r_s=r_m, idx_s=idx_std, g_s_=g_m, pr=prod_i, nbl=nb_i, sci=sc_i, tri=tr_i, tag_s=ts):
            """One coupling (grid index i) on grid r_s; per-coupling checkpoint keyed by the grid index."""
            res = coupling_scan(
                r=r_s, p=p, mass=mc, mphi=mZ,
                Gamma_prod_0=pr[[i]], kappa_ann_0=None,          # kappa_ann from detailed balance
                kappa_sc_0=sci, kappa_tr_0=tri,
                T_grid=g_s_["T_fine"], coupling_grid=cg[[i]], g0=cfg.g0,
                coupling_power_m=cfg.coupling_power_m,
                r_NS_idx=g_s_["n_in"], r_cut=r_cut_m,
                compute_spheres=True,
                save_dir=out, save_tag=f"{tag_s}_gi{i:02d}", resume=not force,
                Gamma_prod_noblock_0=nbl[[i]],
                **cfg.solver_kwargs,
            )[0]
            res = _on_std_nodes(res, idx_s, len(r_s))
            res["g"], res["ig"] = float(cg[i]), int(i)
            return res

        # couplings near the bounds only (FULL_BRACKET), else the whole grid
        start = _full_start_couplings(cfg, dirs, grids, ts) if FULL_BRACKET else list(range(len(cg)))
        L_of = lambda res: 2.0 * float(res["L"][grids["n_in"]]) * _L_TO_ERGS
        solved = {}
        todo = sorted(set(start))
        while todo:
            for i in todo:
                if i not in solved:
                    solved[i] = solve(i)
                    print(f"  [full] {ts} g[{i}] = {cg[i]:.3e}  L_tot(r_nu) = {L_of(solved[i]):.3e} erg/s "
                          f"(L_ref {cfg.reference_luminosity:.3e})")
            todo = _full_extend(solved, L_of, cfg.reference_luminosity, len(cg)) if FULL_BRACKET else []
        print(f"  [full] {ts}: solved {len(solved)}/{len(cg)} couplings: {sorted(solved)}")

        # grid convergence check (FULL_GRID_CHECK) on the couplings either side of each crossing
        if FULL_GRID_CHECK:
            ks = sorted(solved)
            Ls = np.array([L_of(solved[k]) for k in ks]) - cfg.reference_luminosity
            near = sorted({x for j in range(len(ks) - 1) if ks[j + 1] == ks[j] + 1 and Ls[j] * Ls[j + 1] < 0
                           for x in (ks[j], ks[j + 1])})
            if near:
                r_c, idx_c, _ = _adaptive_r_grid(cfg, grids, p, mc, prod, [sc, tr],
                                                 dln_max=GRID_DLN_MAX / (2 if GRID_ADAPTIVE else 1),
                                                 label=f"{ts} full check")
                g_c, pr_c, nb_c, sc_c, tr_c = _on_grid(r_c, idx_c)
                chk = {"g": cg[near], "dL": [], "verify_dL": [], "verify_dL_check": []}
                for i in near:
                    rc = solve(i, r_c, idx_c, g_c, pr_c, nb_c, sc_c, tr_c, tag_s=f"{ts}_check")
                    dL = abs(L_of(rc) - L_of(solved[i])) / abs(L_of(solved[i]))
                    chk["dL"].append(dL); chk["verify_dL"].append(float(solved[i].get("verify_dL", np.nan)))
                    chk["verify_dL_check"].append(float(rc.get("verify_dL", np.nan)))
                    flag = ""
                    if dL > GRID_CHECK_TOL:
                        flag += f"  WARNING |dL/L| > {GRID_CHECK_TOL:g}"
                    if not (chk["verify_dL"][-1] < 0.1 * max(dL, GRID_CHECK_TOL)):
                        flag += "  WARNING verify_dL not << grid change (iteration noise)"
                    print(f"  [grid check] {ts} full g = {cg[i]:.3e}: |dL/L| = {dL:.2e}, "
                          f"verify_dL = {chk['verify_dL'][-1]:.2e}{flag}")
                np.savez(os.path.join(out, f"gridcheck_{ts}.npz"), **{k: np.asarray(v) for k, v in chk.items()})

        # saved over the whole coupling grid: unsolved couplings get a NaN placeholder (skipped = True)
        tmpl = solved[min(solved)]
        results = [solved[i] if i in solved else _full_placeholder(tmpl, i, cg[i]) for i in range(len(cg))]
        if GRID_ADAPTIVE:
            np.save(os.path.join(out, f"r_grid_{ts}.npy"), r_m / km2invmev)
        np.save(f_res, np.array(results, dtype=object))
        print(f"  [full] {ts}: saved results_{ts}.npy  ({time.time()-t0:.1f}s)")


# reference case -> output-file suffix ('ann' keeps the name 'trap')
_REF_CASE_SUFFIX = {"ann": "trap", "scatloss": "scatloss",
                    "scatloss_tr": "scatloss_tr", "scatabs": "scatabs"}
_REF_CASE_LABEL = {"ann": "Reference annihilation",
                   "scatloss": "Reference isoenergetic scattering",
                   "scatloss_tr": "Reference isoenergetic transport",
                   "scatabs": "Reference scattering"}


def _reference_cases(cfg):
    cases = tuple(getattr(cfg, "reference_cases", REFERENCE_CASES))
    bad = [c for c in cases if c not in _REF_CASE_SUFFIX]
    if bad:
        raise SystemExit(f"unknown reference_cases {bad}: use {list(_REF_CASE_SUFFIX)}")
    return cases


def run_transport_reference(cfg, dirs, grids, force=False):
    """Particle-independent reference sweeps, cases from cfg.reference_cases:
      'ann'         : production + annihilation only (F=1), scattering off.
      'scatloss'    : pure loss at the isoenergetic TOTAL out-scatter rate  (_total_elastic).
      'scatloss_tr' : pure loss at the isoenergetic TRANSPORT rate          (_transport_elastic).
      'scatabs'     : pure loss at the non-isoenergetic absorption rate     (_absorption).
    Saves one L_[N_g, N_r] per case and mass, L_<tag>_<suffix>.npy (per particle)."""
    cases = _reference_cases(cfg)
    for mc, mZ, p in zip(cfg.mchi_list, cfg.mphi_list, grids["p_prod"]):
        ts = tag(mc, mZ)
        out_files = {c: os.path.join(dirs["ref_transport"], f"L_{ts}_{_REF_CASE_SUFFIX[c]}.npy")
                     for c in cases}
        if not force and all(os.path.exists(f) for f in out_files.values()):
            continue
        t0 = time.time()
        prod = _load_sum(dirs["prod"], prod_channel_weights(cfg), ts, "gamma_em_{tag}_production.npy")
        # scattering opacities (native shells) of the cases that run, keyed by case
        _SC_FILE = {"scatloss": "gamma_sc_out_{tag}_total_elastic.npy",
                    "scatloss_tr": "gamma_sc_out_{tag}_transport_elastic.npy",
                    "scatabs": "gamma_sc_out_{tag}_absorption.npy"}
        sc_nat = {c: _load_scat_total(cfg, dirs, ts, _SC_FILE[c]) for c in cases if c in _SC_FILE}
        Tf = grids["T_interp"]
        cg = np.asarray(cfg.coupling_grid, float)

        def run_on(r_m, idx_std, ig_sel):
            """All selected cases on the radial grid r_m, for the couplings ig_sel: {case: L [N_sel, N_r_m]}."""
            g_m = _grids_on(grids, r_m, idx_std)
            prod_i = _interp_radial(prod, grids["r_native"], r_m, r_axis=1, T_interp=Tf)
            prod_i, _, _ = _apply_vacuum_cut(cfg, g_m, prod_i, None, None)
            zeros = np.zeros((len(r_m), len(p)))

            def _cut_scat(c):
                sc_i = _interp_radial(sc_nat[c], grids["r_native"], r_m, r_axis=0, T_interp=Tf)
                _, sc_i, _ = _apply_vacuum_cut(cfg, g_m, None, sc_i, None)
                return sc_i

            common = dict(
                r=r_m, p=p, mass=mc, mphi=mZ, kappa_ann_0=None,
                T_grid=g_m["T_fine"], coupling_grid=cg[ig_sel], g0=cfg.g0,
                coupling_power_m=cfg.coupling_power_m, **cfg.solver_kwargs,
            )
            pr = prod_i[ig_sel]
            feed = {"ann":         (zeros, zeros),
                    "scatloss":    (_cut_scat("scatloss") if "scatloss" in cases else None, zeros),
                    "scatloss_tr": (zeros, _cut_scat("scatloss_tr") if "scatloss_tr" in cases else None),
                    "scatabs":     (_cut_scat("scatabs") if "scatabs" in cases else None, zeros)}
            res = {}
            for c in cases:      # kappa_sc_0 / kappa_tr_0 carry the opacity each case uses
                ksc, ktr = feed[c]
                res.update(coupling_scan_reference_sweep(
                    Gamma_prod_0=pr, kappa_sc_0=ksc, kappa_tr_0=ktr, ref_cases=(c,), **common))
            return res

        # production grid -- standard r_fine, or (GRID_ADAPTIVE) the per-mass adaptive grid with
        # windows from every extinction the selected cases solve with
        extra = [sc_nat[c] for c in sc_nat]
        win = ([] if "ann" not in cases else [np.zeros_like(prod[0])]) + extra
        if GRID_ADAPTIVE:
            r_m, idx_std, _ = _adaptive_r_grid(cfg, grids, p, mc, prod, win, label=f"{ts} reference")
        else:
            r_m, idx_std = grids["r_fine"], np.arange(len(grids["r_fine"]))
        ig_all = np.arange(len(cg))
        res = run_on(r_m, idx_std, ig_all)
        n_in_m = int(idx_std[grids["n_in"]])
        if GRID_ADAPTIVE:
            np.save(os.path.join(dirs["ref_transport"], f"r_grid_{ts}.npy"), r_m / km2invmev)

        # grid convergence check -- couplings with a window, on the check grid
        if GRID_CHECK_REF:
            r_c, idx_c, cinfo = _adaptive_r_grid(cfg, grids, p, mc, prod, win,
                                                 dln_max=GRID_DLN_MAX / (2 if GRID_ADAPTIVE else 1),
                                                 label=f"{ts} reference check")
            ig_chk = np.where(cinfo["active_g"])[0]
            if ig_chk.size:
                res_c = run_on(r_c, idx_c, ig_chk)
                n_in_c = int(idx_c[grids["n_in"]])
                chk = {"g": cg[ig_chk], "n_r": len(r_m), "n_r_check": len(r_c)}
                for c in res:
                    L0 = res[c][ig_chk, n_in_m]
                    L1 = res_c[c][:, n_in_c]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        dL = np.abs(L1 - L0) / np.abs(L0)
                    chk[c] = dL
                    bad = np.where(dL > GRID_CHECK_TOL)[0]
                    print(f"  [grid check] {ts} {c}: max |dL/L| at r_nu = {np.nanmax(dL):.2e} over {len(ig_chk)} couplings"
                          + (f"  WARNING > {GRID_CHECK_TOL:g} at g = {np.array2string(cg[ig_chk][bad], precision=3)}"
                             if bad.size else ""))
                np.savez(os.path.join(dirs["ref_transport"], f"gridcheck_{ts}.npz"), **chk)

        res = {c: arr[:, idx_std] for c, arr in res.items()}    # saved on the standard nodes
        for c, arr in res.items():
            np.save(out_files[c], arr)
        saved = ", ".join(f"L_{ts}_{_REF_CASE_SUFFIX[c]}" for c in res)
        print(f"  [reference] {ts}: saved {saved}  ({time.time()-t0:.1f}s)")


# ===========================================================================
# STAGE 3: plots
# ===========================================================================
def plot_mass_axis(masses_pairs):
    """(masses, label, key) of the mass axis: m_chi if the run has a single m_Z' (and several m_chi),
    else m_Z'. masses_pairs: list of (m_chi, m_Z')."""
    mchi = np.array([a for a, _ in masses_pairs], float)
    mphi = np.array([b for _, b in masses_pairs], float)
    if len(np.unique(mphi)) == 1 and len(np.unique(mchi)) > 1:
        return mchi, r"Dark matter mass m$_\chi$ [MeV]", "mchi"
    return mphi, r"Mediator mass m$_\text{Z'}$ [MeV]", "mphi"


def _L_at_ns_full(out_dir, ts, n_in, key="L"):
    """L[coupling] at the neutrinosphere node from the saved results (per particle, MeV^2)."""
    results = np.load(os.path.join(out_dir, f"results_{ts}.npy"), allow_pickle=True)
    return np.array([res[key][n_in] for res in results])      # [N_g]


def _densify_logL_nan(g, L, n_fine=2000):
    """As _densify_L_in_g, but NaN = no data (merged runs): per row, pchip of log10 L over the
    finite positive samples only, NaN outside that row's own support (merge_and_plot_filled)."""
    from scipy.interpolate import PchipInterpolator
    lg = np.log10(g)
    g_fine = np.logspace(lg.min(), lg.max(), n_fine)
    lgf = np.log10(g_fine)
    out = np.full((L.shape[0], n_fine), np.nan)
    for i in range(L.shape[0]):
        row = L[i]
        good = np.isfinite(row) & (row > 0.0)
        if good.sum() < 2:
            continue
        vals = PchipInterpolator(lg[good], np.log10(row[good]), extrapolate=False)(lgf)
        out[i] = np.where(np.isfinite(vals), 10.0 ** vals, np.nan)
    return g_fine, out


def _bounds_faithful_nan(coupl, Z, Lref, n_fine_g=2000):
    """Excluded band per mass, faithful to the solved couplings: per mass, log-pchip of log L(log g)
    over its finite samples only (NaN = not solved / no data) and the crossings of L_ref in log g on
    that curve; no interpolation in mass before the crossing. Also the peak L and the coupling at it.
    Returns g_lo, g_hi, Lpeak, gpeak (NaN where L never reaches L_ref)."""
    g_fine, L_fine = _densify_logL_nan(coupl, Z, n_fine=n_fine_g)

    def _cross(gf, Lf):
        m = np.isfinite(Lf)
        if m.sum() < 2:
            return []
        gf, Lf = gf[m], Lf[m]
        s = Lf - Lref
        idx = np.where(np.diff(np.signbit(s)))[0]
        out = []
        for k in idx:
            x0, x1 = np.log10(gf[k]), np.log10(gf[k + 1])
            y0, y1 = s[k], s[k + 1]
            if y1 != y0:
                out.append(10.0 ** (x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0)))
        return out

    n_m = Z.shape[0]
    g_lo = np.full(n_m, np.nan); g_hi = np.full(n_m, np.nan)
    Lpeak = np.full(n_m, np.nan); gpeak = np.full(n_m, np.nan)
    for i in range(n_m):
        row = L_fine[i]
        if not np.isfinite(row).any():
            continue
        k = np.nanargmax(row)
        Lpeak[i] = row[k]; gpeak[i] = g_fine[k]
        gc = _cross(g_fine, row)
        if len(gc) >= 2:
            g_lo[i], g_hi[i] = min(gc), max(gc)
        elif len(gc) == 1:
            g_lo[i] = gc[0]
    return g_lo, g_hi, Lpeak, gpeak


F_DIFFUSION_MIN = 0.5      # diffusion curve drawn where the diffusive bins carry more than this share of L
_trapz = getattr(np, "trapezoid", None) or np.trapz      # np.trapz is removed in recent numpy


def F_diffusion(results, n_in, p, mass):
    """Share of the luminosity at the neutrinosphere node carried by momentum bins in a diffusion
    regime, per coupling:  INT dE E p^2 H_diffusion [diffusive bins] / INT dE E p^2 H_diffusion.
    NaN where the luminosity is zero or the coupling was not solved."""
    E = np.sqrt(p ** 2 + mass ** 2)
    out = []
    for d in results:
        H = np.asarray(d["H_diffusion"], float)[n_in]
        diff = np.asarray(d["regime"])[n_in] > 0
        w = H * E * p ** 2
        den = _trapz(w, E)
        num = _trapz(np.where(diff, w, 0.0), E)
        out.append(num / den if np.isfinite(den) and den != 0.0 else np.nan)
    return np.array(out, float)


def _merged_L_one(cfg_r, dirs_r, kind, mc, mZ, n_in, key="L", p_of=None):
    """(g, L_tot [erg/s]) of one mass from one run, or (None, None) if absent. kind 'vef' (full VEF
    results, quantity key) or a reference suffix ('trap', 'scatabs', ...). Couplings from the
    result dicts ('g'), else the run's grid. key 'L_diffusion': only where F_diffusion > F_DIFFUSION_MIN
    (NaN elsewhere); key 'F_diffusion': the share itself (needs p_of, the momentum grid of a mass)."""
    ts = tag(mc, mZ)
    cg = np.asarray(cfg_r.coupling_grid, float)
    if kind == "vef":
        f = os.path.join(dirs_r["full_DM"], f"results_{ts}.npy")
        if not os.path.exists(f):
            return None, None
        res = list(np.load(f, allow_pickle=True))
        g = (np.array([float(d["g"]) for d in res]) if all(isinstance(d, dict) and "g" in d for d in res)
             else cg)
        if key == "F_diffusion":
            L = F_diffusion(res, n_in, p_of(mc, mZ), mc)
        else:
            L = 2.0 * np.asarray([d[key][n_in] for d in res], float) * _L_TO_ERGS
        if key == "L_diffusion":
            # only where the luminosity at the neutrinosphere is mostly diffusive
            Fd = F_diffusion(res, n_in, p_of(mc, mZ), mc)
            L = np.where(Fd > F_DIFFUSION_MIN, L, np.nan)
    else:
        f = os.path.join(dirs_r["ref_transport"], f"L_{ts}_{kind}.npy")
        if not os.path.exists(f):
            return None, None
        L = 2.0 * np.load(f)[:, n_in] * _L_TO_ERGS
        g = cg
    if len(g) != len(L):
        print(f"  [plot] {f}: {len(L)} couplings in the results vs {len(g)} in its config, skipped")
        return None, None
    return g, np.asarray(L, float)


def _merged_runs(cfg, extra_configs):
    """This run's (m_chi, m_Z') pairs plus those of the extra runs, and the extra runs' (cfg, dirs)."""
    extras = []
    for pth in extra_configs:
        ce = load_config(pth)
        extras.append((ce, case_dirs(ce, FULL_BRACKET)))
        if getattr(ce, "model", None) != getattr(cfg, "model", None):
            print(f"  [plot] warning: extra run '{ce.case_name}' uses model={getattr(ce, 'model', None)} "
                  f"!= {getattr(cfg, 'model', None)}")
    pairs = [(float(a), float(b)) for a, b in zip(cfg.mchi_list, cfg.mphi_list)]
    have = {tag(a, b) for a, b in pairs}
    for ce, _ in extras:
        for a, b in zip(ce.mchi_list, ce.mphi_list):
            if tag(a, b) not in have:
                have.add(tag(a, b)); pairs.append((float(a), float(b)))
    return pairs, extras


def _load_merged(cfg, dirs, extras, pairs, kind, n_in, key="L", p_of=None):
    """(union coupling grid, L_tot [n_mass, n_g] with NaN holes) merged BY COUPLING VALUE over this
    run and the extra runs (extra runs override/extend), or (None, None) without any data."""
    per, any_data = [], False
    for mc, mZ in pairs:
        acc = {}
        for c_, d_ in [(cfg, dirs)] + extras:
            g1, L1 = _merged_L_one(c_, d_, kind, mc, mZ, n_in, key, p_of)
            if g1 is not None:
                any_data = True
                acc.update({float(a): float(b) for a, b in zip(g1, L1)})
        per.append(acc)
    if not any_data:
        return None, None
    cu = np.unique(np.concatenate([np.array(sorted(a)) for a in per if a]))
    Z = np.full((len(per), len(cu)), np.nan)
    for i, acc in enumerate(per):
        if acc:
            gs = np.array(sorted(acc))
            Z[i, np.searchsorted(cu, gs)] = [acc[x] for x in gs]
    return cu, Z


def make_bound_plot(cfg, dirs, grids, extra_configs=(), n_fine_m=200):
    """Excluded band in the (mass, coupling) plane: L_tot = 2 L_chi at r_nu crossed with L_ref per
    mass (_bounds_faithful_nan), the full VEF band filled, the reference cases as lines, and the
    cfg.overlays curves (CSV with columns mass, coupling) in grey. Bound tables (mchi, mphi, g_lo,
    g_hi; for the full VEF also F_diffusion_g_hi, the diffusive share of L(r_nu) at g_hi) per kind
    as .csv/.npy. With extra runs, every mass is merged by coupling value and the
    files get '_merged'."""
    n_in = grids["n_in"]
    Lref = cfg.reference_luminosity
    pairs, extras = _merged_runs(cfg, extra_configs)
    merged = bool(extras)
    masses, xlab, mkey = plot_mass_axis(pairs)
    pdir = dirs["full_plots"] if cfg.mode == "full" else dirs["ref_plots"]
    pmode = getattr(cfg, "production_mode", "full")
    sfx = "_merged" if merged else ""

    kinds = ([("vef", "black", "-", "Full VEF")] if cfg.mode == "full" else [])
    styles = [("darkblue", "--"), ("tab:green", "-."), ("tab:olive", ":"), ("lightblue", ":")]
    for (c, (col, ls)) in zip(_reference_cases(cfg), styles):
        kinds.append((_REF_CASE_SUFFIX[c], col, ls, _REF_CASE_LABEL[c]))

    fig, ax = plt.subplots(1, 1, figsize=(4.2, 4))
    for ov in getattr(cfg, "overlays", []):
        path = ov["path"] if os.path.isabs(ov["path"]) else os.path.join(cfg.data_dir, ov["path"])
        if os.path.exists(path):
            d = pd.read_csv(path, names=["mass", "coupling"])
            ax.plot(d["mass"], d["coupling"], label=ov.get("label"), ls=ov.get("style", "-"), c="gray")
        else:
            print(f"  [plot] overlay not found, skipping: {path}")

    handles = []
    g_all = np.asarray(cfg.coupling_grid, float)
    for kind, color, ls, label in kinds:
        cu, Zc = _load_merged(cfg, dirs, extras, pairs, kind, n_in)
        if Zc is None:
            continue
        g_all = np.union1d(g_all, cu)
        g_lo, g_hi, Lpeak, gpeak = _bounds_faithful_nan(cu, Zc, Lref)

        order = np.argsort(masses)
        m_all, lo_all, hi_all = masses[order], g_lo[order], g_hi[order]
        Lp_all, gp_all = Lpeak[order], gpeak[order]
        ok_all = np.isfinite(lo_all) & np.isfinite(hi_all)

        # bound table (solved masses only, no closing nodes)
        mc_ok = np.array([q[0] for q in pairs], float)[order][ok_all]
        mz_ok = np.array([q[1] for q in pairs], float)[order][ok_all]
        cols = ["mchi", "mphi", "g_lo", "g_hi"]
        tbl = np.column_stack([mc_ok, mz_ok, lo_all[ok_all], hi_all[ok_all]])
        if kind == "vef":
            # share of L(r_nu) in diffusive bins at g_hi, linear in log g between the solved couplings
            cF, ZF = _load_merged(cfg, dirs, extras, pairs, "vef", n_in, "F_diffusion", grids["p_of"])
            F_hi = np.full(len(pairs), np.nan)
            for i in range(len(pairs)):
                okF = np.isfinite(ZF[i])
                if np.isfinite(g_hi[i]) and okF.sum() >= 2:
                    F_hi[i] = np.interp(np.log(g_hi[i]), np.log(cF[okF]), ZF[i][okF])
                if np.isfinite(g_hi[i]):
                    print(f"  [plot] m_chi = {pairs[i][0]:g}, m_Z' = {pairs[i][1]:g} MeV: diffusive share of "
                          f"L(r_nu) per coupling " + ", ".join(f"{a:.2e}: {b:.2f}" for a, b in zip(cF, ZF[i])
                                                               if np.isfinite(b))
                          + f";  at g_hi: {F_hi[i]:.2f}")
            tbl = np.column_stack([tbl, F_hi[order][ok_all]])
            cols.append("F_diffusion_g_hi")
        stem = f"bounds_{cfg.case_name}_{kind}_{pmode}{sfx}"
        np.save(os.path.join(pdir, stem + ".npy"), tbl)
        pd.DataFrame(tbl, columns=cols).to_csv(os.path.join(pdir, stem + ".csv"), index=False)
        if not ok_all.any():
            print(f"  [plot] {kind}: L never reaches L_ref at any mass, no band")
            continue
        m, lo, hi = m_all[ok_all], lo_all[ok_all], hi_all[ok_all]

        # close the band where it pinches shut: between a constrained mass a and an unconstrained
        # neighbour b, at the mass where the peak luminosity equals L_ref (log interpolation)
        def _node(ia, ib):
            la, lb = np.log10(m_all[ia]), np.log10(m_all[ib])
            lpa, lpb = np.log10(Lp_all[ia]), np.log10(Lp_all[ib])
            if not (np.isfinite(lpa) and np.isfinite(lpb)) or lpb == lpa:
                return None
            f = min(max((np.log10(Lref) - lpa) / (lpb - lpa), 0.0), 1.0)
            lgc = (np.log10(gp_all[ia]) + f * (np.log10(gp_all[ib]) - np.log10(gp_all[ia]))
                   if np.isfinite(gp_all[ib]) else np.log10(gp_all[ia]))
            return 10.0 ** (la + f * (lb - la)), 10.0 ** lgc

        idx_ok = np.where(ok_all)[0]
        add = []
        if idx_ok[-1] + 1 < len(m_all) and not ok_all[idx_ok[-1] + 1]:
            add.append(_node(idx_ok[-1], idx_ok[-1] + 1))
        if idx_ok[0] - 1 >= 0 and not ok_all[idx_ok[0] - 1]:
            add.append(_node(idx_ok[0], idx_ok[0] - 1))
        add = [a for a in add if a]
        if add:
            m  = np.append(m,  [a[0] for a in add])
            lo = np.append(lo, [a[1] for a in add])      # lo == hi at a node -> pinch to a point
            hi = np.append(hi, [a[1] for a in add])
            o = np.argsort(m, kind="stable"); m, lo, hi = m[o], lo[o], hi[o]
            keep = np.r_[True, np.diff(m) > 0]; m, lo, hi = m[keep], lo[keep], hi[keep]

        if m.size >= 2:
            lm = np.log10(m)
            mf = np.logspace(lm.min(), lm.max(), n_fine_m)
            lo_f = 10.0 ** PchipInterpolator(lm, np.log10(lo))(np.log10(mf))
            hi_f = 10.0 ** PchipInterpolator(lm, np.log10(hi))(np.log10(mf))
            hi_f = np.maximum(hi_f, lo_f)          # guard against pchip overshoot at the pinch
        else:
            mf, lo_f, hi_f = m, lo, hi

        if kind == "vef":                          # current-data bound: solid and filled
            ax.fill_between(mf, lo_f, hi_f, color=(0.75, 0.75, 0.75), alpha=0.85, lw=0, zorder=5)
        ax.plot(mf, lo_f, color=color, ls=ls, lw=1.5, zorder=6)
        ax.plot(mf, hi_f, color=color, ls=ls, lw=1.5, zorder=6)
        handles.append(Line2D([0], [0], color=color, ls=ls, lw=1.5, label=label))

    ax.set_xlabel(xlab)
    ax.set_ylabel(r"Coupling g=$\sqrt{\rm{g}_\nu \rm{g}_\chi}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0,), numticks=20))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=(0.2, 0.4, 0.6, 0.8), numticks=100))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    if masses.min() < masses.max():
        ax.set_xlim(masses.min(), masses.max())
    else:                                      # a single mass: a decade around it
        ax.set_xlim(masses.min() / np.sqrt(10.0), masses.min() * np.sqrt(10.0))
    ax.set_ylim(g_all.min(), g_all.max())
    for axis in (ax.xaxis, ax.yaxis):          # ticks and frame above the filled band
        axis.set_zorder(10)
    for sp in ax.spines.values():
        sp.set_zorder(10)
    if handles or getattr(cfg, "overlays", []):
        ax.legend(handles=handles + [h for h in ax.get_lines() if h.get_label() and not h.get_label().startswith("_")],
                  fontsize=7, loc="lower left").set_zorder(11)
    fig.tight_layout()
    base = os.path.join(pdir, f"mass_vs_coupling_{cfg.case_name}_{cfg.mode}_{pmode}{sfx}")
    fig.savefig(base + ".png", dpi=600)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print(f"  [plot] saved {base}.png/.pdf and the bound tables in {pdir}")


def make_luminosity_mosaic(cfg, dirs, grids, extra_configs=()):
    """L_tot = 2 L_chi at r_nu against the coupling, one panel per mass (a single panel with the legend
    inside when there is one mass): full VEF (L), full VEF with
    the diffusion post-processing (L_diffusion, drawn only at the couplings where the diffusive momentum
    bins carry more than F_DIFFUSION_MIN of the luminosity at the neutrinosphere), the reference cases
    on disk, and L_ref. With extra
    runs, every mass is merged by coupling value."""
    n_in = grids["n_in"]
    pairs, extras = _merged_runs(cfg, extra_configs)
    order = np.argsort([q[0] if plot_mass_axis(pairs)[2] == "mchi" else q[1] for q in pairs])
    pairs = [pairs[i] for i in order]
    N = len(pairs)
    ncol = int(np.ceil(np.sqrt(N)))
    nrow = int(np.ceil(N / ncol))

    curves = []
    if cfg.mode == "full":
        curves += [("vef", "L", "Full VEF", "k", "-"),
                   ("vef", "L_diffusion", "Full VEF + diffusion", "tab:purple", (0, (4, 2)))]
    styles = [("tab:blue", "--"), ("tab:green", "-."), ("tab:olive", ":"), ("tab:red", "--")]
    for c, (col, ls) in zip(_reference_cases(cfg), styles):
        curves.append((_REF_CASE_SUFFIX[c], "L", _REF_CASE_LABEL[c], col, ls))
    data = {(kind, key): _load_merged(cfg, dirs, extras, pairs, kind, n_in, key, grids["p_of"])
            for kind, key, *_ in curves}

    # lower y limit of the single panel: the smallest luminosity computed (the mosaic keeps 1e51)
    _vals = [Z[np.isfinite(Z) & (Z > 0)] for _, Z in data.values() if Z is not None]
    _vals = np.concatenate(_vals) if _vals else np.array([])
    y_min = float(_vals.min()) if _vals.size else 1e51

    single = N == 1                          # one mass: a single panel, legend inside
    if single:
        fig, ax0 = plt.subplots(1, 1, figsize=(5, 4))
        axes = [[ax0]]
    else:
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow),
                                 squeeze=False, sharex=True, sharey=True)
    for idx, (mc, mZ) in enumerate(pairs):
        ax = axes[idx // ncol][idx % ncol]
        ax.axhline(cfg.reference_luminosity, c="0.4", ls="--", lw=1.0)
        for kind, key, lab, col, ls in curves:
            cu, Z = data[(kind, key)]
            if Z is None:
                continue
            ok = np.isfinite(Z[idx]) & (Z[idx] > 0)
            if not ok.any():
                continue
            if key == "L_diffusion":         # diffusive couplings only: gaps break the line, markers
                ax.plot(cu, np.where(ok, Z[idx], np.nan), color=col, ls=ls, lw=1.8, marker="o", ms=3,
                        label=lab)
            else:
                ax.plot(cu[ok], Z[idx][ok], color=col, ls=ls, lw=1.8, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(y_min if single else 1e51, 1e57)
        if not single:
            ax.set_title(rf"m$_\chi={mc:g}$ MeV, m$_\text{{Z'}}={mZ:g}$ MeV", fontsize=9)
    gx = np.concatenate([d[0] for d in data.values() if d[0] is not None] or [np.asarray(cfg.coupling_grid)])
    axes[0][0].set_xlim(gx.min(), gx.max())
    for j in range(N, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    for i in range(nrow):
        axes[i][0].set_ylabel("Luminosity [erg/s]")
    for j in range(ncol):
        axes[nrow - 1][j].set_xlabel("Coupling g")
    handles = [Line2D([0], [0], color=col, ls=ls, lw=1.8, label=lab,
                      marker="o" if key == "L_diffusion" else None, ms=3)
               for kind, key, lab, col, ls in curves
               if data[(kind, key)][1] is not None and np.isfinite(data[(kind, key)][1]).any()]
    handles.append(Line2D([0], [0], color="0.4", ls="--", lw=1.0, label=r"L$_\text{ref}$"))
    if single:
        mc, mZ = pairs[0]
        axes[0][0].legend(handles=handles, loc="lower center", fontsize=9,
                          title=rf"m$_\chi={mc:g}$ MeV, m$_\text{{Z'}}={mZ:g}$ MeV", title_fontsize=9)
        fig.tight_layout()
    else:
        fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 4),
                   fontsize=10, frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=[0, 0, 1, 0.94])
    pdir = dirs["full_plots"] if cfg.mode == "full" else dirs["ref_plots"]
    pmode = getattr(cfg, "production_mode", "full")
    base = os.path.join(pdir, f"luminosity_vs_coupling_{cfg.case_name}_{cfg.mode}_{pmode}"
                        + ("_merged" if extras else ""))
    fig.savefig(base + ".png", dpi=300)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print(f"  [plot] saved {base}.png/.pdf")


# ===========================================================================
# orchestration
# ===========================================================================
def main():
    global FULL_BRACKET
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=("full", "full_bracketed", "reference"), default=None,
                    help="override cfg.mode (default 'full'): full VEF at every coupling, full VEF near the "
                         "bounds only (starting from the reference sweeps), or the reference sweeps only")
    ap.add_argument("--signal-dir", default=None,
                    help="neutrino signal folder (default: cfg.signal_dirs[cfg.model])")
    ap.add_argument("--nusphere-dir", default=None,
                    help="folder of neutrinosphere_from_signal.py, if not importable")
    ap.add_argument("--force-rates", action="store_true")
    ap.add_argument("--force-transport", action="store_true")
    ap.add_argument("--extra-config", nargs="*", default=None,
                    help="config(s) of extra runs (more couplings / masses), merged into the plots and bound "
                         "tables by coupling value; default: cfg.extra_configs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.mode = args.mode or getattr(cfg, "mode", "full")       # in memory only
    if cfg.mode not in ("full", "full_bracketed", "reference"):
        raise SystemExit(f"unknown mode {cfg.mode!r}: use 'full', 'full_bracketed' or 'reference'")
    if cfg.mode == "full_bracketed":
        cfg.mode, FULL_BRACKET = "full", True
    _reference_cases(cfg)                                       # validate early
    extra_configs = (list(getattr(cfg, "extra_configs", []) or []) if args.extra_config is None
                     else list(args.extra_config))

    # numerical settings, recorded in the fingerprint and the snapshot (config file not modified)
    cfg.rate_interp, cfg.chi_cell = RATE_INTERP, CHI_CELL
    cfg.grid_dtau_min, cfg.grid_tau_thick = GRID_DTAU_MIN, GRID_TAU_THICK
    cfg.grid_dln_max, cfg.grid_n_aux = GRID_DLN_MAX, GRID_N_AUX
    cfg.grid_adaptive, cfg.transport_version = GRID_ADAPTIVE, TRANSPORT_VERSION

    # reference radius and luminosity (thermal spectral fit), and the vacuum cut beyond it
    if args.nusphere_dir:
        sys.path.insert(0, args.nusphere_dir)
    import neutrinosphere_from_signal as NS
    ref = NS.reference_values(cfg, fit="thermal", signal_dir=args.signal_dir)
    cfg.r_ns_km = float(ref["r_ref_km"])
    cfg.reference_luminosity = float(ref["L_ref_erg_s"])
    cfg.r_cut_offset_km = R_CUT_OFFSET_KM
    cfg.r_cut_km = round(cfg.r_ns_km + R_CUT_OFFSET_KM, 6)

    dirs  = case_dirs(cfg, FULL_BRACKET)
    grids = build_grids(cfg)
    mode_root = dirs["full_root"] if cfg.mode == "full" else dirs["ref_root"]
    snap = {"mode": "full_bracketed" if FULL_BRACKET else cfg.mode,
            "n_in": grids["n_in"],
            "r_ns_km_used": cfg.r_ns_km, "r_ns_snapped_km": grids["r_ns_snapped"],
            "reference_luminosity_used": cfg.reference_luminosity,
            "r_cut_km": cfg.r_cut_km, "r_cut_offset_km": cfg.r_cut_offset_km,
            "reference_cases": _reference_cases(cfg),
            "rate_interp": cfg.rate_interp, "chi_cell": cfg.chi_cell,
            "grid_dtau_min": cfg.grid_dtau_min, "grid_tau_thick": cfg.grid_tau_thick,
            "grid_dln_max": cfg.grid_dln_max, "grid_n_aux": cfg.grid_n_aux,
            "grid_adaptive": cfg.grid_adaptive, "transport_version": cfg.transport_version,
            "grid_check_ref": GRID_CHECK_REF, "full_grid_check": FULL_GRID_CHECK,
            "grid_check_tol": GRID_CHECK_TOL}
    snap.update({"nu_convention": ref["convention"], "signal_t": ref["t"]})
    os.makedirs(mode_root, exist_ok=True)
    snapshot_config(args.config, {"root": mode_root}, snap)
    print(f"[{cfg.case_name}] model={cfg.model} mode={snap['mode']}  "
          f"r_nu {cfg.r_ns_km:.3f} km -> node {grids['n_in']} ({grids['r_ns_snapped']:.3f} km)  "
          f"L_ref {cfg.reference_luminosity:.4e} erg/s  r_cut {cfg.r_cut_km:.3f} km")
    i_cut = int(np.argmin(np.abs(grids["r_fine"] / km2invmev - cfg.r_cut_km)))
    if i_cut - grids["n_in"] < 3:
        print(f"  WARNING: only {i_cut - grids['n_in']} node(s) between r_nu and the vacuum cut")

    # STAGE 1 -- rates
    _t = time.time()
    fingerprint_guard(os.path.join(dirs["root"], "rates"), cfg, RATES_FP_KEYS, args.force_rates, "rates/")
    compute_production_rates(cfg, dirs, grids, force=args.force_rates)
    compute_scattering_rates(cfg, dirs, grids, force=args.force_rates)
    t_rates = time.time() - _t

    # STAGE 2 -- transport
    _t = time.time()
    if cfg.mode == "reference" or FULL_BRACKET:     # full_bracketed starts from the reference sweeps
        os.makedirs(dirs["ref_root"], exist_ok=True)
        fingerprint_guard(dirs["ref_root"], cfg, TRANSPORT_FP_KEYS,
                          args.force_transport and cfg.mode == "reference", "reference/")
        run_transport_reference(cfg, dirs, grids, force=args.force_transport and cfg.mode == "reference")
    if cfg.mode == "full":
        fingerprint_guard(dirs["full_root"], cfg, TRANSPORT_FP_KEYS, args.force_transport,
                          "full_bracketed/" if FULL_BRACKET else "full/")
        run_transport_full(cfg, dirs, grids, force=args.force_transport)
    t_transport = time.time() - _t

    # STAGE 3 -- plots
    _t = time.time()
    make_bound_plot(cfg, dirs, grids, extra_configs)
    make_luminosity_mosaic(cfg, dirs, grids, extra_configs)
    t_plot = time.time() - _t

    tot = max(t_rates + t_transport + t_plot, 1e-9)
    print(f"\n[timing] rates {t_rates:7.1f}s ({100*t_rates/tot:4.1f}%)  "
          f"transport {t_transport:7.1f}s ({100*t_transport/tot:4.1f}%)  "
          f"plot {t_plot:5.1f}s ({100*t_plot/tot:4.1f}%)")


if __name__ == "__main__":
    main()
