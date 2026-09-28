"""
Driver for the DM / Z' luminosity pipeline.

    python driver.py --config config.py [--force-rates] [--force-transport] [--force-plot]

STRUCTURE
    - config loading + snapshot into the case folder
    - the full case directory tree
    - radial + momentum grid construction
    - r_ns_km -> n_in snapping (echoed back into the snapshot)
    - mChi..._mZ... filename convention (writer == reader, guaranteed)
    - skip-if-exists at every stage, with --force overrides
    - stage flow: rates -> transport -> plot, and the full/reference split

STAGES
    - compute_production_rates() / compute_scattering_rates(): real vegas kernels
      from rates_v4 (Gamma_tilde_offshell for production, the elastic
      Gamma_tilde_vec_vegas_sc_tvar_elastic_both for scattering).
    - Scattering is particle-independent: the chi/chibar x nu/nubar cross sections
      are all equal, so a single chi scatters off the whole neutrino background and
      chibar has the identical opacity. The independent rates (5 normally; 4 when
      zero_mu_numu) are computed once via scat_total_weights and summed across both
      sign folders. Full transport therefore runs ONCE for chi, and the
      two-species factor of 2 is applied in the plot -- exactly as in the reference.
    - run_transport_full(): the VEF scan (transport_v4.coupling_scan).
    - run_transport_reference(): the reference sweep (coupling_scan_reference_sweep),
      cases selected by REFERENCE_CASES in transport_v4.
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
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d, make_interp_spline
import matplotlib.ticker as mticker
from matplotlib import rcParams

rcParams.update({'font.size': 12,'font.family':'serif'})
rcParams["savefig.dpi"] = 200
rcParams["figure.dpi"] = 200
rcParams["axes.labelsize"] = 12 #22
rcParams["xtick.labelsize"] = 12 #16
rcParams["ytick.labelsize"] = 12 #16
plt.rcParams['xtick.major.width'] = 1.2
plt.rcParams['ytick.major.width'] = 1.2
plt.rcParams['xtick.minor.width'] = 1
plt.rcParams['ytick.minor.width'] = 1

plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'


from rates_v5 import (
    compute_production_rates,
    compute_scattering_rates,
    tag,
    PROD_CHANNELS,
    SCAT_CHANNELS,
    prod_channel_weights,
    scat_channel_weights,
    scat_total_weights,
)

from transport_v5 import (
    coupling_scan,
    coupling_scan_reference_sweep,
    REFERENCE_CASES,
)

# --- units ------------------------------------------------------------------
km2invmev = 5.1e15
erg2MeV   = 6.2415e5
invs2MeV  = 1.0 / (1.5e24) * 1e3


# ===========================================================================
# config + case folder
# ===========================================================================
def load_config(path):
    spec = importlib.util.spec_from_file_location("case_config", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    assert len(cfg.mchi_list) == len(cfg.mphi_list), "mchi_list and mphi_list must match length"
    return cfg


def case_dirs(cfg):
    """Build the folder tree and return the paths dict.
    The root is auto-suffixed with production_mode ('full'/'fit') so re-running
    the same case with a different rate method lands in a separate folder and
    can never overwrite the other."""
    pmode = getattr(cfg, "production_mode", "full")
    sig = "__zeronumu" if getattr(cfg, "zero_mu_numu", False) else ""
    root = os.path.join("results", f"{cfg.case_name}__{pmode}{sig}")
    d = {
        "root":          root,
        "prod":          os.path.join(root, "rates", "production"),
        "scat_DM":       os.path.join(root, "rates", "scattering", "DM"),
        "scat_antiDM":   os.path.join(root, "rates", "scattering", "antiDM"),
        "full_DM":       os.path.join(root, "full", "transport", "DM"),
        "full_antiDM":   os.path.join(root, "full", "transport", "antiDM"),
        "full_plots":    os.path.join(root, "full", "plots"),
        "ref_transport": os.path.join(root, "reference", "transport"),
        "ref_plots":     os.path.join(root, "reference", "plots"),
    }
    for p in d.values():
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

    # back to no clustering around the vacuum cut since the discontinuity was due to the boundary condition
    r_fine = np.geomspace(r_min, r_max, n_zones + 1) * km2invmev
    
    # if not cfg.vacuum_beyond_rcut:
    #     r_fine = np.geomspace(r_min, r_max, n_zones + 1) * km2invmev
    # else:
    #     r_base = np.geomspace(r_min, r_max, n_zones + 1) * km2invmev
    #     r_cluster = np.linspace(cfg.r_cut_km-5,cfg.r_cut_km+5,50) * km2invmev
    #     r_fine = np.unique(np.concatenate([r_base,r_cluster]))
    #print("len of r fine: ", len(r_fine))
    #print("r fine grid: ", r_fine/km2invmev)
    T_fine = T_interp(r_fine / km2invmev)
    
    
    # r_ns_km -> nearest node
    n_in = int(np.argmin(np.abs(r_fine / km2invmev - cfg.r_ns_km)))
    r_ns_snapped = r_fine[n_in] / km2invmev

    # per-mass momentum grids (prod uses 25T, scat uses 10T upper bound)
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
                p_prod=p_prod, p_scat=p_scat)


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
TRANSPORT_FP_KEYS = RATES_FP_KEYS + ["r_cut_km", "vacuum_beyond_rcut", "r_ns_km",
                                     "coupling_power_n", "coupling_power_m"]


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
# STAGE 1: rates  -> compute_production_rates / compute_scattering_rates
#          are imported from rates.py (unified rate engine).
# ===========================================================================


# ===========================================================================
# STAGE 2: transport
# ===========================================================================
def _interp_radial(gamma, r_native, r_fine, r_axis):
    """Log-linear interpolation in radius onto the fine grid (floor->0, clip>=0).
    Ported from run_transport; scattering now shares the production momentum grid,
    so BOTH prod [N_g,N_r,N_p] (r_axis=1) and scat [N_r,N_p] (r_axis=0) interpolate
    in radius only."""
    floor = 1e-300
    gamma = np.nan_to_num(gamma, nan=0.0, posinf=0.0, neginf=0.0)   # never feed inf/nan to log
    log_i = make_interp_spline(r_native, np.log(np.maximum(gamma, floor)), axis=r_axis, k=1)
    out = np.exp(log_i(r_fine))
    out = np.where(out <= floor * 1.0001, 0.0, out)
    return np.maximum(out, 0.0)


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
    """Zero all rates beyond r_cut when vacuum_beyond_rcut, else leave to 100 km."""
    if not cfg.vacuum_beyond_rcut:
        return prod_int, sc_int, tr_int
    mask = grids["r_fine"] > cfg.r_cut_km * km2invmev
    prod_int[:, mask, :] = 0.0
    if sc_int is not None:
        sc_int[mask, :] = 0.0
        tr_int[mask, :] = 0.0
    return prod_int, sc_int, tr_int


def run_transport_full(cfg, dirs, grids, force=False):
    """Full VEF scan, run ONCE for chi. chibar is identical (all four chi/chibar x
    nu/nubar scattering cross sections are equal, and production/annihilation are
    particle-symmetric), so the two-species factor of 2 is applied in the plot,
    exactly as in the reference. Saves the `results` list-of-dicts from
    coupling_scan (L_live, L (no_app), regime, spheres, ...) per mass to full_DM."""
    import time
    out = dirs["full_DM"]
    print(" Running VEF [full]")
    for mc, mZ, p in zip(cfg.mchi_list, cfg.mphi_list, grids["p_prod"]):
        ts = tag(mc, mZ)
        f_res = os.path.join(out, f"results_{ts}.npy")
        if not force and os.path.exists(f_res):
            print(f"Skipped, luminosity already done for mZ={mZ:.1f}")
            continue
        t0 = time.time()
        # production (weighted flavour sum) [N_g, N_r, N_p]; scattering [N_r, N_p]
        prod = _load_sum(dirs["prod"], prod_channel_weights(cfg), ts, "gamma_em_{tag}_production.npy")
        #ann = _load_sum(dirs["prod"], prod_channel_weights(cfg), ts, "gamma_abs_{tag}_annihilation.npy")
        sc   = _load_scat_total(cfg, dirs, ts, "gamma_sc_out_{tag}_total_elastic.npy")
        tr   = _load_scat_total(cfg, dirs, ts, "gamma_sc_out_{tag}_transport_elastic.npy")

        prod_i = _interp_radial(prod, grids["r_native"], grids["r_fine"], r_axis=1)
        sc_i   = _interp_radial(sc,   grids["r_native"], grids["r_fine"], r_axis=0)
        tr_i   = _interp_radial(tr,   grids["r_native"], grids["r_fine"], r_axis=0)
        prod_i, sc_i, tr_i = _apply_vacuum_cut(cfg, grids, prod_i, sc_i, tr_i)
        #ann_i = _interp_radial(ann, grids["r_native"], grids["r_fine"], r_axis=1)

        results = coupling_scan(
            r=grids["r_fine"], p=p, mass=mc, mphi=mZ,
            Gamma_prod_0=prod_i, kappa_ann_0=None,      # detailed balance
            kappa_sc_0=sc_i, kappa_tr_0=tr_i,
            T_grid=grids["T_fine"], coupling_grid=cfg.coupling_grid, g0=cfg.g0,
            coupling_power_n=cfg.coupling_power_n, coupling_power_m=cfg.coupling_power_m,
            r_NS_idx=grids["n_in"], r_cut=(cfg.r_cut_km * km2invmev if getattr(cfg, 'vacuum_beyond_rcut', False) else None),
            compute_spheres=True,
            **cfg.solver_kwargs,
        )[0]                                            # keep the results list-of-dicts
        np.save(f_res, np.array(results, dtype=object))
        print(f"  [full] mZ={mZ:.1f} saved results_{ts}  ({time.time()-t0:.1f}s)")


# reference-case -> output-file suffix. 'ann' keeps the legacy 'trap' name so
# the existing plotters (which load L_{ts}_trap.npy) are unaffected.
_REF_CASE_SUFFIX = {"ann": "trap", "scatloss": "scatloss",
                    "scatloss_tr": "scatloss_tr", "scatabs": "scatabs"}


def run_transport_reference(cfg, dirs, grids, force=False):
    """Particle-independent reference sweep. Cases selected by REFERENCE_CASES:
      'ann'         : production + annihilation only (F=1), scattering off.
      'scatloss'    : pure loss at the iso TOTAL out-scatter rate  (_total_elastic).
      'scatloss_tr' : pure loss at the iso TRANSPORT rate          (_transport_elastic).
      'scatabs'     : pure loss at the NON-iso absorption rate     (_absorption).
    Each scattering case is a separate sweep call differing only in which opacity
    is fed; the transport-rate case feeds its opacity via kappa_tr_0 (the case uses
    phi_0 = kappa_tr_g), the others via kappa_sc_0 (phi_0 = kappa_sc_g). Saves one
    L_[N_g, N_r] per case; the 2x two-species factor lives in the plot. Scattering
    is particle-independent once summed over all sign channels."""
    import time
    valid = ("ann", "scatloss", "scatloss_tr", "scatabs")
    cases = tuple(c for c in REFERENCE_CASES if c in valid)
    for mc, mZ, p in zip(cfg.mchi_list, cfg.mphi_list, grids["p_prod"]):
        ts = tag(mc, mZ)
        out_files = {c: os.path.join(dirs["ref_transport"], f"L_{ts}_{_REF_CASE_SUFFIX[c]}.npy")
                     for c in cases}
        if not force and all(os.path.exists(f) for f in out_files.values()):
            continue
        t0 = time.time()
        prod = _load_sum(dirs["prod"], prod_channel_weights(cfg), ts, "gamma_em_{tag}_production.npy")
        
        prod_i = _interp_radial(prod, grids["r_native"], grids["r_fine"], r_axis=1)
        prod_i, _sc_dummy, _tr_dummy = _apply_vacuum_cut(cfg, grids, prod_i, None, None)

        #ann = _load_sum(dirs["prod"], prod_channel_weights(cfg), ts, "gamma_abs_{tag}_annihilation.npy")
        
        #ann_i = _interp_radial(ann, grids["r_native"], grids["r_fine"], r_axis=1)
                
        zeros = np.zeros((len(grids["r_fine"]), len(p)))

        def _load_cut_scat(suffix):
            sc = _load_scat_total(cfg, dirs, ts, suffix)
            sc_i = _interp_radial(sc, grids["r_native"], grids["r_fine"], r_axis=0)
            _p, sc_i, _ = _apply_vacuum_cut(cfg, grids, prod_i, sc_i, np.zeros_like(sc_i))
            return sc_i

        common = dict(
            r=grids["r_fine"], p=p, mass=mc, mphi=mZ,
            kappa_ann_0=None,
            T_grid=grids["T_fine"], coupling_grid=cfg.coupling_grid, g0=cfg.g0,
            coupling_power_n=cfg.coupling_power_n, coupling_power_m=cfg.coupling_power_m,
            r_NS_idx=grids["n_in"], **cfg.solver_kwargs,
        )

        res = {}
        # 'ann' : opacity-independent, scattering off
        if "ann" in cases:
            res.update(coupling_scan_reference_sweep(
                Gamma_prod_0=prod_i, kappa_sc_0=zeros, kappa_tr_0=zeros,
                ref_cases=("ann",), **common))
        # 'scatloss' : iso TOTAL opacity -> phi_0 = kappa_sc_g -> feed as kappa_sc_0
        if "scatloss" in cases:
            sc_tot_i = _load_cut_scat("gamma_sc_out_{tag}_total_elastic.npy")
            res.update(coupling_scan_reference_sweep(
                Gamma_prod_0=prod_i, kappa_sc_0=sc_tot_i, kappa_tr_0=zeros,
                ref_cases=("scatloss",), **common))
        # 'scatloss_tr' : iso TRANSPORT opacity -> phi_0 = kappa_tr_g -> feed as kappa_tr_0
        if "scatloss_tr" in cases:
            sc_tr_i = _load_cut_scat("gamma_sc_out_{tag}_transport_elastic.npy")
            res.update(coupling_scan_reference_sweep(
                Gamma_prod_0=prod_i, kappa_sc_0=zeros, kappa_tr_0=sc_tr_i,
                ref_cases=("scatloss_tr",), **common))
        # 'scatabs' : non-isoenergetic absorption opacity -> phi_0 = kappa_sc_g
        if "scatabs" in cases:
            sc_abs_i = _load_cut_scat("gamma_sc_out_{tag}_absorption.npy")
            res.update(coupling_scan_reference_sweep(
                Gamma_prod_0=prod_i, kappa_sc_0=sc_abs_i, kappa_tr_0=zeros,
                ref_cases=("scatabs",), **common))

        for c, arr in res.items():
            np.save(out_files[c], arr)
        saved = ", ".join(f"L_{ts}_{_REF_CASE_SUFFIX[c]}" for c in res)
        print(f"  [reference] mZ={mZ:.1f} saved {saved}  ({time.time()-t0:.1f}s)")


# ===========================================================================
# STAGE 3: plot
# ===========================================================================
_L_TO_ERGS = 1.0 / erg2MeV * 1.0 / invs2MeV
_RESKEY = {"live": "L_live", "no_app": "L"}     # channel -> results-dict key


def _L_at_ns_full(out_dir, ts, n_in, channel):
    """Stack the chosen channel over couplings from the saved results dict,
    return L[coupling] at the neutrinosphere index."""
    results = np.load(os.path.join(out_dir, f"results_{ts}.npy"), allow_pickle=True)
    key = _RESKEY[channel]
    L = np.array([res[key][n_in] for res in results])      # [N_g]
    return L


def _plot_luminosity_vs_coupling(cfg, dirs, Z):
    """L vs coupling, one curve per mass, with the reference luminosity as a
    horizontal line.  Same quantity as the contour (total L at the neutrinosphere)."""
    coupl = cfg.coupling_grid
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    ax.axhline(cfg.reference_luminosity, c="black", ls="--", lw=1.5,
               label=r"L$_\text{ref}$ = %.1e" % cfg.reference_luminosity)
    for i, mZ in enumerate(cfg.mchi_list):
        ax.plot(coupl, Z[i], lw=2, label=r"m$_\chi$ = %g MeV" % mZ) #text{Z'}
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"Coupling g")
    ax.set_ylabel(r"Luminosity [erg/s]")
    ax.set_xlim(coupl.min(), coupl.max())
    ax.set_ylim(1e51,1e57)
    ax.legend(fontsize=6,loc="upper left")
    fig.tight_layout()

    pdir = dirs["full_plots"] if cfg.mode == "full" else dirs["ref_plots"]
    pmode = getattr(cfg, "production_mode", "full")
    base = os.path.join(pdir, f"luminosity_vs_coupling_{cfg.case_name}_{cfg.mode}_{pmode}")
    fig.savefig(base + ".png", dpi=600)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print(f"  [plot] saved {base}.png/.pdf")

def make_plot_vef_fit_mosaic(cfg, dirs, grids):
    """Mosaic (one panel per mass) of the VEF luminosity L(g) with two fits of the
    form  L = A g^n exp(-B g^n) :
        - fixed n=4 : linear least-squares of (lnL - 4 ln g) vs g^4  (A, B)
        - free  n   : nonlinear curve_fit in log space (A, B, n), seeded from the
                      fixed-n fit
    Both fit over ALL data (rising + peak + falling). A, B, n annotated per panel.
    Only the VEF case is shown/fit."""
    from scipy.optimize import curve_fit
    n_in   = grids["n_in"]
    coupl  = np.asarray(cfg.coupling_grid, dtype=float)
    masses = list(zip(cfg.mchi_list, cfg.mphi_list))
    N = len(masses)
    ncol = int(np.ceil(np.sqrt(N)))
    nrow = int(np.ceil(N / ncol))

    def _fit_fixed(g, L):
        """L = A g^4 exp(-B g^4); linear in (lnL-4lng) vs g^4, weighted by L."""
        x = g ** 4
        y = np.log(L) - 4.0 * np.log(g)
        w = np.sqrt(L)                              # down-weight the tiny-L tail
        c1, c0 = np.polyfit(x, y, 1, w=w)
        return np.exp(c0), -c1                      # A, B

    def _fit_free(g, L, A0, B0):
        """L = A g^n exp(-B g^n); nonlinear, log space, seeded from fixed-n fit."""
        def model(gg, lnA, n, B):
            return lnA + n * np.log(gg) - B * gg ** n
        p0 = [np.log(A0), 4.0, B0]
        popt, pcov = curve_fit(model, g, np.log(L), p0=p0, maxfev=20000)
        perr = np.sqrt(np.diag(pcov))
        return np.exp(popt[0]), popt[2], popt[1], perr[1]   # A, B, n, n_err

    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.6 * nrow),
                             squeeze=False, sharex=True)
    handles_lab = None
    for idx, (mc, mZ) in enumerate(masses):
        ax = axes[idx // ncol][idx % ncol]
        ts = tag(mc, mZ)
        f = os.path.join(dirs["full_DM"], f"results_mChi{mc}_mZ{mZ}.npy")
        if not os.path.exists(f):
            ax.set_title(rf"$m_\chi={mc:g}$ (no VEF)", fontsize=8); ax.axis("off"); continue
        L = 2.0 * _L_at_ns_full(dirs["full_DM"], ts, n_in, cfg.plot_channel) * _L_TO_ERGS
        pos = np.isfinite(L) & (L > 1.0) & (coupl > 0)     # fit only L>1 (drop noise floor)
        g, Lp = coupl[pos], L[pos]
        if g.size < 4:
            ax.set_title(rf"$m_\chi={mc:g}$ (too few pts)", fontsize=8); continue

        ax.plot(g, Lp, "o", color="k", ms=3, label="VEF")

        gg = np.logspace(np.log10(g.min()), np.log10(g.max()), 300)
        txt = []
        try:
            A4, B4 = _fit_fixed(g, Lp)
            ax.plot(gg, A4 * gg**4 * np.exp(-B4 * gg**4), "-",
                    color="tab:red", lw=1.5, label="fit n=4")
            txt.append(r"$n=4$: $A=$%.1e, $B=$%.1e" % (A4, B4))
        except Exception as e:
            A4 = B4 = None; txt.append("n=4 fit failed")
        try:
            An, Bn, nn, nerr = _fit_free(g, Lp, A4 or Lp.max(), B4 or 1.0/g[np.argmax(Lp)]**4)
            ax.plot(gg, An * gg**nn * np.exp(-Bn * gg**nn), "--",
                    color="tab:blue", lw=1.5, label="fit n free")
            txt.append(r"free: $n=$%.2f$\pm$%.2f" % (nn, nerr))
            txt.append(r"      $A=$%.1e, $B=$%.1e" % (An, Bn))
        except Exception:
            txt.append("free-n fit failed")

        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(coupl.min(), coupl.max()); ax.set_ylim(1e51, 1e57)
        ax.set_title(rf"$m_\chi={mc:g}$, $m_Z={mZ:g}$ MeV", fontsize=8)
        ax.text(0.03, 0.03, "\n".join(txt), transform=ax.transAxes, fontsize=6.5,
                va="bottom", ha="left",
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
        if handles_lab is None:
            handles_lab = ax.get_legend_handles_labels()

    for j in range(N, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    for i in range(nrow):
        axes[i][0].set_ylabel("Luminosity [erg/s]")
    for j in range(ncol):
        axes[nrow - 1][j].set_xlabel("Coupling g")
    if handles_lab:
        fig.legend(*handles_lab, loc="upper center", ncol=3, fontsize=8,
                   frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    pdir = dirs["full_plots"] if cfg.mode == "full" else dirs["ref_plots"]
    pmode = getattr(cfg, "production_mode", "full")
    base = os.path.join(pdir, f"vef_luminosity_fit_mosaic_{cfg.case_name}_{cfg.mode}_{pmode}")
    fig.savefig(base + ".png", dpi=300)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print(f"  [plot] saved {base}.png/.pdf")


def make_plot_luminosity_cases_mosaic(cfg, dirs, grids):
    """Mosaic of L-vs-coupling panels, one per mass, each showing all five curves:
      Full VEF, ann (trap), scatloss (iso total), scatloss_tr (iso transport),
      scatabs (non-iso absorption). Same axes/format as the single L-vs-g plot,
      L at the neutrinosphere, x2 two-species factor, ref-luminosity line."""
    n_in   = grids["n_in"]
    coupl  = cfg.coupling_grid
    masses = list(zip(cfg.mchi_list[:-1], cfg.mphi_list[:-1]))
    N = len(masses)
    ncol = int(np.ceil(np.sqrt(N)))
    nrow = int(np.ceil(N / ncol))

    # (label, loader) for each curve; loader returns L[coupling] at n_in or None
    ref_suffix = {"ann": "trap", "scatloss": "scatloss",
                  "scatloss_tr": "scatloss_tr", "scatabs": "scatabs"}

    def _load_ref(ts, suffix):
        f = os.path.join(dirs["ref_transport"], f"L_{ts}_{suffix}.npy")
        return 2.0 * np.load(f)[:, n_in] * _L_TO_ERGS if os.path.exists(f) else None

    def _load_vef(ts, mc, mZ):
        f = os.path.join(dirs["full_DM"], f"results_{ts}.npy")
        if not os.path.exists(f):
            return None
        return 2.0 * _L_at_ns_full(dirs["full_DM"], ts, n_in, cfg.plot_channel) * _L_TO_ERGS

    curves = [
        ("Full VEF",           "k",         "-",  None),
        ("Reference annihilation",          "tab:blue",  "--", "ann"),
        ("Reference isoenergetic scattering", "tab:green", "-.", "scatloss"),
        ("Reference isoenergetic transport",  "tab:olive", ":",  "scatloss_tr"),
        ("Reference scattering",  "tab:red",   "--", "scatabs"),
    ]

    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow),
                             squeeze=False, sharex=True, sharey=True)
    handles_lab = None
    for idx, (mc, mZ) in enumerate(masses):
        ax = axes[idx // ncol][idx % ncol]
        ts = tag(mc, mZ)
        ax.axhline(cfg.reference_luminosity, c="0.4", ls="--", lw=1.0)
        for lab, col, ls, key in curves:
            L = _load_vef(ts, mc, mZ) if key is None else _load_ref(ts, ref_suffix[key])
            if L is None:
                continue
            ax.plot(coupl, L, color=col, ls=ls, lw=1.8, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(coupl.min(), coupl.max()); ax.set_ylim(1e51, 1e57)
        ax.set_title(rf"m$_\chi={mc:g}$ MeV, m$_\text{{Z'}}={mZ:g}$ MeV", fontsize=9)
        if handles_lab is None:
            handles_lab = ax.get_legend_handles_labels()

    # blank any unused panels
    for j in range(N, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    for i in range(nrow):
        axes[i][0].set_ylabel("Luminosity [erg/s]")
    for j in range(ncol):
        axes[nrow - 1][j].set_xlabel("Coupling g")
    if handles_lab:
        fig.legend(*handles_lab, loc="upper center", ncol=len(curves),
                   fontsize=10, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    pdir = dirs["full_plots"] if cfg.mode == "full" else dirs["ref_plots"]
    pmode = getattr(cfg, "production_mode", "full")
    base = os.path.join(pdir, f"luminosity_cases_mosaic_{cfg.case_name}_{cfg.mode}_{pmode}")
    fig.savefig(base + ".png", dpi=300)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print(f"  [plot] saved {base}.png/.pdf")


def _densify_L_in_g(g, L, n_fine=200):
    """Smooth L(r,g) in the coupling direction for plotting only, via monotone
    PCHIP interpolation of log10(L) vs log10(g) onto a dense g grid. Keeps the
    piecewise power-law shape without overshoot; purely cosmetic (the numeric
    bound is still read from the true grid elsewhere). L: [n_r, N_g].
    Returns (g_fine, L_fine [n_r, n_fine])."""
    from scipy.interpolate import PchipInterpolator
    lg = np.log10(g)
    g_fine = np.logspace(lg.min(), lg.max(), n_fine)
    lgf = np.log10(g_fine)
    L_fine = np.empty((L.shape[0], n_fine))
    for ir in range(L.shape[0]):
        row = L[ir]
        pos = row > 0
        if pos.sum() < 2:                       # too few positive points -> flat/zero
            L_fine[ir] = np.interp(g_fine, g, row)
            continue
        # interpolate log10(L) over the positive samples; fill non-positive as tiny
        lr = np.full_like(lg, np.nan)
        lr[pos] = np.log10(row[pos])
        good = np.isfinite(lr)
        pch = PchipInterpolator(lg[good], lr[good], extrapolate=False)
        vals = pch(lgf)
        # outside the interpolation support (or where original was non-positive
        # at the ends) fall back to a tiny floor so pcolormesh/contour behave
        floor = np.nanmin(row[pos]) * 1e-6
        L_fine[ir] = np.where(np.isfinite(vals), 10.0 ** vals, floor)
    return g_fine, L_fine

def extract_and_plot_bounds(cfg, dirs, grids, n_fine_g=100, n_fine_m=80):
    """Extract the excluded coupling band per mass and draw it with fill_between.

    For each mass, L(g) rises then falls, crossing L_ref twice: a LOWER crossing
    g_lo (free-streaming side) and an UPPER crossing g_hi (trapped side). The
    excluded region is g_lo < g < g_hi. Crossings are found on the pchip-densified
    log L(g) using the SAME coupling/mass densification (n_fine_g, n_fine_m) as the
    contour bound in make_plot, so the filled band and the contour coincide. Saves
    the (mass, g_lo, g_hi) table to .npy/.csv and draws the filled excluded region.
    A mass with no crossing (peak L never reaches L_ref) is unconstrained and
    omitted from the band."""
    n_in  = grids["n_in"]
    coupl = np.asarray(cfg.coupling_grid)
    Lref  = cfg.reference_luminosity
    masses = np.asarray(cfg.mchi_list, dtype=float)

    # L(mass, g) at the neutrinosphere, x2 two-species, same as the contour Z
    Z = np.zeros((len(masses), len(coupl)))
    for i, (mc, mZ) in enumerate(zip(cfg.mchi_list, cfg.mphi_list)):
        ts = tag(mc, mZ)
        if cfg.mode == "full":
            Z[i] = 2.0 * _L_at_ns_full(dirs["full_DM"], ts, n_in, cfg.plot_channel) * _L_TO_ERGS
        else:
            Z[i] = 2.0 * np.load(os.path.join(dirs["ref_transport"], f"L_{ts}_trap.npy"))[:, n_in] * _L_TO_ERGS

    # densify L(g) per mass on a fine log-g grid (pchip on log L), reusing the helper
    # densify L in BOTH g and mass, in the SAME order as make_plot's contour
    # (g first to n_fine_g, then mass to n_fine_m), then find crossings on that
    # fully-densified surface -- so the filled band coincides with the contour.
    g_fine, Zg = _densify_L_in_g(coupl, Z, n_fine=n_fine_g)          # [n_mass, n_fine_g]
    if len(masses) >= 2:
        m_fine, L_fine = _densify_L_in_g(masses, Zg.T, n_fine=n_fine_m)  # densify in mass
        L_fine = L_fine.T                                            # [n_fine_m, n_fine_g]
    else:
        m_fine, L_fine = masses, Zg

    def _crossings(gf, Lf):
        """all g where Lf crosses Lref (linear-in-logg between fine samples)."""
        s = Lf - Lref
        idx = np.where(np.diff(np.signbit(s)))[0]     # sign-change bins
        gc = []
        for k in idx:
            x0, x1 = np.log10(gf[k]), np.log10(gf[k + 1])
            y0, y1 = s[k], s[k + 1]
            if y1 == y0:
                continue
            xc = x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0)
            gc.append(10.0 ** xc)
        return gc

    g_lo = np.full(len(m_fine), np.nan)
    g_hi = np.full(len(m_fine), np.nan)
    for i in range(len(m_fine)):
        gc = _crossings(g_fine, L_fine[i])
        if len(gc) >= 2:
            g_lo[i], g_hi[i] = min(gc), max(gc)       # outermost pair = excluded band
        elif len(gc) == 1:
            g_lo[i] = gc[0]

    # ---- save the bound table (on the densified mass grid) -------------------
    pdir = dirs["full_plots"] if cfg.mode == "full" else dirs["ref_plots"]
    pmode = getattr(cfg, "production_mode", "full")
    stem = f"bounds_{cfg.case_name}_{cfg.mode}_{pmode}"
    tbl = np.column_stack([m_fine, g_lo, g_hi])
    np.save(os.path.join(pdir, stem + ".npy"), tbl)
    try:
        pd.DataFrame(tbl, columns=["mass_MeV", "g_lo", "g_hi"]).to_csv(
            os.path.join(pdir, stem + ".csv"), index=False)
    except Exception:
        pass

    # ---- fill_between plot ---------------------------------------------------
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    ok = np.isfinite(g_lo) & np.isfinite(g_hi)
    if ok.any():
        m = m_fine[ok]; lo = g_lo[ok]; hi = g_hi[ok]
        ax.fill_between(m, lo, hi, color="tab:blue", alpha=0.3, label="excluded")
        ax.plot(m, lo, color="tab:blue", lw=1.2)
        ax.plot(m, hi, color="tab:blue", lw=1.2)

    for ov in getattr(cfg, "overlays", []):
        path = ov["path"] if os.path.isabs(ov["path"]) else os.path.join(cfg.data_dir, ov["path"])
        if os.path.exists(path):
            d = pd.read_csv(path, names=["mass", "coupling"])
            ax.plot(d["mass"], d["coupling"], label=ov.get("label"),
                    ls=ov.get("style", "-"), c="gray")

    ax.set_xlabel(r"Dark matter mass m$_\chi$ [MeV]")
    ax.set_ylabel(r"Coupling g")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(masses.min(), masses.max())
    ax.set_ylim(coupl.min(), coupl.max())
    if getattr(cfg, "overlays", []) or ok.any():
        ax.legend(fontsize=8)
    fig.tight_layout()
    base = os.path.join(pdir, "mass_vs_coupling_filled_" + stem.split("bounds_")[1])
    fig.savefig(base + ".png", dpi=600)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print(f"  [plot] saved {base}.png/.pdf  and bound table {stem}.npy/.csv")
    return tbl


def make_plot(cfg, dirs, grids):
    n_in    = grids["n_in"]
    n_in2 = -2
    coupl   = cfg.coupling_grid
    masses  = cfg.mchi_list #cfg.mchi_list
    Z = np.zeros((len(masses), len(coupl)))
    Z2 = np.zeros((len(masses), len(coupl)))
    for i, (mc, mZ) in enumerate(zip(cfg.mchi_list, cfg.mphi_list)):
        ts = tag(mc, mZ)
        if cfg.mode == "full":
            L_dm  = _L_at_ns_full(dirs["full_DM"], ts, n_in, cfg.plot_channel)
            Z[i] = 2.0 * L_dm * _L_TO_ERGS            # 2x two-species factor
            L_dm2 = _L_at_ns_full(dirs["full_DM"], ts, n_in2, cfg.plot_channel)
            Z2[i] = 2.0 * L_dm2 * _L_TO_ERGS          # 2x two-species factor
        else:
            L_trap = np.load(os.path.join(dirs["ref_transport"], f"L_{ts}_trap.npy"))
            Z[i] = 2.0 * L_trap[:, n_in] * _L_TO_ERGS   # 2x two-species factor
            Z2[i] = 2.0 * L_trap[:, n_in2] * _L_TO_ERGS   # 2x two-species factor

    # 1) luminosity vs coupling (per mass) -- drawn first
    _plot_luminosity_vs_coupling(cfg, dirs, Z)

    # 2) mass-vs-coupling contour at the reference luminosity
    
    _, Z2 = _densify_L_in_g(coupl, Z2, n_fine=100) #12,18 for heavy mZ
    coupl, Z = _densify_L_in_g(coupl, Z, n_fine=100)
    
    _, Z2 = _densify_L_in_g(masses, Z2.T, n_fine=80)
    masses, Z = _densify_L_in_g(masses, Z.T, n_fine=80)
    
    Z = Z.T
    Z2 = Z2.T
    
    R, G = np.meshgrid(masses, coupl, indexing="ij")
    ls = "-" if cfg.mode == "full" else "--"

    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    
    for ov in getattr(cfg, "overlays", []):
        path = ov["path"]
        if not os.path.isabs(path):
            path = os.path.join(cfg.data_dir, path)
        if os.path.exists(path):
            d = pd.read_csv(path, names=["mass", "coupling"])
            ax.plot(d["mass"], d["coupling"], label=ov.get("label"),
                    ls=ov.get("style", "-"), c="gray")
        else:
            print(f"  [plot] overlay not found, skipping: {path}")
    #linestyles=ls
    ax.contour(R, G, Z, levels=[cfg.reference_luminosity],
               colors="black", linestyles="-", linewidths=1.5)
    ax.contour(R, G, Z2, levels=[cfg.reference_luminosity],
               colors="darkblue", linestyles="--", linewidths=1.5)

    ax.set_xlabel(r"Dark matter mass m$_\chi$ [MeV]")
    #ax.set_xlabel(r"Mediator mass m$_\text{Z'}$ [MeV]")
    ax.set_ylabel(r"Coupling g")
    ax.set_xscale("log"); ax.set_yscale("log")
    
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0,), numticks=20))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=(0.2, 0.4, 0.6, 0.8), numticks=100))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter()) 
    
    #ax.set_xlim(3,1e3)
    ax.set_xlim(masses.min(), masses.max())
    ax.set_ylim(coupl.min(), coupl.max())
    #ax.set_ylim(1e-10, 1e-1)
    #if getattr(cfg, "overlays", []):
    #    ax.legend(fontsize=8)
    fig.tight_layout()

    pdir = dirs["full_plots"] if cfg.mode == "full" else dirs["ref_plots"]
    pmode = getattr(cfg, "production_mode", "full")
    base = os.path.join(pdir, f"mass_vs_coupling_{cfg.case_name}_{cfg.mode}_{pmode}")
    fig.savefig(base + ".png", dpi=600)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print(f"  [plot] saved {base}.png/.pdf")

def _bounds_faithful(coupl, Z_native, Lref, n_fine_g=2000):
    """Faithful-to-native excluded-band extraction.

    Z_native : [n_mass, n_g] luminosity on the NATIVE (mass, coupling) grid.
    For each NATIVE mass, densify L(g) in g only (log-pchip) and find the two
    L=Lref crossings in LOG-g on that mass's own computed curve -- no mass
    interpolation of L before the crossing, so each (g_lo, g_hi) rests solely on
    mass grid, plus the per-mass peak luminosity Lpeak(m) and the coupling gpeak(m)
    at that peak (used to locate the closing node where the band pinches shut).
    Masses whose peak never reaches Lref get NaN g_lo/g_hi (unconstrained)."""
    g_fine, L_fine = _densify_L_in_g(coupl, Z_native, n_fine=n_fine_g)   # [n_mass, n_fine_g]

    def _cross(gf, Lf):
        s = Lf - Lref
        idx = np.where(np.diff(np.signbit(s)))[0]
        out = []
        for k in idx:
            x0, x1 = np.log10(gf[k]), np.log10(gf[k + 1])
            y0, y1 = s[k], s[k + 1]
            if y1 != y0:
                out.append(10.0 ** (x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0)))
        return out

    n_m = Z_native.shape[0]
    g_lo = np.full(n_m, np.nan)
    g_hi = np.full(n_m, np.nan)
    Lpeak = np.full(n_m, np.nan)
    gpeak = np.full(n_m, np.nan)
    for i in range(n_m):
        k = np.argmax(L_fine[i])
        Lpeak[i] = L_fine[i][k]
        gpeak[i] = g_fine[k]
        gc = _cross(g_fine, L_fine[i])
        if len(gc) >= 2:
            g_lo[i], g_hi[i] = min(gc), max(gc)
        elif len(gc) == 1:
            g_lo[i] = gc[0]
    return g_lo, g_hi, Lpeak, gpeak


def make_plot_compare_filled(cfg, dirs, grids, n_fine_m=200):
    """Same content as make_plot_compare (Full VEF, reference annihilation,
    reference scattering-absorption; file-driven, x2 two-species) but the bound
    is extracted FAITHFULLY TO NATIVE data -- log-g crossings on each native
    mass's own L(g) curve -- and drawn as fill_between bands instead of contour.
    No linear-in-Z marching-squares, no mass-interpolation of L before crossing."""
    from scipy.interpolate import PchipInterpolator
    n_in   = grids["n_in"]
    coupl  = np.asarray(cfg.coupling_grid)
    masses = np.asarray(cfg.mphi_list, dtype=float) #cfg.mchi_list
    Lref   = cfg.reference_luminosity

    # native L(mass, g) per case, file-driven (None if that case's files absent)
    def _load_case(kind):
        Zc = np.zeros((len(masses), len(coupl)))
        present = True
        for i, (mc, mZ) in enumerate(zip(cfg.mchi_list, cfg.mphi_list)):
            ts = tag(mc, mZ)
            if kind == "vef":
                f = True #os.path.join(dirs["full_DM"], f"results_mChi{mc}_mZ{mZ}.npy")
                if os.path.exists(f):
                    Zc[i] = 2.0 * _L_at_ns_full(dirs["full_DM"], ts, n_in, cfg.plot_channel) * _L_TO_ERGS
                else:
                    present = False
            else:
                f = os.path.join(dirs["ref_transport"], f"L_{ts}_{kind}.npy")
                if os.path.exists(f):
                    Zc[i] = 2.0 * np.load(f)[:, n_in] * _L_TO_ERGS
                else:
                    present = False
        return Zc if present else None

    cases = [                      # (kind, color, linestyle, label)
        ("vef",     "black",     "-", "Full VEF method"),
        ("trap",    "darkblue",  "--", "Reference annihilation"),
        ("scatabs", "lightblue", ":", "Reference scattering"),
    ]

    fig, ax = plt.subplots(1, 1, figsize=(4.2, 4))

    for ov in getattr(cfg, "overlays", []):
        path = ov["path"] if os.path.isabs(ov["path"]) else os.path.join(cfg.data_dir, ov["path"])
        if os.path.exists(path):
            d = pd.read_csv(path, names=["mass", "coupling"])
            ax.plot(d["mass"], d["coupling"], label=ov.get("label"),
                    ls=ov.get("style", "-"), c="gray")
        else:
            print(f"  [plot] overlay not found, skipping: {path}")

    from matplotlib.lines import Line2D
    tier_handles = []
    for kind, color, ls, label in cases:
        Zc = _load_case(kind)
        if Zc is None:
            continue
        g_lo, g_hi, Lpeak, gpeak = _bounds_faithful(coupl, Zc, Lref)   # native (log-g)
        ok = np.isfinite(g_lo) & np.isfinite(g_hi)
        if not ok.any():
            continue

        # sort ALL native masses (need the unconstrained neighbours to close the band)
        order_all = np.argsort(masses)
        m_all   = masses[order_all]
        lo_all  = g_lo[order_all]
        hi_all  = g_hi[order_all]
        Lp_all  = Lpeak[order_all]
        gp_all  = gpeak[order_all]
        ok_all  = np.isfinite(lo_all) & np.isfinite(hi_all)

        m = m_all[ok_all]; lo = lo_all[ok_all]; hi = hi_all[ok_all]

        # --- save the native-crossing bound table (real data only, no node) ---
        pdir = dirs["full_plots"] if cfg.mode == "full" else dirs["ref_plots"]
        pmode = getattr(cfg, "production_mode", "full")
        stem = f"bounds_{cfg.case_name}_{kind}_{pmode}"
        tbl = np.column_stack([m, lo, hi])
        np.save(os.path.join(pdir, stem + ".npy"), tbl)
        try:
            pd.DataFrame(tbl, columns=["mass_MeV", "g_lo", "g_hi"]).to_csv(
                os.path.join(pdir, stem + ".csv"), index=False)
        except Exception:
            pass

        # --- close the band at each edge where it pinches shut -----------------
        # Between a constrained mass 'a' (Lpeak>Lref, has band) and an adjacent
        # unconstrained mass 'b' (Lpeak<Lref, no band), the band closes at the mass
        # m_close where Lpeak(m)=Lref (1D root of the per-mass peak luminosity).
        # Append (m_close, g_close, g_close) so the fill pinches to a point instead
        # of extrapolating past the last real mass.
        def _node(ia, ib):
            """closing node between native indices ia (constrained) and ib (not)."""
            la, lb = np.log10(m_all[ia]), np.log10(m_all[ib])
            lpa, lpb = np.log10(Lp_all[ia]), np.log10(Lp_all[ib])
            if not (np.isfinite(lpa) and np.isfinite(lpb)) or lpb == lpa:
                return None
            f = (np.log10(Lref) - lpa) / (lpb - lpa)      # fraction a->b where Lpeak=Lref
            f = min(max(f, 0.0), 1.0)
            lmc = la + f * (lb - la)
            # coupling at the pinch: peak-g interpolated to m_close (band is ~closed)
            lgc = np.log10(gp_all[ia]) + f * (np.log10(gp_all[ib]) - np.log10(gp_all[ia])) \
                  if np.isfinite(gp_all[ib]) else np.log10(gp_all[ia])
            return 10.0 ** lmc, 10.0 ** lgc

        idx_ok = np.where(ok_all)[0]
        add_m, add_g = [], []
        # high-mass tip: last constrained index, if an unconstrained one follows
        i_last = idx_ok[-1]
        if i_last + 1 < len(m_all) and not ok_all[i_last + 1]:
            nd = _node(i_last, i_last + 1)
            if nd: add_m.append(nd[0]); add_g.append(nd[1])
        # low-mass tip: first constrained index, if an unconstrained one precedes
        i_first = idx_ok[0]
        if i_first - 1 >= 0 and not ok_all[i_first - 1]:
            nd = _node(i_first, i_first - 1)
            if nd: add_m.append(nd[0]); add_g.append(nd[1])

        if add_m:
            m  = np.append(m,  add_m)
            lo = np.append(lo, add_g)      # lo == hi at a node -> pinch to a point
            hi = np.append(hi, add_g)
            o = np.argsort(m); m, lo, hi = m[o], lo[o], hi[o]

        # --- single uniform mass grid up to the (now closed) endpoints --------
        if m.size >= 2:
            lm = np.log10(m)
            mf = np.logspace(lm.min(), lm.max(), n_fine_m)
            lo_f = 10.0 ** PchipInterpolator(lm, np.log10(lo))(np.log10(mf))
            hi_f = 10.0 ** PchipInterpolator(lm, np.log10(hi))(np.log10(mf))
            hi_f = np.maximum(hi_f, lo_f)          # guard against pchip overshoot at the pinch
        else:
            mf, lo_f, hi_f = m, lo, hi

        ax.fill_between(mf, lo_f, hi_f, color=color, alpha=0.25)
        ax.plot(mf, lo_f, color=color, ls=ls, lw=1.5)
        ax.plot(mf, hi_f, color=color, ls=ls, lw=1.5)
        tier_handles.append(Line2D([0], [0], color=color, ls=ls, lw=1.5, label=label))

    ax.legend(handles=tier_handles, fontsize=8, loc="upper left")
    #ax.set_xlabel(r"Dark matter mass m$_\chi$ [MeV]")
    ax.set_xlabel(r"Mediator mass m$_\text{Z'}$ [MeV]")
    ax.set_ylabel(r"Coupling g=$\sqrt{\rm{g}_\nu \rm{g}_\chi}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0,), numticks=20))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=(0.2, 0.4, 0.6, 0.8), numticks=100))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(masses.min(), 1e3)
    #ax.set_ylim(1e-4, 4e-1)
    ax.set_ylim(coupl.min(),coupl.max())
    fig.tight_layout()

    pdir = dirs["full_plots"] if cfg.mode == "full" else dirs["ref_plots"]
    pmode = getattr(cfg, "production_mode", "full")
    base = os.path.join(pdir, f"mass_vs_coupling_{cfg.case_name}_compare_{pmode}_filled")
    fig.savefig(base + ".png", dpi=600)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print(f"  [plot] saved {base}.png/.pdf")


def make_plot_compare(cfg, dirs, grids):
    n_in    = grids["n_in"]
    coupl   = cfg.coupling_grid
    masses  = cfg.mchi_list #cfg.mchi_list
    Z = np.zeros((len(masses), len(coupl)))      # full VEF (DM + antiDM)
    Z2 = np.zeros((len(masses), len(coupl)))     # reference: ann (trap)
    Z4 = np.zeros((len(masses), len(coupl)))     # reference: scatter-absorption (non-iso)
    have_ann = have_scatabs = have_vef = True
    for i, (mc, mZ) in enumerate(zip(cfg.mchi_list, cfg.mphi_list)):
        ts = tag(mc, mZ)
        f_vef = os.path.join(dirs["full_DM"], f"results_mChi{mc}_mZ{mZ}.npy")
        if os.path.exists(f_vef):
            L_dm  = _L_at_ns_full(dirs["full_DM"], ts, n_in, cfg.plot_channel)
            Z[i] = 2.0 * L_dm * _L_TO_ERGS               # 2x two-species factor
        else:
            have_vef = False

        f_ann = os.path.join(dirs["ref_transport"], f"L_{ts}_trap.npy")
        if os.path.exists(f_ann):
            Z2[i] = 2.0 * np.load(f_ann)[:, n_in] * _L_TO_ERGS   # 2x two-species factor
        else:
            have_ann = False

        f_sa = os.path.join(dirs["ref_transport"], f"L_{ts}_scatabs.npy")
        if os.path.exists(f_sa):
            Z4[i] = 2.0 * np.load(f_sa)[:, n_in] * _L_TO_ERGS    # 2x two-species factor
        else:
            have_scatabs = False
    
    
    if have_ann:
        _, Z2 = _densify_L_in_g(coupl, Z2, n_fine=100) #12,18 for heavy mZ
    if have_vef:
        _, Z = _densify_L_in_g(coupl, Z, n_fine=100)
    if have_scatabs:
        #relies on it being true to set coupl
        coupl, Z4 = _densify_L_in_g(coupl, Z4, n_fine=100)
    
    if have_ann:
        _, Z2 = _densify_L_in_g(masses, Z2.T, n_fine=80)
    if have_vef:
        _, Z = _densify_L_in_g(masses, Z.T, n_fine=80)
    if have_scatabs:
        #relies on it being true to set masses
        masses, Z4 = _densify_L_in_g(masses, Z4.T, n_fine=80)
    
    
    if have_ann:
        Z2 = Z2.T
    if have_vef:
        Z = Z.T
    if have_scatabs:
        Z4 = Z4.T
        
    # plot mass-vs-coupling contour at the reference luminosity
    
    R, G = np.meshgrid(masses, coupl, indexing="ij")
    #ls = "-" if cfg.mode == "full" else "--"

    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    
    for ov in getattr(cfg, "overlays", []):
        path = ov["path"]
        if not os.path.isabs(path):
            path = os.path.join(cfg.data_dir, path)
        if os.path.exists(path):
            d = pd.read_csv(path, names=["mass", "coupling"])
            ax.plot(d["mass"], d["coupling"], label=ov.get("label"),
                    ls=ov.get("style", "-"), c="gray")
        else:
            print(f"  [plot] overlay not found, skipping: {path}")
    #linestyles=ls
    if have_vef:
        ax.contour(R, G, Z, levels=[cfg.reference_luminosity],
               colors="black", linestyles="-", linewidths=1.5)
    if have_ann:
        ax.contour(R, G, Z2, levels=[cfg.reference_luminosity],
                   colors="darkblue", linestyles="--", linewidths=1.5)
    if have_scatabs:
        ax.contour(R, G, Z4, levels=[cfg.reference_luminosity],
                   colors="lightblue", linestyles=":", linewidths=1.5)

    from matplotlib.lines import Line2D
    tier_handles = []
    if have_vef:
        tier_handles.append(Line2D([0], [0], color="black", ls="-", lw=1.5, label="Full VEF method"))
    if have_ann:
        tier_handles.append(Line2D([0], [0], color="darkblue", ls="--", lw=1.5, label=r"Reference annihilation"))
    if have_scatabs:
        tier_handles.append(Line2D([0], [0], color="lightblue", ls=":", lw=1.5,
                                   label=r"Reference scattering"))
    
    #file = np.load("fig3_left_bounds_flavor_moller_v3.npz")
    #m_ok=file['mchi']
    #g_lo=file['g_lo']
    #g_hi=file['g_hi']
    #ax.plot(m_ok, g_lo, color="tab:orange", lw=1, ls='--')
    #ax.plot(m_ok, g_hi, color="tab:orange", lw=1, ls='--')

    #file2 = np.load("fig3_left_bounds_flavor_paper_v3.npz")
    #m_ok2=file2['mchi']
    #g_lo2=file2['g_lo']
    #g_hi2=file2['g_hi']
    #ax.plot(m_ok2, g_lo2, color="tab:purple", lw=1, ls='dotted')
    #ax.plot(m_ok2, g_hi2, color="tab:purple", lw=1, ls='dotted')
    
    ax.legend(handles=tier_handles, fontsize=7, loc="lower left")

    ax.set_xlabel(r"Dark matter mass m$_\chi$ [MeV]")
    #ax.set_xlabel(r"Mediator mass m$_\text{Z'}$ [MeV]")
    ax.set_ylabel(r"Coupling g=$\sqrt{\rm{g}_\nu \rm{g}_\chi}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0,), numticks=20))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=(0.2, 0.4, 0.6, 0.8), numticks=100))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter()) 
    
    #ax.set_xlim(3,1e3)
    ax.set_xlim(masses.min(), masses.max())
    #ax.set_ylim(coupl.min(), coupl.max())
    ax.set_ylim(1e-4, 4e-1)
    #if getattr(cfg, "overlays", []):
    #    ax.legend(fontsize=8)
    fig.tight_layout()

    pdir = dirs["full_plots"] if cfg.mode == "full" else dirs["ref_plots"]
    pmode = getattr(cfg, "production_mode", "full")
    base = os.path.join(pdir, f"mass_vs_coupling_{cfg.case_name}_compare_{pmode}_contour")
    fig.savefig(base + ".png", dpi=600)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print(f"  [plot] saved {base}.png/.pdf")


def make_plot_J_vs_feq(cfg, dirs, grids, i_coup=7, radii_idx=(40, 120, 160),
                       masses=None, e_floor=1e-15):
    """
    Overlay J(E) vs f_eq(E) at a few radii, per mass, from the saved full-mode
    `results_{tag}.npy`. y-axis is J (the chi occupation / zeroth moment); dashed
    is f_eq at the same radius. Where solid > dashed the annihilation partner is
    over-dense (x = J/f_eq > 1). Red dotted line marks the resonance E = m_phi/2.
 
    Unlike a standalone script, this uses the REAL grids from build_grids:
      E     from grids["p_prod"][mass_index]  (E = sqrt(p^2 + mchi^2)),
      T(r)  from grids["T_fine"],
      r     from grids["r_fine"],
    so temperatures agree across masses by construction (same profile).
 
    Parameters
    ----------
    i_coup     : coupling-grid index to plot (default 7, transition-ish).
    radii_idx  : node indices to overlay (core / decoupling / neutrinosphere).
    masses     : optional list of (mc, mZ) to restrict to; default = all in cfg.
    e_floor    : lower y-limit / clip for the log axis.
    """
    if cfg.mode != "full":
        print("  [plot] J_vs_feq only defined for full mode; skipping.")
        return
 
    r_km  = grids["r_fine"] / km2invmev           # inverse-MeV -> km
    T_all = grids["T_fine"]                        # [N_r], the real profile T(r)
    n_in  = grids["n_in"]
    g_val = cfg.coupling_grid[i_coup]
 
    pairs = masses if masses is not None else list(zip(cfg.mchi_list, cfg.mphi_list))
    colors = ["#1f4e79", "#2ca02c", "#d9a400", "#8e44ad", "#c0392b"]
 
    for m_idx, (mc, mZ) in enumerate(zip(cfg.mchi_list, cfg.mphi_list)):
        if (mc, mZ) not in pairs:
            continue
        ts   = tag(mc, mZ)
        fpath = os.path.join(dirs["full_DM"], f"results_{ts}.npy")
        if not os.path.exists(fpath):
            print(f"  [plot] no results for {ts}; skipping.")
            continue
        results = np.load(fpath, allow_pickle=True)
        d   = results[i_coup]
        J   = np.asarray(d["J"],   float)
        feq = np.asarray(d["f_eq"], float)
 
        # real energy grid for THIS mass (E = sqrt(p^2 + mchi^2))
        p = grids["p_prod"][m_idx]
        E = np.sqrt(p**2 + mc**2)
 
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        for c, idx in zip(colors, radii_idx):
            if idx >= J.shape[0]:
                continue
            ax.plot(E, np.maximum(J[idx],   1e-320), color=c, lw=2.2,
                    label=f"r={r_km[idx]:.1f} km (T={T_all[idx]:.0f} MeV)")
            ax.plot(E, np.maximum(feq[idx], 1e-320), color=c, lw=1.3, ls="--")
        ax.axvline(mZ / 2, color="crimson", lw=1.4, ls=":")
        ax.text(mZ / 2 * 0.62, 3 * e_floor * 10, r"$E=m_\phi/2$", color="crimson",
                fontsize=11, rotation=90, va="bottom", ha="center")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(E[0], E[-1]); ax.set_ylim(e_floor, 3)
        ax.set_xlabel("E [MeV]"); ax.set_ylabel(r"$J$")
        ax.set_title(rf"$m_\chi={mc:g}$, $m_\phi={mZ:g}$ MeV, "
                     rf"$g={g_val:.0e}$:  solid = $J$,  dashed = $f_{{eq}}$")
        ax.legend(fontsize=9, loc="lower left", framealpha=0.9)
        ax.grid(alpha=0.25, which="both")
        plt.tight_layout()
 
        pmode = getattr(cfg, "production_mode", "full")
        base = os.path.join(dirs["full_plots"],
                            f"J_vs_feq_{ts}_i{i_coup}_{cfg.case_name}_{pmode}")
        fig.savefig(base + ".png", dpi=200)
        fig.savefig(base + ".pdf")
        plt.close(fig)
        print(f"  [plot] saved {base}.png/.pdf")
 
# ===========================================================================
# orchestration
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force-rates", action="store_true")
    ap.add_argument("--force-transport", action="store_true")
    ap.add_argument("--force-plot", action="store_true")
    args = ap.parse_args()

    cfg   = load_config(args.config)
    dirs  = case_dirs(cfg)
    grids = build_grids(cfg)
    snapshot_config(args.config, dirs,
                    {"n_in": grids["n_in"], "r_ns_snapped_km": grids["r_ns_snapped"]})
    print(f"[{cfg.case_name}] model={cfg.model} mode={cfg.mode}  "
          f"r_ns requested {cfg.r_ns_km} km -> snapped {grids['r_ns_snapped']:.3f} km (n_in={grids['n_in']})")

    rates_root = os.path.join(dirs["root"], "rates")
    mode_root  = os.path.join(dirs["root"], cfg.mode)

    import time as _time
    # STAGE 1 — rates
    fingerprint_guard(rates_root, cfg, RATES_FP_KEYS, args.force_rates, "rates/")
    _t = _time.time()
    compute_production_rates(cfg, dirs, grids, force=args.force_rates)   # shared, both modes
    compute_scattering_rates(cfg, dirs, grids, force=args.force_rates)   # always all three rates
    t_rates = _time.time() - _t

    # STAGE 2 — transport
    fingerprint_guard(mode_root, cfg, TRANSPORT_FP_KEYS, args.force_transport, f"{cfg.mode}/transport")
    _t = _time.time()
    if cfg.mode == "full":
        run_transport_full(cfg, dirs, grids, force=args.force_transport)
    else:
        run_transport_reference(cfg, dirs, grids, force=args.force_transport)
    t_transport = _time.time() - _t

    # STAGE 3 — plot
    _t = _time.time()
    #make_plot(cfg, dirs, grids)
    #make_plot_compare(cfg, dirs, grids)
    make_plot_compare_filled(cfg, dirs, grids)
    make_plot_luminosity_cases_mosaic(cfg, dirs, grids)
    #make_plot_vef_fit_mosaic(cfg, dirs, grids)
    #extract_and_plot_bounds(cfg, dirs, grids)
    #make_plot_J_vs_feq(cfg, dirs, grids)
    t_plot = _time.time() - _t

    tot = max(t_rates + t_transport + t_plot, 1e-9)
    print(f"\n[timing] rates {t_rates:7.1f}s ({100*t_rates/tot:4.1f}%)  "
          f"transport {t_transport:7.1f}s ({100*t_transport/tot:4.1f}%)  "
          f"plot {t_plot:5.1f}s ({100*t_plot/tot:4.1f}%)")


if __name__ == "__main__":
    main()