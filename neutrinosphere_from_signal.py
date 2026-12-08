#!/usr/bin/env python3
"""
Neutrinosphere parameters per flavour from the hydro profile + the neutrino signal files, and the
reference radius and luminosity of the cooling bound (reference_values, used by driver.py).
Reads data only.

    python neutrinosphere_from_signal.py --config config.py
    optional: --signal-dir DIR (default: cfg.signal_dirs[cfg.model], relative to cfg.data_dir)
              --t 1.0001127   (else parsed from the profile header / file name)
              --out DIR            (default: neutrinosphere_<model>_t<t>)

Per flavour (files neutrino_signal_<flav>_*.txt; nu_tau / nu_taubar are reported as x / xbar):
  1. L_inf, <E>_inf, <E^2>_inf at t (linear interpolation in the signal time series);
     signal is for an observer at infinity: L [foe/s = 1e51 erg/s].
  2. local values at the neutrinosphere:  E_loc = E_inf / alpha(r_nu),  L_loc = L_inf / alpha(r_nu)^2,
     alpha = grav. lapse from the profile; iterated with r_nu to self-consistency.
  3. spectrum: Fermi-Dirac (T_nu, eta_nu) from  <E^2>/<E>^2 = F4 F2 / F3^2,  <E> = T F3/F2;
     pinching a from  <E^2>/<E>^2 = (2+a)/(1+a);  tail check: T_nu vs <E>/(1+a), the e-folding
     energies of the two spectra at high E (tail_ratio = T_nu / [<E>/(1+a)]; ~1 -> FD tail is fine).
  4. r_nu:
       FD thermal  : outermost r with T_hydro(r) = T_nu
       alpha-fit   : outermost r with T_hydro(r) = <E>/(1+a)  (tail temperature of the KRJ spectrum
                     f_a = (1+a)^(1+a)/Gamma(1+a) (E/Ebar)^a exp[-(1+a)E/Ebar], dN/dEdt = L f_a/Ebar^2);
                     bulb occupation F(E) = 2 pi L f_a(E) / (r_nu^2 Ebar^2 E^2), max F checked <= 1
       luminosity  : L_loc = 4 pi r^2 T_nu^4 F3(eta_nu)/(8 pi^2) -- CSV only (lands where T_hydro >> T_nu:
                     not a physical emitting surface; not plotted, not used)
     plus the hydro eta = mu/T at the thermal r_nu, for comparison (nu_e: +mu_nu, nu_ebar: -mu_nu,
     nu_mu/nu_mubar: +/- mu_numu, x: 0).
     grey factor at the thermal radius: xi = L_loc / [4 pi r_nu^2 T_nu^4 F3(eta_nu)/(8 pi^2)].
  L_ref: total neutrino luminosity in the code's flavour convention (zero_mu_numu=False:
     nu_e + nu_ebar + nu_mu + nu_mubar + 2 nu_x; True: nu_e + nu_ebar + 4 nu_x; nu_x = nu_tau signal),
     at infinity and local at the effective neutrinosphere of each fit,
     <r_nu>_L = sum_i w_i L_i r_nu,i / sum_i w_i L_i :  L_ref = L_inf / alpha(<r_nu>_L)^2 (frame of the transport L_chi).
Outputs (never overwritten across different t / model): neutrinosphere.csv, neutrinosphere.png/.pdf,
  luminosity_criterion.csv, luminosity_bound.png/.pdf (local total L_nu(r), <r_nu>_L and L_ref per fit),
  luminosity_per_flavour.png/.pdf,
  effective_neutrinosphere.csv (L-weighted <r_nu> = sum w_i L_i r_nu,i / sum w_i L_i, per fit)
"""
import argparse
import glob
import importlib.util
import os
import re

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import matplotlib
#matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

# same look as the driver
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

HBAR_MEV_S = 6.582119569e-22        # MeV s
ERG_TO_MEV = 6.241509074e5          # MeV / erg
KM_TO_INVMEV = 1e5 / 1.973269804e-11  # 1 km in MeV^-1
FOE = 1e51                          # erg

def signal_dir_of(cfg, signal_dir=None):
    """Signal folder: signal_dir if given, else cfg.signal_dirs[cfg.model] (relative to cfg.data_dir)."""
    if signal_dir:
        return signal_dir
    dirs = getattr(cfg, "signal_dirs", None)
    if not dirs or cfg.model not in dirs:
        raise SystemExit(f"no signal folder for model {cfg.model!r}: set signal_dirs in the config "
                         f"or pass --signal-dir")
    d = dirs[cfg.model]
    return d if os.path.isabs(d) else os.path.join(cfg.data_dir, d)


# profile columns, as in driver.py
COLS = ['radius', 'mass coordinate', 'density', 'internal_energy', 'temperature', 'entropy',
        'radial_velocity', 'grav_lapse', 'mu_nu', 'mu_e', 'mu_n', 'mu_p', 'mu_mu', 'mu_numu',
        'X_n', 'X_p', 'X_alpha', 'X_Light', 'X_Heavy', 'Y_e', 'Y_mu', 'U_n', 'U_p', 'm*_n', 'm*_p']


# ---------------------------------------------------------------------------
def fermi(k, eta):
    """Complete Fermi-Dirac integral  F_k(eta) = int_0^inf x^k / (exp(x - eta) + 1) dx."""
    f = lambda x: x**k / (np.exp(min(x - eta, 700.0)) + 1.0)
    upper = max(eta, 0.0) + 60.0
    val, _ = quad(f, 0.0, upper, limit=200, points=[max(eta, 0.0)] if eta > 0 else None)
    return val


def fit_fd(Emean, E2mean):
    """(T, eta) of a Fermi-Dirac spectrum with the given <E>, <E^2> (number-weighted).
    Returns (T, eta, flag); flag='anti-pinched' if the ratio exceeds the Boltzmann limit 4/3."""
    R = E2mean / Emean**2
    ratio = lambda eta: fermi(4, eta) * fermi(2, eta) / fermi(3, eta)**2 - R
    lo, hi = -30.0, 60.0
    if ratio(lo) < 0:                 # R above the eta -> -inf limit (4/3): cannot be FD
        eta, flag = lo, "anti-pinched (R > 4/3), eta clamped"
    elif ratio(hi) > 0:
        eta, flag = hi, "very pinched, eta clamped"
    else:
        eta, flag = brentq(ratio, lo, hi, xtol=1e-10), ""
    T = Emean * fermi(2, eta) / fermi(3, eta)
    return T, eta, flag


def f_alpha(E, Ebar, a):
    """normalised alpha-fit flux spectrum: int f dE/Ebar = 1;  dN/dEdt = L f / Ebar^2"""
    from scipy.special import gammaln
    x = E / Ebar
    return np.exp((1.0 + a) * np.log(1.0 + a) - gammaln(1.0 + a) + a * np.log(x) - (1.0 + a) * x)


def occ_alpha(E, L_erg_s, Ebar, a, r_nu_km):
    """bulb occupation number (constant intensity in the cone) that carries the flux L f/Ebar^2:
       F(E) = 2 pi L f(E) / (r_nu^2 Ebar^2 E^2)   (local frame at r_nu, natural units)"""
    Lnat = L_erg_s * ERG_TO_MEV * HBAR_MEV_S          # MeV^2
    rn = r_nu_km * KM_TO_INVMEV
    return 2.0 * np.pi * Lnat * f_alpha(E, Ebar, a) / (rn**2 * Ebar**2 * E**2)


def pinching(Emean, E2mean):
    R = E2mean / Emean**2
    return (2.0 - R) / (R - 1.0)


def load_config(path):
    spec = importlib.util.spec_from_file_location("case_config", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


def load_profile(cfg):
    prof_path = cfg.profiles[cfg.model]
    if not os.path.isabs(prof_path):
        prof_path = os.path.join(cfg.data_dir, prof_path)
    df = pd.DataFrame(np.loadtxt(prof_path, skiprows=5), columns=COLS)
    df['radius'] *= 1e-5              # cm -> km (Garching), as the driver
    return df, prof_path


def parse_time(prof_path):
    with open(prof_path) as fh:
        head = "".join(fh.readline() for _ in range(3))
    m = re.search(r"t_pb\s*=\s*([0-9.eE+-]+)", head) or re.search(r"T=([0-9.eE+-]+)", os.path.basename(prof_path))
    return float(m.group(1)) if m else None


def flavour_name(fname):
    m = re.search(r"neutrino_signal_(nu_[a-z]+?)_", os.path.basename(fname))
    if not m:
        return None
    f = m.group(1)
    return {"nu_tau": "nu_x", "nu_taubar": "nu_xbar"}.get(f, f)


def hydro_eta_sign(flav):
    """which profile chemical potential and sign gives eta_hydro for this flavour"""
    return {"nu_e": ("mu_nu", +1), "nu_ebar": ("mu_nu", -1),
            "nu_mu": ("mu_numu", +1), "nu_mubar": ("mu_numu", -1)}.get(flav, (None, 0))


# ---------------------------------------------------------------------------
def flavour_table(cfg, signal_dir=None, t=None, verbose=True):
    """Steps 1-4 for every signal flavour. Returns (tab, ctx): tab = per-flavour DataFrame,
    ctx = dict(zero_numu, RATE_WEIGHT, df, prof_path, t, r, T, lapse, T_of, a_of, mu_of, sigdir)."""
    zero_numu = bool(getattr(cfg, "zero_mu_numu", False))
    # flavours as the rates use them (rates.py prod/scat channel weights):
    #   zero_mu_numu=False: nu_e, nu_ebar, nu_mu, nu_mubar, 2 nu_x
    #   zero_mu_numu=True : nu_e, nu_ebar, 4 nu_x
    # nu_x = the nu_tau signal (mu=0 channel); nu_xbar (nu_taubar) is NOT used, as in the code
    # (x and xbar share the mu=0 rate) -- it is still reported in the table, with weight 0.
    RATE_WEIGHT = ({"nu_e": 1, "nu_ebar": 1, "nu_x": 4} if zero_numu else
                   {"nu_e": 1, "nu_ebar": 1, "nu_mu": 1, "nu_mubar": 1, "nu_x": 2})
    if verbose: print(f"config: zero_mu_numu = {zero_numu}  ->  rate flavours (weight): {RATE_WEIGHT}")
    sigdir = signal_dir_of(cfg, signal_dir)
    df, prof_path = load_profile(cfg)
    t = t if t is not None else parse_time(prof_path)
    if t is None:
        raise SystemExit("could not read t_pb from the profile; pass --t")
    r = df['radius'].values; T = df['temperature'].values; lapse = df['grav_lapse'].values
    T_of = interp1d(r, T); a_of = interp1d(r, lapse)
    mu_of = {c: interp1d(r, df[c].values) for c in ("mu_nu", "mu_numu")}
    i_pk = int(np.argmax(T))                                  # crossings searched outside the T peak
    r_out, T_out = r[i_pk:], T[i_pk:]

    def r_thermal(Tnu):
        """outermost radius (outside the T peak) where T_hydro = Tnu"""
        s = np.sign(T_out - Tnu); k = np.where(s[:-1] != s[1:])[0]
        if len(k) == 0:
            return np.nan
        j = k[-1]
        return brentq(lambda x: float(T_of(x)) - Tnu, r_out[j], r_out[j + 1])


    files = sorted(glob.glob(os.path.join(sigdir, "neutrino_signal_nu_*.txt")))
    if not files:
        raise SystemExit(f"no neutrino_signal_nu_*.txt in {sigdir}")

    rows = []
    for f in files:
        flav = flavour_name(f)
        if flav is None:
            continue
        sig = np.loadtxt(f, comments="#")
        ts, L, E1, E2 = sig[:, 0], sig[:, 1], sig[:, 2], sig[:, 3]
        if not (ts.min() <= t <= ts.max()):
            print(f"  {flav}: t={t} outside the signal range [{ts.min()}, {ts.max()}], skipped")
            continue
        Linf = np.interp(t, ts, L) * FOE                       # erg/s
        E1inf = np.interp(t, ts, E1); E2inf = np.interp(t, ts, E2)
        a_pin = pinching(E1inf, E2inf)                         # redshift-invariant (ratio)

        res = dict(flavour=flav, t=t, rate_weight=RATE_WEIGHT.get(flav, 0),
                   L_inf_erg_s=Linf, Emean_inf=E1inf, E2mean_inf=E2inf, pinching_a=a_pin)
        for method in ("thermal", "luminosity"):
            alpha = 1.0; rnu = np.nan
            for _ in range(50):                               # self-consistent lapse
                Tnu, eta, flag = fit_fd(E1inf / alpha, E2inf / alpha**2)
                Lloc = Linf / alpha**2
                if method == "thermal":
                    rnew = r_thermal(Tnu)
                else:
                    Lnat = Lloc * ERG_TO_MEV * HBAR_MEV_S          # MeV^2
                    rnew = np.sqrt(Lnat * 2.0 * np.pi / (Tnu**4 * fermi(3, eta))) / KM_TO_INVMEV
                if not np.isfinite(rnew) or rnew < r.min() or rnew > r.max():
                    rnu = rnew; break
                anew = float(a_of(rnew))
                conv = abs(anew - alpha) < 1e-8 and np.isfinite(rnu) and abs(rnew - rnu) < 1e-6
                alpha, rnu = anew, rnew
                if conv:
                    break
            res.update({f"r_nu_{method}_km": rnu, f"alpha_{method}": alpha,
                        f"T_nu_{method}_MeV": Tnu, f"eta_nu_{method}": eta,
                        f"Emean_loc_{method}": E1inf / alpha, f"L_loc_{method}_erg_s": Lloc,
                        f"fit_flag_{method}": flag,
                        # high-energy tail: FD e^{-E/T_nu} vs pinched e^{-(1+a)E/<E>}, same (local) frame
                        f"T_tail_pinched_{method}_MeV": (E1inf / alpha) / (1.0 + a_pin),
                        f"tail_ratio_{method}": Tnu / ((E1inf / alpha) / (1.0 + a_pin))})
            if method == "thermal" and np.isfinite(rnu):
                Lbb = (rnu * KM_TO_INVMEV)**2 * Tnu**4 * fermi(3, eta) / (2.0 * np.pi)   # MeV^2
                res["grey_xi_thermal"] = Lloc * ERG_TO_MEV * HBAR_MEV_S / Lbb
            col, sgn = hydro_eta_sign(flav)
            if np.isfinite(rnu) and r.min() <= rnu <= r.max():
                res[f"T_hydro_at_r_nu_{method}"] = float(T_of(rnu))
                res[f"eta_hydro_at_r_nu_{method}"] = (sgn * float(mu_of[col](rnu)) / float(T_of(rnu))
                                                      if col else 0.0)
        # ---- alpha fit (Keil-Raffelt-Janka): radius from the tail temperature <E>/(1+a),
        #      occupation from the normalised flux spectrum and L (no grey factor needed)
        alpha = 1.0; rnu = np.nan
        for _ in range(50):
            Ebar = E1inf / alpha; Ttail = Ebar / (1.0 + a_pin)
            rnew = r_thermal(Ttail)
            if not np.isfinite(rnew):
                rnu = rnew; break
            anew = float(a_of(rnew))
            conv = abs(anew - alpha) < 1e-8 and np.isfinite(rnu) and abs(rnew - rnu) < 1e-6
            alpha, rnu = anew, rnew
            if conv:
                break
        Lloc = Linf / alpha**2
        res.update(r_nu_alpha_km=rnu, alpha_alpha=alpha, T_tail_alpha_MeV=Ebar / (1.0 + a_pin),
                   Ebar_loc_alpha=Ebar, L_loc_alpha_erg_s=Lloc)
        if np.isfinite(rnu):
            Eg = np.linspace(0.05, 300.0, 6000)
            Focc = occ_alpha(Eg, Lloc, Ebar, a_pin, rnu)
            res["Focc_max_alpha"] = float(Focc.max())          # must be <= 1 (Pauli)
            res["E_at_Focc_max_alpha"] = float(Eg[np.argmax(Focc)])
        rows.append(res)
    tab = pd.DataFrame(rows)
    ctx = dict(zero_numu=zero_numu, RATE_WEIGHT=RATE_WEIGHT, df=df, prof_path=prof_path, t=t, r=r, T=T,
               lapse=lapse, T_of=T_of, a_of=a_of, mu_of=mu_of, sigdir=sigdir)
    return tab, ctx


def reference_values(cfg, fit="thermal", signal_dir=None, t=None, tab_ctx=None):
    """Effective neutrinosphere and bound luminosity in the code's flavour convention:
       r_ref = sum_i w_i L_i r_nu,i / sum_i w_i L_i   (fit: "thermal" = FD, "alpha" = alpha-fit)
       L_ref = sum_i w_i L_inf,i / alpha(r_ref)^2      (local, frame of the transport L_chi)"""
    tab, ctx = tab_ctx if tab_ctx is not None else flavour_table(cfg, signal_dir, t, verbose=False)
    W = ctx["RATE_WEIGHT"]; sub = tab.set_index("flavour")
    missing = [f for f in W if f not in sub.index]
    if missing:
        raise ValueError(f"missing signal for {missing}")
    wL = np.array([W[f] * sub.loc[f, "L_inf_erg_s"] for f in W])
    rn = np.array([sub.loc[f, f"r_nu_{fit}_km"] for f in W])
    r_ref = float(np.sum(wL * rn) / np.sum(wL))
    L_inf = float(np.sum(wL)); a_ref = float(ctx["a_of"](r_ref))
    conv = "nu_e + nu_ebar + 4 nu_x" if ctx["zero_numu"] else "nu_e + nu_ebar + nu_mu + nu_mubar + 2 nu_x"
    return dict(fit=fit, r_ref_km=r_ref, L_ref_erg_s=L_inf / a_ref**2, L_inf_erg_s=L_inf, lapse=a_ref,
                r_nu_min_km=float(rn.min()), r_nu_max_km=float(rn.max()), convention=conv,
                t=ctx["t"], model=cfg.model, zero_mu_numu=ctx["zero_numu"])


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--signal-dir", default=None)
    ap.add_argument("--t", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    tab, ctx = flavour_table(cfg, args.signal_dir, args.t)
    zero_numu, RATE_WEIGHT, df, prof_path, t = ctx["zero_numu"], ctx["RATE_WEIGHT"], ctx["df"], ctx["prof_path"], ctx["t"]
    r, T, lapse, T_of, a_of, mu_of = ctx["r"], ctx["T"], ctx["lapse"], ctx["T_of"], ctx["a_of"], ctx["mu_of"]
    out = args.out or f"neutrinosphere_{cfg.model}_t{t:.4f}"
    os.makedirs(out, exist_ok=True)
    csv = os.path.join(out, "neutrinosphere.csv")
    tab.to_csv(csv, index=False)

    # -------- printout
    print(f"profile: {os.path.basename(prof_path)}   t = {t}")
    print(f"{'flavour':9s} {'L_inf':>9s} {'<E>inf':>7s} {'a':>6s} | "
          f"{'T_nu':>6s} {'eta':>6s} {'r_th':>6s} {'alpha':>6s} | {'T_tail':>6s} {'r_a':>6s} {'alpha':>6s} {'Fmax':>6s} | eta_hydro(r_th)  T_nu/T_tail  xi(r_th)  w")
    for _, x in tab.iterrows():
        print(f"{x.flavour:9s} {x.L_inf_erg_s:9.2e} {x.Emean_inf:7.2f} {x.pinching_a:6.2f} | "
              f"{x.T_nu_thermal_MeV:6.2f} {x.eta_nu_thermal:6.2f} {x.r_nu_thermal_km:6.2f} {x.alpha_thermal:6.3f} | "
              f"{x.T_tail_alpha_MeV:6.2f} {x.r_nu_alpha_km:6.2f} {x.alpha_alpha:6.3f} {x.get('Focc_max_alpha', np.nan):6.3f} | "
              f"{x.get('eta_hydro_at_r_nu_thermal', np.nan):6.2f}           {x.tail_ratio_thermal:6.3f}       {x.get('grey_xi_thermal', np.nan):6.3f}  {x.rate_weight}  {x.fit_flag_thermal}")
    print(f"saved {csv}")

    # -------- plot: T(r) with T_nu and the two r_nu per flavour
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sel = (r > 5) & (r < 60)
    ax[0].plot(r[sel], T[sel], "k-", lw=1.5, label=r"$T_{\rm hydro}(r)$")
    ax[1].plot(r[sel], lapse[sel], "k-", lw=1.5)
    cols = plt.cm.tab10(np.arange(len(tab)))
    for c, (_, x) in zip(cols, tab.iterrows()):
        for a_ in ax:                                   # neutrinosphere radii per flavour
            a_.axvline(x.r_nu_thermal_km, color=c, ls="-", lw=1.0)
            if np.isfinite(x.r_nu_alpha_km):
                a_.axvline(x.r_nu_alpha_km, color=c, ls="--", lw=1.0)
        ax[0].plot([x.r_nu_thermal_km], [x.T_nu_thermal_MeV], "o", color=c,
                   label=rf"{x.flavour}: FD {x.r_nu_thermal_km:.1f} km, $\alpha$-fit {x.r_nu_alpha_km:.1f} km")
        if np.isfinite(x.r_nu_alpha_km):
            ax[0].plot([x.r_nu_alpha_km], [x.T_tail_alpha_MeV], "s", mfc="none", color=c)
    ax[0].set_xlabel("r [km]"); ax[0].set_ylabel("T [MeV]"); ax[0].set_yscale("log")
    ax[0].legend(fontsize=6.5, loc="lower left")
    ax[0].set_title(r"o: $T_{\rm hydro}=T_\nu$ (FD),  open square: $T_{\rm hydro}=\bar E/(1+\alpha)$ ($\alpha$-fit)", fontsize=8)
    ax[1].set_xlabel("r [km]"); ax[1].set_ylabel(r"lapse $\alpha$")
    ax[1].set_title(r"$r_\nu$ per flavour: solid FD, dashed $\alpha$-fit", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"neutrinosphere.{ext}"), dpi=200)
    print(f"saved {out}/neutrinosphere.png/.pdf")

    # -------- neutrino luminosity for the bound criterion, in the code's flavour convention
    #   L_nu,inf = sum_i w_i L_inf,i ;  local at r_ns (same frame as the transport L_chi): L_inf / alpha(r_ns)^2
    Lw = {row.flavour: row.L_inf_erg_s for _, row in tab.iterrows()}
    missing = [f for f in RATE_WEIGHT if f not in Lw]
    if missing:
        print(f"  [L_ref] missing signal for {missing}; criterion not computed")
    else:
        L_tot = sum(w * Lw[f] for f, w in RATE_WEIGHT.items())
        L_all6 = sum(Lw.get(f, np.nan) for f in ("nu_e", "nu_ebar", "nu_mu", "nu_mubar", "nu_x", "nu_xbar"))
        conv = "nu_e + nu_ebar + 4 nu_x" if zero_numu else "nu_e + nu_ebar + nu_mu + nu_mubar + 2 nu_x"
        # -------- L(r) per flavour (free streaming outside r_nu: L_loc(r) = L_inf/alpha(r)^2),
        #          total in the code convention, and an effective (luminosity-weighted) neutrinosphere
        used = [f for f in RATE_WEIGHT]
        sub = tab.set_index("flavour").loc[used]
        wL = np.array([RATE_WEIGHT[f] * sub.loc[f, "L_inf_erg_s"] for f in used])
        r_eff = {}
        for key, lab in (("thermal", "FD"), ("alpha", "alpha-fit")):
            rn = np.array([sub.loc[f, f"r_nu_{key}_km"] for f in used])
            r_eff[key] = dict(lin=float(np.sum(wL * rn) / np.sum(wL)),
                              rms=float(np.sqrt(np.sum(wL * rn**2) / np.sum(wL))),
                              rmin=float(rn.min()), rmax=float(rn.max()), label=lab)
            print(f"  effective neutrinosphere ({lab}, L-weighted over {conv}): "
                  f"<r_nu> = {r_eff[key]['lin']:.2f} km  (rms {r_eff[key]['rms']:.2f} km; "
                  f"range {rn.min():.2f}-{rn.max():.2f} km)")
        pd.DataFrame([dict(fit=v["label"], r_eff_lin_km=v["lin"], r_eff_rms_km=v["rms"],
                           r_nu_min_km=v["rmin"], r_nu_max_km=v["rmax"], convention=conv)
                      for v in r_eff.values()]).to_csv(os.path.join(out, "effective_neutrinosphere.csv"), index=False)

        # bound criterion: local total at the effective neutrinosphere of each fit
        crit = []
        for key, v in r_eff.items():
            a_e = float(a_of(v["lin"]))
            crit.append(dict(fit=v["label"], convention=conv, t=t, r_eff_km=v["lin"],
                             r_nu_min_km=v["rmin"], r_nu_max_km=v["rmax"], lapse=a_e,
                             L_nu_inf_erg_s=L_tot, L_ref_local_erg_s=L_tot / a_e**2,
                             L_ref_local_min_erg_s=L_tot / float(a_of(v["rmin"]))**2,
                             L_ref_local_max_erg_s=L_tot / float(a_of(v["rmax"]))**2,
                             L_nu_inf_all6_simulated_erg_s=L_all6))
            v["L_ref"] = L_tot / a_e**2
        tc = pd.DataFrame(crit)
        tc.to_csv(os.path.join(out, "luminosity_criterion.csv"), index=False)
        print(f"\nneutrino luminosity, code convention ({conv}):  L_inf = {L_tot:.4e} erg/s "
              f"(all six simulated flavours: {L_all6:.4e})")
        for _, c in tc.iterrows():
            print(f"  {c.fit:9s}: <r_nu>_L = {c.r_eff_km:6.2f} km, lapse = {c.lapse:.4f}  ->  "
                  f"L_ref (local) = {c.L_ref_local_erg_s:.4e} erg/s  "
                  f"[{c.L_ref_local_max_erg_s:.3e} - {c.L_ref_local_min_erg_s:.3e} over the flavour range]")
        print(f"saved {out}/luminosity_criterion.csv")

        R_MAX_PLOT = 30.0                                    # km
        rl = np.linspace(15.0, min(R_MAX_PLOT, r.max()), 500)
        al = a_of(rl)
        Ltot_r = L_tot / al**2
        sci = lambda x: rf"{x/10**np.floor(np.log10(x)):.2f}\times10^{{{int(np.floor(np.log10(x)))}}}"

        # ---- figure 1: the bound luminosity -------------------------------------------
        fig, axL = plt.subplots(1, 1, figsize=(6, 4.2))
        axL.plot(rl, Ltot_r, "k-", lw=2.0, label=r"$L_\nu^{\rm loc}(r)=L_{\nu,\infty}/\alpha(r)^2$")
        for (key, v), (col, mk) in zip(r_eff.items(), (("tab:blue", "o"), ("tab:orange", "s"))):
            fitlab = "FD" if key == "thermal" else r"$\alpha$-fit"
            axL.errorbar([v["lin"]], [v["L_ref"]], xerr=[[v["lin"] - v["rmin"]], [v["rmax"] - v["lin"]]],
                         fmt=mk, color=col, ms=7, capsize=4, lw=1.4, zorder=5,
                         label=rf"{fitlab}: $\langle r_\nu\rangle_L={v['lin']:.1f}$ km, $L_{{\rm ref}}={sci(v['L_ref'])}$ erg/s")
        axL.set_xlim(rl[0], rl[-1])
        axL.set_xlabel("r [km]"); axL.set_ylabel(r"local $L_\nu$ [erg/s]")
        conv_tex = (r"$\nu_e+\bar\nu_e+4\nu_x$" if zero_numu else
                    r"$\nu_e+\bar\nu_e+\nu_\mu+\bar\nu_\mu+2\nu_x$")
        axL.set_title(f"total neutrino luminosity, {conv_tex}", fontsize=10)
        axL.set_yscale("log")
        axL.set_ylim(0.9 * Ltot_r.min(), 1.1 * Ltot_r.max())      # tight around the curve
        from matplotlib.ticker import LogLocator, LogFormatterSciNotation
        axL.yaxis.set_minor_formatter(LogFormatterSciNotation(labelOnlyBase=False, minor_thresholds=(2, 0.5)))
        axL.legend(fontsize=8, loc="upper right", frameon=False)
        axL.text(0.02, 0.03, "bars: range of the flavour neutrinospheres", transform=axL.transAxes, fontsize=7)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"luminosity_bound.{ext}"), dpi=200)
        plt.close(fig)

        # ---- figure 2: per flavour, with each neutrinosphere ----------------------------
        fig, axF = plt.subplots(1, 1, figsize=(6, 4.2))
        for c, f in zip(plt.cm.tab10(np.arange(len(used))), used):
            Lr = sub.loc[f, "L_inf_erg_s"] / al**2
            rnT = sub.loc[f, "r_nu_thermal_km"]
            axF.plot(rl[rl >= rnT], Lr[rl >= rnT], color=c, lw=1.6,
                     label=f"{f}" + (f" (x{RATE_WEIGHT[f]} in total)" if RATE_WEIGHT[f] != 1 else ""))
            axF.plot([rnT], [sub.loc[f, "L_inf_erg_s"] / float(a_of(rnT))**2], "o", color=c)
        axF.set_xlim(rl[0], rl[-1])
        axF.set_xlabel("r [km]"); axF.set_ylabel(r"local $L_\nu$ [erg/s]")
        axF.set_title(r"per flavour, from its neutrinosphere (o: $T_{\rm hydro}=T_\nu$)", fontsize=9)
        axF.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"luminosity_per_flavour.{ext}"), dpi=200)
        plt.close(fig)
        print(f"saved {out}/luminosity_bound.png/.pdf, luminosity_per_flavour.png/.pdf, effective_neutrinosphere.csv")


if __name__ == "__main__":
    main()
