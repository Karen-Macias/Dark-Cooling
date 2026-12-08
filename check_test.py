#!/usr/bin/env python3
"""
Check a finished test run against the expected values.

    python check_test.py --config config_test.py                  # compare with expected_test.csv
    python check_test.py --config config_test.py --make-expected  # write expected_test.csv from this run

Read from the run (results/<case>__<production_mode>/<mode>/):
    r_nu, L_ref, the reference node n_in       config_snapshot.py
    L_tot(r_nu) = 2 L_chi at every coupling     transport/DM/results_<tag>.npy
    lower and upper couplings g_lo, g_hi        plots/bounds_<case>_vef_<production_mode>.csv
    convergence (converged, verify_dL)          transport/DM/results_<tag>.npy (reported, not tested)

Tolerances: the rates are vegas Monte Carlo integrals, so L carries a few-percent noise;
the couplings move less (g_lo ~ L^(-1/2) in free streaming). r_nu and L_ref are deterministic.
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

import driver as D
from rates import tag

TOL = {
    "r_nu_km":    1e-4,     # relative
    "L_ref":      1e-4,
    "L_tot":      0.05,     # per coupling, where L_tot >= L_FLOOR * L_ref
    "g_lo":       0.03,
    "g_hi":       0.03,
}
L_FLOOR = 1e-3              # couplings with L_tot below L_FLOOR * L_ref are not compared


def read_snapshot(path):
    """The '# key = value' lines the driver appends to config_snapshot.py."""
    out = {}
    for line in open(path):
        m = re.match(r"#\s*(\w+)\s*=\s*(.+)$", line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def collect(cfg, mode):
    """One row per (mass, coupling) of the run: r_nu, L_ref, L_tot, and the mass's g_lo, g_hi."""
    dirs = D.case_dirs(cfg, mode == "full_bracketed")
    run = dirs["full_root"] if mode.startswith("full") else dirs["ref_root"]
    snap_path = os.path.join(run, "config_snapshot.py")
    if not os.path.exists(snap_path):
        raise SystemExit(f"no run found in {run} (run driver.py first)")
    snap = read_snapshot(snap_path)
    n_in = int(snap["n_in"])
    r_nu = float(snap["r_ns_km_used"])
    L_ref = float(snap["reference_luminosity_used"])
    pmode = getattr(cfg, "production_mode", "full")
    bounds = pd.read_csv(os.path.join(dirs["full_plots"], f"bounds_{cfg.case_name}_vef_{pmode}.csv"))

    rows, conv = [], []
    for mc, mZ in zip(cfg.mchi_list, cfg.mphi_list):
        ts = tag(mc, mZ)
        res = np.load(os.path.join(dirs["full_DM"], f"results_{ts}.npy"), allow_pickle=True)
        b = bounds[(np.isclose(bounds.mchi, mc)) & (np.isclose(bounds.mphi, mZ))]
        g_lo = float(b.g_lo.iloc[0]) if len(b) else np.nan
        g_hi = float(b.g_hi.iloc[0]) if len(b) else np.nan
        for d in res:
            rows.append(dict(mchi=float(mc), mphi=float(mZ), g=float(d["g"]),
                             L_tot=2.0 * float(d["L"][n_in]) * D._L_TO_ERGS,
                             r_nu_km=r_nu, L_ref=L_ref, g_lo=g_lo, g_hi=g_hi))
            if not d.get("skipped", False):
                conv.append((ts, float(d["g"]), bool(d["converged"]), float(d.get("verify_dL", np.nan))))
    return pd.DataFrame(rows), conv


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_test.py")
    ap.add_argument("--mode", choices=("full", "full_bracketed"), default="full")
    ap.add_argument("--expected", default="expected_test.csv")
    ap.add_argument("--make-expected", action="store_true",
                    help="write the expected file from this run instead of comparing")
    args = ap.parse_args()

    cfg = D.load_config(args.config)
    run, conv = collect(cfg, args.mode)

    print("convergence per coupling (reported, not tested):")
    for ts, g, ok, vdl in conv:
        print(f"  {ts}  g = {g:.3e}  converged = {ok}  verify_dL = {vdl:.1e}")

    if args.make_expected:
        run.to_csv(args.expected, index=False)
        print(f"wrote {args.expected} ({len(run)} rows)")
        return

    exp = pd.read_csv(args.expected)
    fails = []

    def check(name, got, want, tol):
        r = rel(got, want)
        ok = r <= tol
        print(f"  {'ok  ' if ok else 'FAIL'} {name}: {got:.6e} (expected {want:.6e}, rel. diff {r:.1e}, tol {tol:g})")
        if not ok:
            fails.append(name)

    for (mc, mZ), e in exp.groupby(["mchi", "mphi"]):
        r = run[np.isclose(run.mchi, mc) & np.isclose(run.mphi, mZ)]
        print(f"\nm_chi = {mc:g} MeV, m_Z' = {mZ:g} MeV")
        if r.empty:
            print("  FAIL: mass missing from the run"); fails.append(f"{mc:g}/{mZ:g} missing"); continue
        check("r_nu [km]", r.r_nu_km.iloc[0], e.r_nu_km.iloc[0], TOL["r_nu_km"])
        check("L_ref [erg/s]", r.L_ref.iloc[0], e.L_ref.iloc[0], TOL["L_ref"])
        for q in ("g_lo", "g_hi"):
            want, got = e[q].iloc[0], r[q].iloc[0]
            if np.isnan(want) and np.isnan(got):
                print(f"  ok   {q}: not constrained (as expected)")
            elif np.isnan(want) or np.isnan(got):
                print(f"  FAIL {q}: {got} (expected {want})"); fails.append(q)
            else:
                check(q, got, want, TOL[q])
        Lref = e.L_ref.iloc[0]
        n_cmp = n_bad = 0
        for _, row in e.iterrows():
            if not np.isfinite(row.L_tot) or row.L_tot < L_FLOOR * Lref:
                continue
            m = r[np.isclose(r.g, row.g, rtol=1e-6, atol=0.0)]   # couplings go far below the default atol
            if m.empty or not np.isfinite(m.L_tot.iloc[0]):
                print(f"  FAIL L_tot: coupling {row.g:.3e} missing"); n_bad += 1; continue
            n_cmp += 1
            d = rel(m.L_tot.iloc[0], row.L_tot)
            if d > TOL["L_tot"]:
                n_bad += 1
                print(f"  FAIL L_tot at g = {row.g:.3e}: {m.L_tot.iloc[0]:.4e} (expected {row.L_tot:.4e}, "
                      f"rel. diff {d:.1e})")
        print(f"  {'ok  ' if n_bad == 0 else 'FAIL'} L_tot(r_nu): {n_cmp - n_bad}/{n_cmp} couplings within "
              f"{TOL['L_tot']:g} (couplings with L_tot >= {L_FLOOR:g} L_ref)")
        if n_bad:
            fails.append("L_tot")

    print("\nTEST " + ("PASSED" if not fails else f"FAILED ({', '.join(dict.fromkeys(fails))})"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
