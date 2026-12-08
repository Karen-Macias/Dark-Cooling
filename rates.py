"""
Rate engine for the DM / Z' pipeline: production, annihilation and chi-nu scattering rates
of a Dirac fermion chi coupled to neutrinos through a vector Z'.

Production/annihilation (Gamma_tilde_offshell): nu nubar <-> chi chibar through the Z' at finite
width, on- and off-shell, with neutrino chemical potentials. Three outputs from the same vegas
samples: the production rate with the partner (chibar) blocking (1 - f_chibar) at the thermal
partner occupation, the same rate without that blocking, and the annihilation rate. The transport
combines the two production rates with the actual partner occupation.

Scattering (Gamma_sc_three): chi nu -> chi nu (t-channel Z'), per-state coeff-2 amplitude, 4D
reduction, computed once at g0 and scaled by (g/g0)^4 in the transport.

Fixed numerical windows (documented, not physics choices):
    production : partner energy E_chibar in [m_chi, m_chi + n_T T], n_T = 50 + 2 max(0, ln(1/g));
                 second-neutrino energy on its full kinematic range [0, E_chi + E_chibar]
    scattering : outer chi momentum p1 in [0, max(1000 MeV, 3 p_chi)], neutrino momentum in [0, 1000 MeV]
    DEAD_RATE  : cells whose largest rate over the coupling grid is below 1e-100 are not fitted

Both stages run on the PRODUCTION momentum grid (grids['p_prod']) — scattering
included — per the unified-pipeline decision, so every rate for a given
(mchi, mphi) shares one momentum axis.

Outputs (keyed by tag(mchi, mphi), summed over flavour channels at transport time):
    production/  <chan>_gamma_em_<tag>_production.npy          shape [N_g, N_r, N_p]
    production/  <chan>_gamma_em_<tag>_production_noblock.npy  shape [N_g, N_r, N_p]
    production/  <chan>_gamma_abs_<tag>_annihilation.npy       shape [N_g, N_r, N_p]
    scattering/<particle>/  <chan>_gamma_sc_out_<tag>_total_elastic.npy      shape [1, N_r, N_p]
    scattering/<particle>/  <chan>_gamma_sc_out_<tag>_transport_elastic.npy  shape [1, N_r, N_p]
    scattering/<particle>/  <chan>_gamma_sc_out_<tag>_absorption.npy         shape [1, N_r, N_p]
    scattering/<particle>/  <chan>_gamma_sc_out_<tag>_drift_pb.npy              shape [1, N_r, N_p]
    scattering/<particle>/  <chan>_gamma_sc_out_<tag>_energy_exchange_pb.npy    shape [1, N_r, N_p]
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import numpy as np          # must come AFTER the os.environ lines
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import vegas

# ===========================================================================
# filename tag (single source of truth; driver imports this)
# ===========================================================================
def tag(mchi, mphi):
    return f"mChi{float(mchi):g}_mZ{float(mphi):g}"


# Rates below this are dead-binned in solve_transport (prod_per_bin < 1e-100):
# they contribute nothing to the luminosity, so we don't fit them either.
DEAD_RATE = 1e-100


# ===========================================================================
# channel metadata (named by flavour and process)
#   name -> (mu1_label, mu2_label, case_type)
#   DM scatters off neutrinos (+mu), antiDM off antineutrinos (-mu),
#   tau (nu_x) shared (mu=0).  Production/annihilation are particle-symmetric.
# ===========================================================================
CHANNELS = {
    "nu_x_ann":      ("x",                    "x",                    "emabs"),
    "nu_e_ann":      ("electron neutrino",    "electron antineutrino","emabs"),
    "nu_mu_ann":     ("muon neutrino",        "muon antineutrino",    "emabs"),
    "nu_x_scat":     ("x",                    "x",                    "scat"),
    "antinu_e_scat": ("electron antineutrino","electron antineutrino","scat"),
    "nu_e_scat":     ("electron neutrino",    "electron neutrino",    "scat"),
    "antinu_mu_scat":("muon antineutrino",    "muon antineutrino",    "scat"),
    "nu_mu_scat":    ("muon neutrino",        "muon neutrino",        "scat"),
}

PROD_CHANNELS = ["nu_e_ann", "nu_mu_ann", "nu_x_ann"]
SCAT_CHANNELS = {
    "DM":     ["nu_e_scat",     "nu_mu_scat",     "nu_x_scat"],
    "antiDM": ["antinu_e_scat", "antinu_mu_scat", "nu_x_scat"],
}

# When zero_mu_numu is set, mu_numu -> 0 makes the muon-neutrino channels
# identical to the tau (nu_x, mu=0) channel, so we compute only electron + tau
# and count tau twice: total = e + 2*tau.  These helpers return (channel, weight)
# pairs used both to decide what to COMPUTE and how to SUM in transport.
def prod_channel_weights(cfg):
    if getattr(cfg, "zero_mu_numu", False):
        return [("nu_e_ann", 1.0), ("nu_x_ann", 2.0)]
    return [("nu_e_ann", 1.0), ("nu_mu_ann", 1.0), ("nu_x_ann", 1.0)]


def scat_channel_weights(cfg, particle):
    if getattr(cfg, "zero_mu_numu", False):
        e = "nu_e_scat" if particle == "DM" else "antinu_e_scat"
        return [(e, 1.0), ("nu_x_scat", 2.0)]
    return [(c, 1.0) for c in SCAT_CHANNELS[particle]]


# Total, particle-INDEPENDENT scattering opacity. Because the chi-nu, chi-nubar,
# chibar-nu, chibar-nubar cross sections are all equal (pure-vector chi coupling,
# t-channel), a single chi (or chibar) scatters off the ENTIRE neutrino background.
# For ONE particle the physical sum is always the six targets
#   nu_e + antinu_e + nu_mu + antinu_mu + nu_x + antinu_x   (total weight 6),
# identical for chi and chibar -- so full transport runs ONCE for chi and is
# doubled in the plot, exactly like the reference. The only question is how many
# of the six are INDEPENDENT computations:
#   normal (mu_numu != 0): nu_x = antinu_x (mu=0) fold to one rate at weight 2;
#       the other four are distinct -> 5 independent:
#           nu_e + antinu_e + nu_mu + antinu_mu + 2*nu_x
#   zero_mu_numu:  nu_mu and antinu_mu are ALSO mu=0, so they equal the mu=0 tau
#       (nu_x) rate and fold into it -- the code reuses the tau rate for the muon
#       channel rather than recomputing it -> 3 independent:
#           nu_e + antinu_e + 4*nu_x
# Returns (channel, dir_key, weight) triples; dir_key selects the folder the
# channel file lives in ('scat_DM' for nu_*, 'scat_antiDM' for antinu_*; the
# shared nu_x sits under 'scat_DM').
def scat_total_weights(cfg):
    if getattr(cfg, "zero_mu_numu", False):
        return [
            ("nu_e_scat",     "scat_DM",     1.0),
            ("antinu_e_scat", "scat_antiDM", 1.0),
            ("nu_x_scat",     "scat_DM",     4.0),
        ]
    return [
        ("nu_e_scat",     "scat_DM",     1.0),
        ("antinu_e_scat", "scat_antiDM", 1.0),
        ("nu_mu_scat",    "scat_DM",     1.0),
        ("antinu_mu_scat","scat_antiDM", 1.0),
        ("nu_x_scat",     "scat_DM",     2.0),
    ]



def _mu_sign(label, mu_e, mu_mu):
    return {
        "electron neutrino":     mu_e,  "electron antineutrino": -mu_e,
        "muon neutrino":         mu_mu, "muon antineutrino":     -mu_mu,
    }.get(label, 0.0)


# ===========================================================================
# shared helpers (verbatim)
# ===========================================================================
def safe_feq(E, T_grid, muc_grid, THRESH=50.0):
    if muc_grid is None:
        muc_grid = np.zeros_like(T_grid)
    ET = (E - muc_grid) / T_grid
    return np.where(ET < THRESH,
                    1.0/(np.exp(np.minimum(ET, THRESH))+1.0),
                    np.exp(-np.maximum(ET, 0.0)))


def sqAmp_tchannel(s, t, mZ, mchi, g_coupling):
    u = 2*mchi**2 - s - t
    return g_coupling**4*((s-mchi**2)**2+(u-mchi**2)**2+2*mchi**2*t)/((t-mZ**2)**2)


def sqAmp_tchannel_local(s, t, u, mphi, mn, g):
    return sqAmp_tchannel(s, t, mphi, mn, g)


def resonant_E4_window(E3, mchi, mphi):
    """E4 range over which s = mphi^2 is reachable for some cos34."""
    if mphi <= 2.0 * mchi:
        return None
    p3 = np.sqrt(max(E3 * E3 - mchi * mchi, 0.0))
    D = np.sqrt(mphi * mphi - 4.0 * mchi * mchi)
    k = E3 * (mphi * mphi - 2.0 * mchi * mchi)
    lo = (k - p3 * mphi * D) / (2.0 * mchi ** 2)
    hi = (k + p3 * mphi * D) / (2.0 * mchi ** 2)
    return max(lo, mchi), hi


# ===========================================================================
# PRODUCTION + ANNIHILATION kernel
#   returns (gamma_production, gamma_annihilation[, gamma_production_noblock])
# ===========================================================================
def Gamma_tilde_offshell(p3, T, params_array, stats, mu1, mu2,
                         neval_train=2000, neval=20000, nitn=10,
                         n_T=None, use_threshold_expansion=True, return_err=False,
                         return_noblock=False):
    # return_noblock=True: also the production rate WITHOUT the partner (chibar) blocking (1 - f4),
    # from the same vegas samples (third output; with return_err a third (mean, sdev) pair).
    Mphis, MNR, Ynu = params_array
    m4, mphi, g = MNR, Mphis, Ynu
    mchi = m4

    MCHI2, MPHI2, G4 = mchi * mchi, mphi * mphi, g ** 4
    xr = MCHI2 / MPHI2
    beta_chi = np.sqrt(1.0 - 4.0 * xr) if 4.0 * xr < 1.0 else 0.0
    width = g ** 2 / (24 * np.pi) * mphi * (2 * (2 * xr + 1) * beta_chi + 3.0)
    mG = mphi * width
    if mG <= 0.0:
        raise ValueError("need Gamma > 0")

    DELTA = 4.0 * MCHI2 - MPHI2
    D0 = DELTA * DELTA + mG * mG
    C_NUM, C_PROP = 0.5 / MCHI2, -8.0 * DELTA / D0
    PCM2_MAX = 1e-4 * min(MCHI2, 0.25 * np.sqrt(D0))

    E3 = np.sqrt(p3 * p3 + MCHI2)
    PREF = (1.0 / (2.0 * E3)) * 2.0 / (2 * np.pi) ** 4
    # No fixed cap on the second-neutrino energy: E2 is sampled per point on its exact
    # kinematic range [0, E3 + E4] (E1 = E3 + E4 - E2 >= 0) inside the integrand below.

    if n_T is None:
        n_T = 50.0 + 2.0 * max(0.0, np.log(1.0 / min(g, 1.0)))
    E4_cap = mchi + n_T * T

    win = resonant_E4_window(E3, mchi, mphi)
    edges = [mchi]
    if win is not None:
        lo, hi = win
        if lo < E4_cap and hi > mchi:
            edges += [min(max(lo, mchi), E4_cap), min(max(hi, mchi), E4_cap)]
    edges.append(E4_cap)
    edges = sorted(set(e for e in edges if mchi <= e <= E4_cap))
    regions = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)
               if edges[i + 1] - edges[i] > 1e-12 * max(1.0, edges[i])]

    def amp_numerator(s, t, u):
        N = (t - MCHI2) ** 2 + (u - MCHI2) ** 2 + 2.0 * MCHI2 * s
        if use_threshold_expansion:
            pcm2 = 0.25 * s - MCHI2
            near = (pcm2 >= 0.0) & (pcm2 <= PCM2_MAX)
            if np.any(near):
                du = (t - u) / s
                N_lo = 16.0 * MCHI2 * MCHI2 * (
                    1.0 + C_NUM * (3.0 * pcm2 + 0.25 * s * du * du) + C_PROP * pcm2
                ) * ((s - MPHI2) ** 2 + mG * mG) / D0
                N = np.where(near, N_lo, N)
        g_spin = 2.0
        return 1.0/g_spin * 4.0 * G4 * N

    def make_integrand(Ea, Eb):
        span = (Eb - Ea) / T
        A = -np.expm1(-span)

        @vegas.batchintegrand
        def f(x):
            x = np.atleast_2d(np.asarray(x, dtype=float))
            out = np.zeros((x.shape[0], 3))

            with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
                if A > 1e-12:
                    E4 = Ea - T * np.log1p(-x[:, 1] * A)
                    jacE4 = T * A / (1.0 - x[:, 1] * A)
                else:
                    E4 = Ea + x[:, 1] * (Eb - Ea)
                    jacE4 = np.full(x.shape[0], Eb - Ea)
                E4 = np.minimum(E4, Eb)
                p4 = np.sqrt(np.maximum(E4 * E4 - MCHI2, 0.0))

                p2max_s = E3 + E4                     # CHANGED: exact range, E1 = E3 + E4 - E2 >= 0
                p2 = x[:, 2] * p2max_s                # CHANGED
                E2 = p2
                ok = (p4 > 0.0) & (p2 > 0.0)
                if not np.any(ok):
                    return out

                s_mid = 2.0 * MCHI2 + 2.0 * E3 * E4
                half = 2.0 * p3 * p4
                s_lo, s_hi = s_mid - half, s_mid + half

                u_lo = (s_lo - MPHI2) / mG
                u_hi = (s_hi - MPHI2) / mG
                den = 1.0 + u_lo * u_hi
                dth = np.arctan((u_hi - u_lo) / den) + np.where(den < 0.0, np.pi, 0.0)
                ok &= dth > 0.0

                tdel = np.tan(x[:, 0] * dth)
                ds_lo = mG * tdel * (1.0 + u_lo * u_lo) / (1.0 - u_lo * tdel)
                ds_lo = np.clip(ds_lo, 0.0, 2.0 * half)
                s = s_lo + ds_lo

                one_minus = ds_lo / half
                one_plus = 2.0 - one_minus
                cos34 = 1.0 - one_minus
                sin34sq = np.clip(one_minus * one_plus, 0.0, None)

                J = 2.0 * E3 * E4 - 2.0 * E2 * E3 - 2.0 * E4 * E2
                Q = 2.0 * MCHI2
                A_ = 2.0 * E2 * (E3 + E4) - s

                pk = p3 + p4 * cos34
                a = -4.0 * p2 * p2 * (p4 * p4 * sin34sq + pk * pk)
                b = 4.0 * p2 * A_ * pk
                c = -A_ * A_ + 4.0 * p4 * p4 * p2 * p2 * sin34sq

                disc = b * b - 4.0 * a * c
                ok &= (a < 0.0) & (disc > 0.0)
                sq = np.sqrt(np.where(ok, disc, 0.0))
                inv2a = 1.0 / np.where(ok, 2.0 * a, 1.0)
                z_plus, z_minus = (-b + sq) * inv2a, (-b - sq) * inv2a
                alpha, beta = -b * inv2a, -sq * inv2a

                zlo = np.maximum(-1.0, z_plus)
                zhi = np.minimum(1.0, z_minus)
                ok &= (zhi > zlo) & (beta > 0.0)

                bsafe = np.where(ok, beta, 1.0)
                ylo = np.clip((zlo - alpha) / bsafe, -1.0, 1.0)
                yhi = np.clip((zhi - alpha) / bsafe, -1.0, 1.0)
                psi_lo, psi_hi = np.arcsin(ylo), np.arcsin(yhi)
                dpsi = psi_hi - psi_lo
                ok &= dpsi > 0.0
                z = alpha + beta * np.sin(psi_lo + x[:, 3] * dpsi)

                cos24 = (2.0 * (p3 * p4 * cos34 - p3 * p2 * z) - Q - J
                         - 2.0 * p4 * p2 * cos34 * z) / (2.0 * p2 * p4) + cos34 * z
                t = MCHI2 - 2.0 * E2 * E4 + 2.0 * p2 * p4 * cos24
                u = MCHI2 - 2.0 * E2 * E3 + 2.0 * p2 * p3 * z

                kern = amp_numerator(s, t, u) / (mG * np.sqrt(np.where(ok, -a, 1.0)))
                phase = E2 / (8.0 * p3)

                E1 = E3 + E4 - E2
                ok &= E1 > 0.0
                f1 = safe_feq(E1, T, mu1)
                f2 = safe_feq(E2, T, mu2)
                f4 = safe_feq(E4, T, 0.0)

                w = jacE4 * p2max_s * dth * dpsi      # CHANGED: per-point E2 range replaces dp2
                base = PREF * phase * kern * w
                v_in = base * f1 * f2 * (1.0 - f4)
                v_out = base * f4 * (1.0 - f2) * (1.0 - f1)
                v_nb = base * f1 * f2                 # production without the partner blocking

            good = ok & np.isfinite(v_in) & np.isfinite(v_out)
            good_in = (base * f1 * f2 > 1e-100) & good
            good_out = (base * f4 > 1e-100) & good
            out[:, 0] = np.where(good_in, v_in, 0.0)
            out[:, 1] = np.where(good_out, v_out, 0.0)
            out[:, 2] = np.where(good_in & np.isfinite(v_nb), v_nb, 0.0)
            return out
        return f

    tot_in = tot_out = tot_nb = 0.0
    var_in = var_out = var_nb = 0.0
    for (Ea, Eb) in regions:
        integ = vegas.Integrator([[0, 1]] * 4)
        fn = make_integrand(Ea, Eb)
        integ(fn, nitn=nitn, neval=neval_train)
        r = integ(fn, nitn=nitn, neval=neval, adapt=True)
        tot_in += r[0].mean;  var_in += r[0].sdev ** 2
        tot_out += r[1].mean; var_out += r[1].sdev ** 2
        tot_nb += r[2].mean;  var_nb += r[2].sdev ** 2

    if return_err:
        if return_noblock:
            return (tot_in, np.sqrt(var_in)), (tot_out, np.sqrt(var_out)), (tot_nb, np.sqrt(var_nb))
        return (tot_in, np.sqrt(var_in)), (tot_out, np.sqrt(var_out))
    if return_noblock:
        return tot_in, tot_out, tot_nb
    return tot_in, tot_out
    
# ===========================================================================
# ELASTIC SCATTERING kernel
#   returns (gamma_total, gamma_transport)
# ===========================================================================
# ===========================================================================
# SCATTERING kernel  chi(p1) nu(p2) -> chi(p3) nu(p4),  out-scatter channel
#
# Route-A analytic reduction (Part II of rate_reduction.pdf): eliminate the
# outgoing neutrino p4 with the delta^4, azimuthal symmetry about p3, then spend
# the on-shell scalar delta on the relative azimuth, keeping z = cos(theta_2) as
# the innermost variable under the 1/sqrt(W) Jacobian.  Master out-scatter rate:
#
#   Gamma_out = 1/(8 E3 (2pi)^4) INT p1 dE1 INT_{-1}^{1} dc1
#                   INT dE2 INT_{z-}^{z+} dz/sqrt(W) * Mbar2(s,t,u) * f4 (1-f2)
#
# with, at fixed (E1, E3, c1, E2, z):
#   t = 2 mchi^2 - 2 E1 E3 + 2 p1 p3 c1         (outer, carried by c1 = cos theta_13)
#   u = mchi^2 - 2 E2 E3 + 2 p3 E2 z            (inner, linear in z)
#   s = 2 mchi^2 - t - u
#   omega = E1 - E3,  |q|^2 = p1^2 + p3^2 - 2 p1 p3 c1
#   R = omega + t/(2 E2),  K = p1 c1 - p3
#   W(z) = a z^2 + b z + c,  a = -|q|^2,  b = 2 R K,  c = p1^2 (1-c1^2) - R^2
#   z = alpha + beta sin(psi)      (psi-map: dz/sqrt(W) = dpsi/sqrt(-a) = dpsi/|q|)
#   E4 = E1 + E2 - E3,  f4 = fFD(E4,mu2),  f2 = fFD(E2,mu2)
#   (nu(4) is the target, nu(2) the final neutrino: same species, same chemical
#    potential. An earlier rewrite had f4 = fFD(E4,0); fixed.)
#
# FIVE rates from ONE shared-kernel pass (they differ only by the outer p1 vs p3
# measure factor and the weight):
#   full total    : (1/8E3(2pi)^4) INT p1 dE1 dc1               [kernel]
#   iso  total    : (p3/8E3(2pi)^4) INT dE1 dc1                 [kernel]
#   iso  transport: (p3/8E3(2pi)^4) INT dE1 (1-c1) dc1          [kernel]
#   drift         : (1/8E3(2pi)^4) INT p1 dE1 dc1  (1-f_FD(E1)) omega         [kernel]
#   energy exch.  : (1/8E3(2pi)^4) INT p1 dE1 dc1  (1-f_FD(E1)) min(1, omega^2/T^2) [kernel]
# The two energy columns carry the Pauli blocking of the outgoing chi, (1 - f_FD(E1,T)),
# mu_chi = 0: without it the kernel's equilibrium is MB and INT f_FD A != 0 (an O(f)
# spurious heating). With it, Q_E = INT J A_b is exact at J = f_FD and for J << 1, with
# an O(f) relative error in between (blocking by the local f_FD instead of J).
# with omega = E1 - E3, the energy the followed chi gains in the out-scatter event
# (p3 -> p1). Drift and energy exchange use the FULL measure (true final phase space):
# the frozen p1 -> p3 measure is itself the omega = 0 approximation.
#   drift A      = Gamma_full <omega>   : net energy per unit time from the bath
#                                          (sign: >0 heated, <0 cooled)
#   energy exch. = rate of collisions that move the energy by >~ T (a collision with
#                  |omega| < T counts as (omega/T)^2 of one): energy-resetting rate
#
# The isoenergetic rates freeze the chi momentum p1 -> p3 in the outer measure
# (justified: heavy chi barely changes momentum) while keeping the full INT dE1
# (the light neutrino carries the energy transfer).  p3 is multiplied on the two
# iso columns after integration.
#
# Fixed momentum windows: p1 in [0, max(1000,3*p3)],
# p2 in [0, 1000], both linear in momentum.  Converting the master INT p1 dE1 to
# the sampled dp1 uses E dE = p dp:
#     full outer measure  INT p1 dE1  = INT (p1^2/E1) dp1     -> weight p1^2/E1
#     iso  outer measure  INT    dE1  = INT (p1/E1)  dp1      -> weight p1/E1
# and E2 = p2 (massless), dE2 = dp2.
#
# amp_numerator returns the coeff-2 (per-state) t-channel |M|^2:
#     2 * g^4 [(s-mchi^2)^2 + (u-mchi^2)^2 + 2 mchi^2 t] / (t-mZ^2)^2
# and the measure carries a single clean 1/sqrt(W) (no spurious factor of 2).
#
# Returns (full_total, iso_total, iso_transport, drift, energy_exchange).
# ===========================================================================
def Gamma_sc_three(p3, T, params_array, stats, mu1, mu2, squared_amplitude,
                   neval=5000, nitn=10):
    Mphis, MNR, Ynu = params_array
    mZ, mchi, g = Mphis, MNR, Ynu
    MCHI2 = mchi * mchi
    E3 = np.sqrt(p3 * p3 + MCHI2)

    # fixed momentum windows (see the module header)
    p1min, p1max = 0.0, max(1000.0, 3.0 * p3)     # partner/incoming chi (integrated)
    p2min, p2max = 0.0, 1000.0                    # incoming neutrino
    dp1, dp2 = p1max - p1min, p2max - p2min

    PREF = 1.0 / (8.0 * E3 * (2.0 * np.pi) ** 4)

    def _fd(E, mu):                                   # vectorized Fermi-Dirac (stats='fd')
        x1 = (E - mu) / T
        big = x1 > 50.0
        return np.where(big, np.exp(-np.where(big, x1, 0.0)),
                        1.0 / (np.exp(np.where(big, 0.0, x1)) + 1.0))

    def amp_numerator(s, t, u):
        # coeff-2 per-state t-channel |M|^2
        g_spin = 2.0
        return 1.0/g_spin * 4.0 * squared_amplitude(s, t, u, mZ, mchi, g)

    @vegas.batchintegrand
    def integrand(x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        out = np.zeros((x.shape[0], 5))
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            # ---- outer chi momentum p1 (linear; measure dp1) -----------------
            p1 = p1min + x[:, 0] * dp1
            E1 = np.sqrt(p1 * p1 + MCHI2)

            # ---- chi-chi scattering cosine c1 = cos(theta_13) ----------------
            c1 = -1.0 + 2.0 * x[:, 1]                 # uniform on [-1,1]
            dc1 = 2.0
            t = 2.0 * MCHI2 - 2.0 * E1 * E3 + 2.0 * p1 * p3 * c1
            omega = E1 - E3
            q2 = p1 * p1 + p3 * p3 - 2.0 * p1 * p3 * c1      # |q|^2 = -a
            ok = (p1 > 0.0) & (q2 > 0.0)

            # ---- inner neutrino energy E2 = p2 (linear; measure dp2) ---------
            p2 = p2min + x[:, 2] * dp2
            E2 = p2
            ok &= E2 > 0.0

            # ---- quadratic W(z) = a z^2 + b z + c ----------------------------
            E2safe = np.where(E2 > 0.0, E2, 1.0)
            R = omega + t / (2.0 * E2safe)
            Kk = p1 * c1 - p3
            a = -q2
            b = 2.0 * R * Kk
            c = p1 * p1 * (1.0 - c1 * c1) - R * R

            disc = b * b - 4.0 * a * c
            ok &= (a < 0.0) & (disc > 0.0)
            sq = np.sqrt(np.where(ok, disc, 0.0))
            inv2a = 1.0 / np.where(a == 0.0, 1.0, 2.0 * a)
            zr1 = (-b - sq) * inv2a
            zr2 = (-b + sq) * inv2a
            z_lo = np.minimum(zr1, zr2)
            z_hi = np.maximum(zr1, zr2)
            z_min = np.maximum(-1.0, z_lo)
            z_max = np.minimum(1.0, z_hi)
            ok &= z_max > z_min

            # ---- psi-map: z = alpha + beta sin(psi), dz/sqrt(W) = dpsi/|q| ----
            alpha = 0.5 * (z_lo + z_hi)
            beta = 0.5 * (z_hi - z_lo)
            betasafe = np.where(beta > 0.0, beta, 1.0)
            ylo = np.clip((z_min - alpha) / betasafe, -1.0, 1.0)
            yhi = np.clip((z_max - alpha) / betasafe, -1.0, 1.0)
            psi_lo = np.arcsin(ylo)
            psi_hi = np.arcsin(yhi)
            dpsi = psi_hi - psi_lo
            ok &= dpsi > 0.0
            psi = psi_lo + x[:, 3] * dpsi
            z = alpha + beta * np.sin(psi)
            sqrt_minus_a = np.sqrt(np.where(ok, q2, 1.0))    # = |q| = sqrt(-a)

            # ---- Mandelstams and amplitude -----------------------------------
            u = MCHI2 - 2.0 * E2 * E3 + 2.0 * p3 * E2 * z
            s = 2.0 * MCHI2 - t - u
            Mbar2 = amp_numerator(s, t, u)

            # ---- statistical factors (out-scatter: f4 (1 - f2)) --------------
            E4 = E1 + E2 - E3
            ok &= E4 > 0.0
            f2 = _fd(E2, mu2)
            f4 = _fd(E4, mu2)           # target neutrino: same species as nu(2)
            # Pauli blocking of the OUTGOING chi (p1), local equilibrium occupation
            # f_FD(E1, T, mu_chi = 0) -- the same f_eq as transport.safe_feq. Applied to
            # the two energy columns only: it makes their kernel obey FD detailed balance,
            #   f3 (1-f1) W_31 = f1 (1-f3) W_13,
            # so INT d^3p f_FD A_b = 0 exactly (the transport's equilibrium is FD).
            # (For the isoenergetic columns the blocking cancels between gain and loss.)
            blk1 = 1.0 - _fd(E1, 0.0)

            # ---- shared kernel * inner measures (bare outer dp1) -------------
            # inner measures folded: dc1, dp2 (=dE2), dpsi ; outer measure dp1.
            # The outer energy measures convert as (E dE = p dp):
            #   full: p1 dE1 = (p1^2/E1) dp1  -> outer weight p1^2/E1
            #   iso :    dE1 = (p1/E1)  dp1   -> outer weight p1/E1
            kernel = Mbar2 / sqrt_minus_a * f4 * (1.0 - f2)
            base = kernel * (dc1 * dp2 * dpsi) * dp1          # bare outer dp1
            good = ok & np.isfinite(base) & (base > 1e-100) #added
            base = np.where(good, base, 0.0)

            E1safe = np.where(E1 > 0.0, E1, 1.0)
            w_full = p1 * p1 / E1safe                          # full outer weight
            w_iso = p1 / E1safe                                # iso  outer weight
            w_tr = 1.0 - c1                                    # transport angular weight
            out[:, 0] = base * w_full                          # full total   (x1)
            out[:, 1] = base * w_iso                           # iso  total   (x p3 later)
            out[:, 2] = base * w_iso * w_tr                    # iso transport(x p3 later)
            # energy moments, FULL measure; omega = E1 - E3 (energy gained by the chi)
            out[:, 3] = base * w_full * blk1 * omega           # drift A_b (chi-blocked)
            out[:, 4] = base * w_full * blk1 * np.minimum(1.0, (omega / T) ** 2)   # energy exchange (chi-blocked)
        return out

    vg = vegas.Integrator([[0, 1], [0, 1], [0, 1], [0, 1]])
    vg(integrand, nitn=nitn, neval=neval)
    r = vg(integrand, nitn=nitn, neval=neval, adapt=True)
    full_total    = PREF * r[0].mean
    iso_total     = PREF * p3 * r[1].mean
    iso_transport = PREF * p3 * r[2].mean
    drift         = PREF * r[3].mean
    energy_exch   = PREF * r[4].mean
    return full_total, iso_total, iso_transport, drift, energy_exch


# ===========================================================================
# multiprocessing worker (module-level so it pickles)
# ===========================================================================
def _worker(args):
    mu_e, mu_mu, T, p3, mphi, mchi, g, stats, mu1_label, mu2_label, case_type, neval, neval_train = args
    mu1 = _mu_sign(mu1_label, mu_e, mu_mu)
    mu2 = _mu_sign(mu2_label, mu_e, mu_mu)
    params = [mphi, mchi, g]
    if case_type == "emabs":
        # production/annihilation -> (em, ann, em_noblock): third = production without the
        # partner blocking, same vegas samples (was a 0.0 pad)
        em, ann, nb = Gamma_tilde_offshell(p3, T, params, stats, mu1, mu2,
                                           neval_train=neval_train, neval=neval,
                                           return_noblock=True)
        return (em, ann, nb)
    elif case_type == "scat":
        # one shared-kernel pass -> (full_total, iso_total, iso_transport, drift, energy_exch).
        #   full_total    = scatter-as-absorption rate (non-isoenergetic, all p1)
        #   iso_total     = isoenergetic total out-scatter opacity  (-> _total_elastic)
        #   iso_transport = isoenergetic transport opacity          (-> _transport_elastic)
        #   drift         = full-measure <omega> rate               (-> _drift)
        #   energy_exch   = full-measure energy-resetting rate      (-> _energy_exchange)
        return Gamma_sc_three(
            p3, T, params, stats, mu1, mu2, sqAmp_tchannel_local, neval=neval)
    raise ValueError(case_type)


def _run_channel(mchi, mphi, p_list, coupling_list, chan, grids, stats="fd", nproc=None):
    """Compute one channel over (coupling x radius x momentum). Returns one
    [N_g, N_r, N_p] array per worker output column:
      production (emabs): (em, ann, em_noblock)  -- third: production without partner blocking
      scattering (scat) : (full_total, iso_total, iso_transport, drift, energy_exch)."""
    mu1_label, mu2_label, ctype = CHANNELS[chan]
    T_list  = grids["T_native"]
    mu_e_l  = grids["mu_e_native"]
    mu_mu_l = grids["mu_m_native"]
    nev  = int(grids.get("_neval", 20000))
    nevt = int(grids.get("_neval_train", 2000))
    n_r, n_p = len(T_list), len(p_list)
    nproc = grids.get("_nproc") or nproc or cpu_count()

    cols = None
    with Pool(processes=nproc) as pool:                # one pool for all couplings
        for g in coupling_list:
            args = [(me, mm, T, p1, mphi, mchi, g, stats, mu1_label, mu2_label, ctype, nev, nevt)
                    for me, mm, T in zip(mu_e_l, mu_mu_l, T_list) for p1 in p_list]
            flat = list(tqdm(pool.imap(_worker, args), total=len(args),
                             desc=f"{chan} mchi={mchi:g} g={g:.1e}"))   # bar per coupling
            arr = np.array(flat)                       # (n_r*n_p, n_cols)
            if cols is None:
                cols = [[] for _ in range(arr.shape[1])]
            for k in range(arr.shape[1]):
                cols[k].append(arr[:, k].reshape(n_r, n_p))
    return tuple(np.array(c) for c in cols)            # [N_g, N_r, N_p] each


# ===========================================================================
# STAGE 1 drivers (called by driver.py)
# ===========================================================================
# ---------------------------------------------------------------------------
# NWA fit helpers (production_mode == "fit")
# ---------------------------------------------------------------------------
def _fit_ABg(g_s, G_s):
    """Per-cell weighted least squares for Gamma = A*g^2 + B*g^4.
    g_s: [k]; G_s: [k, R, P]. Relative weighting toward each cell's dominant
    (large-g) values so the fit captures where the rate actually matters.
    Returns A, B  [R,P]."""
    a, b = g_s**2, g_s**4                                  # [k]
    cell_max = np.maximum(G_s.max(axis=0), 1e-300)         # [R,P]
    # Match solve_transport's dead-bin cut: cells with peak rate < 1e-100 are
    # discarded downstream anyway, so treat them as dead here (A=B=0) instead of
    # fitting them -- which also removes the tiny-rate 1/G^2 overflow at the root.
    valid = cell_max > DEAD_RATE
    Gn = G_s / cell_max[None]                              # normalize -> weights bounded
    w2 = 1.0 / np.maximum(Gn, 1e-6) ** 2

    aa = (a * a)[:, None, None]; ab = (a * b)[:, None, None]; bb = (b * b)[:, None, None]
    Saa = np.sum(w2 * aa, axis=0); Sab = np.sum(w2 * ab, axis=0); Sbb = np.sum(w2 * bb, axis=0)
    Ta  = np.sum(w2 * a[:, None, None] * Gn, axis=0)
    Tb  = np.sum(w2 * b[:, None, None] * Gn, axis=0)
    det = Saa * Sbb - Sab * Sab
    det = np.where(np.abs(det) < 1e-300, 1.0, det)
    An = (Sbb * Ta - Sab * Tb) / det                       # normalized coefficients
    Bn = (Saa * Tb - Sab * Ta) / det
    A = An * cell_max; B = Bn * cell_max                   # rescale back
    keep = valid & np.isfinite(A) & np.isfinite(B)         # drop any residual nan/inf
    return np.where(keep, A, 0.0), np.where(keep, B, 0.0)


def _holdout_err(A, B, g_h, G_h):
    """Reconstruction error at HELD-OUT couplings (not used in the fit).
    This is the real detector: it measures how well A*g^2+B*g^4 predicts
    directly-computed rates it never saw. g_h: [h]; G_h: [h,R,P] -> err [R,P]."""
    pred = A[None] * (g_h**2)[:, None, None] + B[None] * (g_h**4)[:, None, None]
    scale = np.maximum(G_h.max(axis=0), 1e-300)            # per-cell scale from held-out truth
    rel = np.abs(pred - G_h) / np.maximum(G_h, scale * 1e-6)
    return np.max(rel, axis=0)                             # [R,P]


def _compute_cells(mchi, mphi, chan, grids, cells_rp, coupling_idx, p_list, stats, desc="fallback"):
    """Full integral for specific (r,p) cells at specific coupling indices.
    cells_rp: (r_arr, p_arr). Returns dicts keyed (gi,r,p) for em and ann."""
    mu1, mu2, ctype = CHANNELS[chan]
    T = grids["T_native"]; me = grids["mu_e_native"]; mm = grids["mu_m_native"]
    cg = grids["_coupling_grid"]
    nev  = int(grids.get("_neval", 20000)); nevt = int(grids.get("_neval_train", 2000))
    r_arr, p_arr = cells_rp
    jobs = [(me[r], mm[r], T[r], p_list[p], mphi, mchi, cg[gi], stats, mu1, mu2, ctype, nev, nevt)
            for gi in coupling_idx for (r, p) in zip(r_arr, p_arr)]
    with Pool(processes=grids.get("_nproc") or cpu_count()) as pool:
        flat = list(tqdm(pool.imap(_worker, jobs), total=len(jobs),
                         desc=f"{chan} {desc} mchi={mchi:g}"))
    out_em = {}; out_ann = {}; out_nb = {}
    # jobs are ordered gi-major, cell-minor
    k = 0
    for gi in coupling_idx:
        for (r, p) in zip(r_arr, p_arr):
            out_em[(gi, r, p)] = flat[k][0]; out_ann[(gi, r, p)] = flat[k][1]
            out_nb[(gi, r, p)] = flat[k][2]; k += 1
    return out_em, out_ann, out_nb


def _compute_pairs(mchi, mphi, chan, grids, pairs, p_list, stats, desc="fallback>g*"):
    """Full integral for an explicit list of (gi, r, p) triples -- lets each cell
    recompute a DIFFERENT set of couplings (its above-g* region)."""
    if not pairs:
        return {}, {}, {}
    mu1, mu2, ctype = CHANNELS[chan]
    T = grids["T_native"]; me = grids["mu_e_native"]; mm = grids["mu_m_native"]
    cg = grids["_coupling_grid"]
    nev  = int(grids.get("_neval", 20000)); nevt = int(grids.get("_neval_train", 2000))
    jobs = [(me[r], mm[r], T[r], p_list[p], mphi, mchi, cg[gi], stats, mu1, mu2, ctype, nev, nevt)
            for (gi, r, p) in pairs]
    with Pool(processes=grids.get("_nproc") or cpu_count()) as pool:
        flat = list(tqdm(pool.imap(_worker, jobs), total=len(jobs),
                         desc=f"{chan} {desc} mchi={mchi:g}"))
    out_em = {}; out_ann = {}; out_nb = {}
    for (gi, r, p), res in zip(pairs, flat):
        out_em[(gi, r, p)] = res[0]; out_ann[(gi, r, p)] = res[1]; out_nb[(gi, r, p)] = res[2]
    return out_em, out_ann, out_nb

def _zero_A_for_g4(g_s, G_s, A, B, gmax, margin):
    """Force A:=0 and refit B alone (B*g^4) for pure-g^4 cells.
    A cell is pure-g^4 when the g^2 term is negligible at g_max: |A|*gmax^2 <=
    margin*|B|*gmax^4. There the two-term fit's A is an ill-conditioned noise
    artifact that blows up the low-g reconstruction; B is already well
    determined by the large-g samples, so we keep B (refit as one-parameter)
    and zero A. Cells that are NOT g^4-dominated (mixes, pure-g^2) are returned
    unchanged. Uses the same normalization/weighting as _fit_ABg.
    g_s:[k]  G_s:[k,R,P]  A,B:[R,P]  ->  (A,B) [R,P]."""
    g4dom = np.abs(A) * gmax**2 <= float(margin) * np.abs(B) * gmax**4      # [R,P]
    if not np.any(g4dom):
        return A, B
    b = g_s**4                                                             # [k]
    cell_max = np.maximum(G_s.max(axis=0), 1e-300)                         # [R,P]
    Gn = G_s / cell_max[None]
    w2 = 1.0 / np.maximum(Gn, 1e-6) ** 2                                   # same weights as _fit_ABg
    bb = (b * b)[:, None, None]
    Sbb = np.sum(w2 * bb, axis=0)
    Tb  = np.sum(w2 * b[:, None, None] * Gn, axis=0)
    Sbb = np.where(Sbb < 1e-300, 1.0, Sbb)
    B_g4 = (Tb / Sbb) * cell_max                                          # B-only fit, rescaled
    A_new = np.where(g4dom, 0.0, A)
    B_new = np.where(g4dom, B_g4, B)
    B_new = np.where(np.isfinite(B_new), B_new, B)                        # guard
    return A_new, B_new
 

def _fit_channel(mchi, mphi, chan, grids, cfg, stats):
    """Fit path for one channel with a pure-g^2 tier + held-out validation.
    Returns (em_full, ann_full, nb_full [N_g,R,P], report str); nb = production without
    the partner blocking, fitted / validated / recomputed exactly like em.
 
    Cascade per cell:
      * fit A,B from k samples spanning the grid (high end included);
      * if the g^4 term is negligible at g_max (B-margin, i.e. crossover g*
        above the grid), the k samples already over-determine the pure-g^2
        model -> reconstruct A*g^2, NO held-out couplings computed;
      * else compute h held-out couplings for THAT cell, validate, and fall
        back to the full integral if the two-term fit still misses.
    """
    cg = grids["_coupling_grid"]; N_g = len(cg)
    p_list = grids["_p_this"]
    R, P = len(grids["T_native"]), len(p_list)
    gmax = float(cg.max()); margin = float(getattr(cfg, "nwa_gsq_margin", 0.05))
 
    # fit samples span the grid (endpoints included)
    k = int(cfg.nwa_sample_couplings)
    s_idx = np.unique(np.linspace(0, N_g - 1, k).astype(int)); s_set = set(s_idx.tolist())
 
    # held-out couplings at the widest gap midpoints (only computed where B matters)
    h = int(getattr(cfg, "nwa_holdout_couplings", 2))
    gap_mids = [int(round(0.5 * (s_idx[j] + s_idx[j + 1]))) for j in range(len(s_idx) - 1)]
    gap_mids = [m for m in gap_mids if m not in s_set]
    widths = [s_idx[j + 1] - s_idx[j] for j in range(len(s_idx) - 1)]
    order = np.argsort(widths)[::-1]; chosen, seen = [], set()
    for j in order:
        m = int(round(0.5 * (s_idx[j] + s_idx[j + 1])))
        if m not in s_set and m not in seen:
            chosen.append(m); seen.add(m)
        if len(chosen) == h:
            break
    if len(chosen) < h:                                          # fallback if too few gaps
        rem = [i for i in range(N_g) if i not in s_set and i not in seen]
        chosen += rem[:h - len(chosen)]
    h_idx = np.array(sorted(set(chosen)), dtype=int)
 
    # 1) full integral at the k fit samples, all cells
    em_s, ann_s, nb_s = _run_channel(mchi, mphi, p_list, cg[s_idx], chan, grids, stats)  # [k,R,P]
 
    # 2) fit A,B
    A_em, B_em = _fit_ABg(cg[s_idx], em_s); A_an, B_an = _fit_ABg(cg[s_idx], ann_s)
    A_nb, B_nb = _fit_ABg(cg[s_idx], nb_s)
 
    # 3) pure-g^2 test: g^4 contribution at g_max negligible vs g^2 (both em & ann).
    #    zero cells (A=B=0) satisfy this automatically.
    pure_em = np.abs(B_em) * gmax**4 <= margin * np.abs(A_em) * gmax**2
    pure_an = np.abs(B_an) * gmax**4 <= margin * np.abs(A_an) * gmax**2
    pure_nb = np.abs(B_nb) * gmax**4 <= margin * np.abs(A_nb) * gmax**2
    pure = pure_em & pure_an & pure_nb                           # [R,P] -> skip held-out here
 
    # 3b) pure-g^4 guard (mirror of the pure-g^2 test above).
    #     For pure-off-shell cells the {g^2,g^4} basis is ill-conditioned: the
    #     large-g-weighted fit pins B correctly but leaves A unconstrained, so
    #     noise yields a spurious A that dominates the LOW-g reconstruction
    #     (A*g^2 >> B*g^4 as g->0). B is good; only A is wrong. Detect these
    #     cells (g^2 term negligible at g_max, using the good B) and refit them
    #     with A:=0 (one-parameter B*g^4), keeping the good B and dropping the
    #     spurious A. Genuine g^2+g^4 mixes fail this test and are untouched.
    A_em, B_em = _zero_A_for_g4(cg[s_idx], em_s,  A_em, B_em, gmax, margin)
    A_an, B_an = _zero_A_for_g4(cg[s_idx], ann_s, A_an, B_an, gmax, margin)
    A_nb, B_nb = _zero_A_for_g4(cg[s_idx], nb_s,  A_nb, B_nb, gmax, margin)
 
    # 4) held-out couplings, computed ONLY for cells where B matters
    npr_rr, npr_pp = np.where(~pure)
    cg2 = (cg**2)[:, None, None]; cg4 = (cg**4)[:, None, None]
    # em_h/ann_h default to the reconstruction (so pure cells score 0 error), then
    # overwrite the non-pure cells with directly-computed truth.
    em_h = A_em[None] * (cg[h_idx]**2)[:, None, None] + B_em[None] * (cg[h_idx]**4)[:, None, None]
    ann_h = A_an[None] * (cg[h_idx]**2)[:, None, None] + B_an[None] * (cg[h_idx]**4)[:, None, None]
    nb_h = A_nb[None] * (cg[h_idx]**2)[:, None, None] + B_nb[None] * (cg[h_idx]**4)[:, None, None]
    oe_h = oa_h = on_h = {}
    if len(npr_rr) and len(h_idx):
        oe_h, oa_h, on_h = _compute_cells(mchi, mphi, chan, grids, (npr_rr, npr_pp), h_idx, p_list, stats,
                                          desc="holdout")
        hpos = {gi: j for j, gi in enumerate(h_idx)}
        for (gi, r, p), v in oe_h.items(): em_h[hpos[gi], r, p] = v
        for (gi, r, p), v in oa_h.items(): ann_h[hpos[gi], r, p] = v
        for (gi, r, p), v in on_h.items(): nb_h[hpos[gi], r, p] = v
 
    # 5) held-out error (pure cells -> ~0); gate + fallback mask
    if len(h_idx):
        err_em = _holdout_err(A_em, B_em, cg[h_idx], em_h)
        err_an = _holdout_err(A_an, B_an, cg[h_idx], ann_h)
        err_nb = _holdout_err(A_nb, B_nb, cg[h_idx], nb_h)
    else:                                                        # no held-out coupling: nothing to test
        err_em = err_an = err_nb = np.zeros((R, P))
 
    npr = int(cfg.nwa_probe_cells)
    r_probe = np.unique(np.linspace(0, R - 1, npr).astype(int)); p_mid = P // 2
    # Gate on BOTH channels: a cell counts as a probe failure if the production
    # OR the annihilation reconstruction misses (either being wrong is a fit
    # failure for that cell). Previously only err_em was checked, so a channel
    # with a good production fit but a bad annihilation fit slipped through.
    probe_fail = (err_em[r_probe, p_mid] > cfg.nwa_fit_rtol) | \
                 (err_an[r_probe, p_mid] > cfg.nwa_fit_rtol) | \
                 (err_nb[r_probe, p_mid] > cfg.nwa_fit_rtol)
    fail_frac = np.mean(probe_fail)
    fail_frac_em = np.mean(err_em[r_probe, p_mid] > cfg.nwa_fit_rtol)
    fail_frac_an = np.mean(err_an[r_probe, p_mid] > cfg.nwa_fit_rtol)
    if fail_frac > cfg.nwa_probe_maxfail:
        em, ann, nb = _run_channel(mchi, mphi, p_list, cg, chan, grids, stats)
        return em, ann, nb, (f"GATE->full (probe fail {fail_frac:.0%}: "
                             f"em {fail_frac_em:.0%}, ann {fail_frac_an:.0%})")

    fit_ok = ((err_em < cfg.nwa_fit_rtol) & (err_an < cfg.nwa_fit_rtol)
              & (err_nb < cfg.nwa_fit_rtol))                     # pure cells pass (err 0)
 
    # 6) reconstruct the whole grid from the fit (pure cells have B~0 -> effectively A*g^2)
    em_full  = A_em[None] * cg2 + B_em[None] * cg4
    ann_full = A_an[None] * cg2 + B_an[None] * cg4
    nb_full  = A_nb[None] * cg2 + B_nb[None] * cg4
 
    # 7) fallback cells: keep A*g^2 below g* (exact NWA there), recompute ONLY the
    #    couplings above g* (where the two-term fit failed). g_thresh = g*·sqrt(rtol)
    #    is where the g^4 contribution first exceeds the tolerance.
    rr, pp = np.where(~fit_ok); n_fb = len(rr)
    n_recomp = 0
    if n_fb:
        for j, gi in enumerate(s_idx):
            em_full[gi, rr, pp]  = em_s[j, rr, pp]
            ann_full[gi, rr, pp] = ann_s[j, rr, pp]
            nb_full[gi, rr, pp]  = nb_s[j, rr, pp]
        for (gi, r, p), v in oe_h.items():
            if not fit_ok[r, p]: em_full[gi, r, p] = v
        for (gi, r, p), v in oa_h.items():
            if not fit_ok[r, p]: ann_full[gi, r, p] = v
        for (gi, r, p), v in on_h.items():
            if not fit_ok[r, p]: nb_full[gi, r, p] = v
        exact = s_set | set(h_idx.tolist())
        sq = np.sqrt(float(cfg.nwa_fit_rtol))
        pairs = []
        for r, p in zip(rr, pp):
            ae, be = A_em[r, p], B_em[r, p]; aa, ba = A_an[r, p], B_an[r, p]
            an_, bn_ = A_nb[r, p], B_nb[r, p]
            gse = np.sqrt(ae / be) if (ae > 0 and be > 0) else np.inf
            gsa = np.sqrt(aa / ba) if (aa > 0 and ba > 0) else np.inf
            gsn = np.sqrt(an_ / bn_) if (an_ > 0 and bn_ > 0) else np.inf
            gthr = min(gse, gsa, gsn) * sq
            if not np.isfinite(gthr): gthr = 0.0          # can't locate g* -> recompute all
            for gi in range(N_g):
                if gi not in exact and cg[gi] > gthr:
                    pairs.append((gi, r, p))
        oe, oa, on = _compute_pairs(mchi, mphi, chan, grids, pairs, p_list, stats)
        for (gi, r, p), v in oe.items(): em_full[gi, r, p] = v
        for (gi, r, p), v in oa.items(): ann_full[gi, r, p] = v
        for (gi, r, p), v in on.items(): nb_full[gi, r, p] = v
        n_recomp = len(pairs)
 
    # 8) report the breakdown over ALL grid points (cells x couplings):
    #      pure-g4  : cells refit with A:=0 (all couplings carried by B*g^4)
    #      pure-g2  : couplings below g_thresh carried by A*g^2 (g^4 negligible)
    #      recomputed: fallback couplings above g* (fresh integral)
    #      two-term : everything else (genuine A*g^2 + B*g^4 fit)
    sq = np.sqrt(float(cfg.nwa_fit_rtol))
    total = N_g * R * P
    # pure-g4 cells: A was zeroed by _zero_A_for_g4 (A==0 while B>0), in BOTH em & ann
    g4cell = (A_em == 0.0) & (B_em > 0.0) & (A_an == 0.0) & (B_an > 0.0)   # [R,P]
    n_pure_g4 = int(g4cell.sum()) * N_g
    # pure-g2 rescale: couplings below g_thresh, only for NON-g4 cells (g4 has A=0 -> gse=0)
    gse = np.where((A_em > 0) & (B_em > 0), np.sqrt(np.abs(A_em) / np.where(B_em == 0, 1.0, np.abs(B_em))), np.inf)
    gsa = np.where((A_an > 0) & (B_an > 0), np.sqrt(np.abs(A_an) / np.where(B_an == 0, 1.0, np.abs(B_an))), np.inf)
    gthr = np.minimum(gse, gsa) * sq                       # [R,P] per-cell threshold
    below = (cg[:, None, None] <= gthr[None]) & (~g4cell[None])   # exclude g4 cells
    n_pure_g2 = int(below.sum())
    n_fit  = total - n_pure_g2 - n_pure_g4 - n_recomp
    return (em_full, ann_full, nb_full,
            f"{100*n_pure_g2/total:.0f}% pure-g2 rescale, {100*n_pure_g4/total:.0f}% pure-g4, "
            f"{100*n_fit/total:.0f}% two-term fit, {100*n_recomp/total:.0f}% recomputed "
            f"({n_fb} fallback cells)")
 
 

def compute_production_rates(cfg, dirs, grids, force=False):
    """Production (with and without the partner blocking) + annihilation, shared by chi and chibar.
    Uses the production momentum grid.
    production_mode: 'full' (exact per-coupling) or 'fit' (sample+fit+fallback, validated on the whole grid)."""
    stats = getattr(cfg, "stats", "fd")
    grids["_nproc"] = getattr(cfg, "nproc", None)
    mode  = getattr(cfg, "production_mode", "full")
    grids["_coupling_grid"] = cfg.coupling_grid
    grids["_neval"]       = int(getattr(cfg, "production_neval", 20000))
    grids["_neval_train"] = int(getattr(cfg, "production_neval_train", 2000))
    for mchi, mphi, p in zip(cfg.mchi_list, cfg.mphi_list, grids["p_prod"]):
        grids["_p_this"] = p
        for chan, _w in prod_channel_weights(cfg):     # skips nu_mu when zero_mu_numu
            f_em  = os.path.join(dirs["prod"], f"{chan}_gamma_em_{tag(mchi,mphi)}_production.npy")
            f_ann = os.path.join(dirs["prod"], f"{chan}_gamma_abs_{tag(mchi,mphi)}_annihilation.npy")
            f_nb  = os.path.join(dirs["prod"], f"{chan}_gamma_em_{tag(mchi,mphi)}_production_noblock.npy")
            if not force and all(os.path.exists(f) for f in (f_em, f_ann, f_nb)):
                continue
            t0 = time.time()
            if mode == "fit":
                em, ann, nb, report = _fit_channel(mchi, mphi, chan, grids, cfg, stats)
            else:
                em, ann, nb = _run_channel(mchi, mphi, p, cfg.coupling_grid, chan, grids, stats)
                report = "full"
            np.save(f_em, em)
            np.save(f_ann, ann)
            np.save(f_nb, nb)
            print(f"  saved {chan} prod/noblock/ann mchi={mchi:g}  ({time.time()-t0:.1f}s, shape {em.shape}) [{report}]")


def compute_scattering_rates(cfg, dirs, grids, force=False):
    """Scattering rates at g0 (single coupling; scaled by (g/g0)^4 later).
    Computes the minimal set of INDEPENDENT channels and writes each once, in its
    own folder (nu_* -> scat_DM, antinu_* -> scat_antiDM):
      normal      : nu_e, antinu_e, nu_mu, antinu_mu, nu_x   (5 rates)
      zero_mu_numu: nu_e, antinu_e, nu_x                     (3 rates; with mu=0
                    the muon channel equals the tau (nu_x) channel and is reused,
                    so nu_x carries weight 4 in the sum)
    chi and chibar share these rates (all four chi/chibar x nu/nubar cross sections
    are equal), so transport runs once for chi. Saved as [1, N_r, N_p].

    ONE shared-kernel pass per (chan, mchi) yields all FIVE rates, always
    computed together and all saved:
      full_total    -> _absorption.npy         (non-isoenergetic scatter-as-loss)
      iso_total     -> _total_elastic.npy       (isoenergetic total out-scatter)
      iso_transport -> _transport_elastic.npy   (isoenergetic transport opacity)
      drift         -> _drift_pb.npy            (full-measure, chi-blocked Gamma <E1 - E3>, MeV x rate)
      energy_exch   -> _energy_exchange_pb.npy  (full-measure, chi-blocked energy-resetting rate)
    (_pb = with outgoing-chi Pauli blocking.)
    A (chan, mchi) is skipped only when all five files already exist and not force."""
    stats = getattr(cfg, "stats", "fd")
    grids["_nproc"] = getattr(cfg, "nproc", None)
    grids["_neval"]       = int(getattr(cfg, "scattering_neval", 5000))   # scattering's own budget
    grids["_neval_train"] = int(getattr(cfg, "scattering_neval", 5000))   # (kernel ignores train)
    # distinct (channel, folder) pairs; the weights in scat_total_weights are for
    # the transport SUM, not for compute, so they are dropped here.
    channels = []
    for chan, dkey, _w in scat_total_weights(cfg):
        if (chan, dkey) not in channels:
            channels.append((chan, dkey))
    for mchi, mphi, p in zip(cfg.mchi_list, cfg.mphi_list, grids["p_prod"]):
        for chan, dkey in channels:
            out = dirs[dkey]
            f_tot = os.path.join(out, f"{chan}_gamma_sc_out_{tag(mchi,mphi)}_total_elastic.npy")
            f_tr  = os.path.join(out, f"{chan}_gamma_sc_out_{tag(mchi,mphi)}_transport_elastic.npy")
            f_abs = os.path.join(out, f"{chan}_gamma_sc_out_{tag(mchi,mphi)}_absorption.npy")
            f_dr  = os.path.join(out, f"{chan}_gamma_sc_out_{tag(mchi,mphi)}_drift_pb.npy")
            f_ex  = os.path.join(out, f"{chan}_gamma_sc_out_{tag(mchi,mphi)}_energy_exchange_pb.npy")

            if not force and all(os.path.exists(f) for f in (f_tot, f_tr, f_abs, f_dr, f_ex)):
                continue

            t0 = time.time()
            full_total, iso_total, iso_transport, drift, energy_exch = _run_channel(
                mchi, mphi, p, [cfg.g0], chan, grids, stats)   # each [1, N_r, N_p]
            np.save(f_tot, iso_total)
            np.save(f_tr,  iso_transport)
            np.save(f_abs, full_total)
            np.save(f_dr,  drift)
            np.save(f_ex,  energy_exch)
            print(f"  saved {chan} scat mchi={mchi:g}  ({time.time()-t0:.1f}s, "
                  f"shape {iso_total.shape}; total_elastic + transport_elastic + absorption"
                  f" + drift_pb + energy_exchange_pb)")
