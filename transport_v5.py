"""
Radiative-transport solver for the DM / Z' pipeline.

Trimmed from boltzmann_clean_off_shell_corrected_v2.py to only the functions
reachable from the two entry points used by the pipeline:
    coupling_scan                 (full VEF scan)
    coupling_scan_reference_sweep (trapping reference sweep)
Dead variants (solve_transport_og/_og2, old_compute_F_G_factors,
compute_G_from_F, solve_moment_equations_og, compute_regime1_mask) removed.
Physics is byte-for-byte identical to the originals.
"""

import numpy as np
from scipy.integrate import trapezoid, cumulative_trapezoid
from scipy.linalg import solve_banded
from scipy.interpolate import interp1d, make_interp_spline
import matplotlib.pyplot as plt

km2invmev = 5.1e15

# Which reference-sweep cases coupling_scan_reference_sweep computes/returns.
# Set here (not via config) for now. Options:
#   'ann'      : production + annihilation (F=1), scattering off  -> legacy L_*_trap
#   'scatabs'  : same PURE-LOSS structure, but fed the NON-ISOENERGETIC
#                scatter-as-absorption rate (paper-style: any scatter removes the
#                DM, energy transfer allowed).
# Use any subset, e.g. ('ann', 'scatabs','scatloss', 'scatloss_tr').
REFERENCE_CASES = {'scatabs', 'ann'}   # edit here to choose which reference cases run

def compute_weights(dtau):
    """
    Weights for piecewise-linear formal solution:
        f_{i+1} = f_i*exp(-dtau) + alpha*S_i + beta*S_{i+1}

    beta  = [1-(1+dtau)*exp(-dtau)] / dtau
    alpha = 1 - exp(-dtau) - beta

    Taylor expansion for dtau < THRESH to avoid cancellation.
    """
    THRESH = 1e-4
    alpha  = np.empty_like(dtau, dtype=float)
    beta   = np.empty_like(dtau, dtype=float)

    thick = dtau >= THRESH
    thin  = ~thick

    if np.any(thick):
        d = dtau[thick]
        e = np.exp(-d)
        beta[thick]  = (1.0 - (1.0 + d) * e) / d
        alpha[thick] = 1.0 - e - beta[thick]

    if np.any(thin):
        d  = dtau[thin]
        d2 = d*d; d3 = d2*d; d4 = d3*d
        beta[thin]  = d/2.0 - d2/3.0  + d3/8.0  - d4/30.0
        alpha[thin] = d/2.0 - d2/6.0  + d3/24.0 - d4/120.0

    return alpha, beta

def _hat_moment_weights(mu, k):
    """w_j^(k) = int mu^k phi_j(mu) dmu for the linear hat basis on nodes mu.

    Evaluated with the substitution mu = a + t*h, t in [0,1], which is free of
    the catastrophic cancellation that a difference-of-powers form suffers when
    adjacent nodes are nearly degenerate (core rays crowd near mu = 1).
    All contributions are manifestly non-negative for a <= b, so the weights
    are positive by construction.
    """
    n = len(mu)
    w = np.zeros(n)

    def rising(a, h, k):      # int_a^{a+h} mu^k (mu-a)/h dmu
        if k == 0: return h / 2.0
        if k == 1: return h * (a / 2.0 + h / 3.0)
        if k == 2: return h * (a * a / 2.0 + 2.0 * a * h / 3.0 + h * h / 4.0)
        raise ValueError(k)

    def falling(a, h, k):     # int_a^{a+h} mu^k (a+h-mu)/h dmu
        if k == 0: return h / 2.0
        if k == 1: return h * (a / 2.0 + h / 6.0)
        if k == 2: return h * (a * a / 2.0 + a * h / 3.0 + h * h / 12.0)
        raise ValueError(k)

    for j in range(n):
        if j > 0:
            h = mu[j] - mu[j - 1]
            if h > 0.0:
                w[j] += rising(mu[j - 1], h, k)
        if j < n - 1:
            h = mu[j + 1] - mu[j]
            if h > 0.0:
                w[j] += falling(mu[j], h, k)
    return w

def build_angular_weights(r, b_core=None):
    """Tangent-ray angular quadrature, per-moment weights, descending mu.

    Ray set: core rays (b < r[0]) plus tangent rays b = r_j for j <= i.
    Including j = i puts a real ray at mu = 0 (Rampp & Janka Sect. 3.4.3),
    which removes the need for a phantom node and the weight folding.
    """
    b_core_arr = np.array([]) if b_core is None else np.asarray(b_core, float)

    ang_weights = []
    for i, ri in enumerate(r):
        b_all = np.concatenate([b_core_arr, r[:i + 1]])     # note i+1
        if len(b_all) == 0:
            e = np.array([])
            ang_weights.append((e, e, e, e, e))
            continue

        mu_all = np.sqrt(np.maximum(0.0, 1.0 - (b_all / ri) ** 2))
        order  = np.argsort(mu_all)
        mu_asc = mu_all[order]

        if len(mu_asc) == 1:
            a = np.array([mu_asc[0]])
            bw = np.array([0.5 * mu_asc[0] ** 2])
            c = np.array([mu_asc[0] ** 3 / 3.0])
        else:
            a  = _hat_moment_weights(mu_asc, 0)
            bw = _hat_moment_weights(mu_asc, 1)
            c  = _hat_moment_weights(mu_asc, 2)

        desc = order[::-1]
        ang_weights.append((mu_all[desc], a[::-1], b_all[desc],
                            bw[::-1], c[::-1]))
    return ang_weights

def integrate_ray(b, r, chi_ray, S_iso, S_aniso_coef, E_over_p):
    """
    Integrate formal solution along ray with impact parameter b.

    The source along the ray includes both isotropic and anisotropic components:

        S(r, mu) = S_iso(r) + mu * S_aniso_coef(r)

    where mu(s) = s / sqrt(b^2 + s^2) varies along the ray. At each node on
    the s-grid, the local mu is computed from the geometry and the full
    source is evaluated. The piecewise-linear-in-tau formal solution weights
    (alpha, beta) are then applied to this mu-dependent S.

    Parameters
    ----------
    b              : impact parameter
    r              : [N_r] radial grid
    chi_ray        : [N_r] total extinction G*Gamma_prod + F*kappa_ann + phi_0
    S_iso          : [N_r] isotropic source component (G*Gamma_prod + phi_0*J)/chi_ray
    S_aniso_coef   : [N_r] anisotropic source coefficient 3*phi_1*H/chi_ray
    E_over_p       : E/p for the current momentum bin

    Returns
    -------
    f_out[N_r], f_in[N_r], tau_out[N_r].
    """
    N_r = len(r)
    idx = np.where(r >= b)[0] #indices where the ray intersects this radial shell
    if len(idx) == 0:
        return np.zeros(N_r), np.zeros(N_r), np.zeros(N_r) #if ray doesnt intersect

    s_pos   = np.sqrt(r[idx]**2 - b**2) #positive branch, outgoing direction along the ray
    s_neg = -s_pos[::-1] #negative branch, incoming direction
    s_grid  = np.concatenate([s_neg, s_pos]) #from -smax to smax

    # Mirror source components across the tangent point.
    # On the s < 0 leg, the underlying r values are the same as on s > 0
    # but the propagation direction is reversed (mu changes sign).
    S_iso_grid    = np.concatenate([ S_iso[idx][::-1],         S_iso[idx]])
    S_aniso_grid  = np.concatenate([ S_aniso_coef[idx][::-1],  S_aniso_coef[idx]])

    # Local mu at each s-node (signed: negative on inward leg).
    mu_grid = s_grid / np.sqrt(b**2 + s_grid**2)

    # Full source at each node: isotropic part + mu * anisotropic coefficient.
    S_grid = S_iso_grid + mu_grid * S_aniso_grid

    n  = len(s_grid)
    ds = np.diff(s_grid)

    s_mid   = 0.5 * (s_grid[:-1] + s_grid[1:])
    r_mid   = np.sqrt(b**2 + s_mid**2)
    j_mid   = np.searchsorted(r, r_mid, side='left')
    j_mid   = np.clip(j_mid, 0, N_r - 1)
    chi_mid = chi_ray[j_mid]

    Source_mid   = 0.5 * (S_grid[:-1] + S_grid[1:])
    dtau     = np.maximum(E_over_p * chi_mid * ds, 0.0)
    exp_dtau = np.exp(-dtau)
    alpha, beta = compute_weights(dtau)

    #-----
    # thick = (dtau >= 30) & (dtau > 1e6 * Source_mid) 
    # thin  = ~thick

    # if np.any(thick):
    #     # print('very high optical depth!')
    #     # print(exp_dtau[thick])
    #     a = 1.0
    #     b = 0.0
    #     beta[thick]  = b
    #     alpha[thick] = a

    # if np.any(thin):
    #     beta[thin]  = beta[thin]
    #     alpha[thin] = alpha[thin]
    #-----

    f_grid    = np.zeros(n)
    f_grid[0] = 0.0
    for i in range(n - 1):
        f_grid[i+1] = (f_grid[i] * exp_dtau[i]
                       + alpha[i] * S_grid[i]
                       + beta[i]  * S_grid[i+1])
    # if np.any(thick):
    #     if np.any(f_grid[:-1][thick])<0:
    #         print('f grid: ', f_grid[:-1][thick])
        
    n_shells = len(idx)

    dtau_out     = dtau[n_shells:]
    tau_cumright = np.concatenate([np.cumsum(dtau_out[::-1])[::-1], [0.0]])

    tau_out_ray = np.zeros(N_r)
    tau_out_ray[idx] = tau_cumright[:n_shells]

    f_in  = np.zeros(N_r);  f_in[idx]  = f_grid[:n_shells][::-1]
    f_out = np.zeros(N_r);  f_out[idx] = f_grid[n_shells:]
    return f_out, f_in, tau_out_ray

def compute_moments(f_out, f_in, tau_out, ang_weights):
    """J, H, K, tau_avg from per-moment weights.

    NOTE: no explicit mu_j or mu_j**2 factors here -- the mu powers are already
    contained in the b and c weight sets.
    """
    N_r = f_out.shape[1]
    J = np.zeros(N_r); H = np.zeros(N_r)
    K = np.zeros(N_r); tau_avg = np.zeros(N_r)
    for i in range(N_r):
        entry = ang_weights[i]
        mu_j = entry[0]
        if len(mu_j) == 0:
            continue
        a_j, bw_j, c_j = entry[1], entry[3], entry[4]
        n = len(mu_j)
        fo = f_out[:n, i]; fi = f_in[:n, i]; to = tau_out[:n, i]
        J[i]       = 0.5 * np.dot(a_j,  fo + fi)
        H[i]       = 0.5 * np.dot(bw_j, fo - fi)
        K[i]       = 0.5 * np.dot(c_j,  fo + fi)
        tau_avg[i] = np.dot(a_j, to)
    return J, H, K, tau_avg

def compute_luminosity(r, H, p, E, g_s):
    """
    L(r) = 4*pi*r^2 * (g_s/2*pi^2) * int H(r,p)*E*p^2 dE
    """
    integrand = H * E[np.newaxis, :] * p[np.newaxis, :]**2
    H_energy  = trapezoid(integrand, E, axis=1)
    return 4.0 * np.pi * r**2 * (g_s / (2.0 * np.pi**2)) * H_energy

def safe_feq(E, T_grid, THRESH=50.0):
    ET = E[np.newaxis, :] / T_grid[:, np.newaxis]
    return np.where(ET < THRESH,
                    1.0/(np.exp(np.minimum(ET, THRESH))+1.0),
                    np.exp(-ET))

def _safe_feq_Tscalar(E, T, THRESH=50.0):
    ET = E/ T
    return np.where(ET < THRESH,
                    1.0/(np.exp(np.minimum(ET, THRESH))+1.0),
                    np.exp(-ET))

def chibar_energy_limits(E3, mass, mphi):
    if mphi <= 2.0 * mass:
        return None, None
    p3 = np.sqrt(max(E3**2 - mass**2, 0.0))
    D  = np.sqrt(mphi**2 - 4.0*mass**2)
    k  = E3 * (mphi**2 - 2.0*mass**2)
    E4_minus = (k - p3*mphi*D) / (2.0*mass**2)
    E4_plus  = (k + p3*mphi*D) / (2.0*mass**2)
    E4_lower = max(E4_minus, mass)
    E4_upper = E4_plus
    if E4_upper <= E4_lower:
        return None, None
    return E4_lower, E4_upper

def _chi_width(g, mass, mphi):
    """Mediator width Gamma(g), identical to Gamma_tilde_offshell."""
    xr = mass * mass / (mphi * mphi)
    beta = np.sqrt(1.0 - 4.0 * xr) if 4.0 * xr < 1.0 else 0.0
    return g * g / (24.0 * np.pi) * mphi * (2.0 * (2.0 * xr + 1.0) * beta + 3.0)

def _trapz_rows(y, x):
    """Trapezoid along axis 1 with a per-row abscissa x (both [N_p, n_nodes])."""
    return np.sum(0.5 * (y[:, 1:] + y[:, :-1]) * (x[:, 1:] - x[:, :-1]), axis=1)

def I_bw(E3, E4, mchi, M, Gamma, nwa_ratio=1e-3):

    E3 = np.asarray(E3)
    E4 = np.asarray(E4)

    p3_1d = np.sqrt(np.maximum(E3**2 - mchi**2, 0.0))
    p3 = np.broadcast_to(p3_1d[..., None], E4.shape)

    p4 = np.sqrt(np.maximum(E4**2 - mchi**2, 0.0))

    pp = 2.0 * p3 * p4

    M2 = M**2
    MGamma = M * Gamma

    s0 = 2.0 * mchi**2 + 2.0 * E3[..., None] * E4
    smin = s0 - pp
    smax = s0 + pp

    I = np.zeros_like(E4, dtype=float)

    # ------------------------------------------------------------
    # NWA FIRST
    # ------------------------------------------------------------
    resonant = (smin < M2) & (M2 < smax)

    distance = np.minimum(M2 - smin, smax - M2)

    nwa = (
        resonant
        & (pp > 0.0)
        & (MGamma < nwa_ratio * distance)
    )

    I[nwa] = (
        2.0 * np.pi * M * (M2 + 2.0 * mchi**2)
        / (3.0 * p3[nwa] * p4[nwa] * Gamma)
    )

    # ------------------------------------------------------------
    # Exact only for non-NWA points
    # ------------------------------------------------------------
    exact = (~nwa) & (pp > 0.0)

    Amin = smin - M2
    Amax = smax - M2

    log_term = np.log(
        (Amax**2 + MGamma**2)
        / (Amin**2 + MGamma**2)
    )

    atan_term = (
        np.arctan(Amax / MGamma)
        - np.arctan(Amin / MGamma)
    )

    I_exact = (
        8.0 / 3.0
        + 2.0 * (M2 + mchi**2) / (3.0 * p3 * p4) * log_term
        + 2.0 * M * (M2 + 2.0 * mchi**2)
        / (3.0 * p3 * p4 * Gamma) * atan_term
    )

    I[exact] = I_exact[exact]

    # ------------------------------------------------------------
    # p3*p4 = 0
    # ------------------------------------------------------------
    zero_pp = (pp == 0.0)

    I_zero = (
        (8.0 / 3.0)
        * s0 * (s0 + 2.0 * mchi**2)
        / ((s0 - M2)**2 + MGamma**2)
    )

    I[zero_pp] = I_zero[zero_pp]

    return I

def compute_F_G_factors(J, p, mass, mphi, T_grid, g=None, n_E4=400,
                        f_max=np.inf, return_diag=False):
    """
    Off-shell annihilation partner-occupancy factor F, per (r, p3).
 
    F rescales the (equilibrium-partner) annihilation opacity kappa_ann for the
    ACTUAL, non-equilibrium partner (chibar) occupation:
 
        F(r, E3) = [ INT w(E3,E4) J(r,E4)   dE4 ]
                 / [ INT w(E3,E4) f_eq(r,E4) dE4 ]
 
    The weight is the ANGLE-INTEGRATED Breit-Wigner (arctan of the propagator
    over cos34), so the resonance is treated at finite width mG = mphi*Gamma(g):
 
        s_mid = 2 mchi^2 + 2 E3 E4 ,  half = 2 p3 p4
        P(E3,E4) = [ atan((s_mid+half - mphi^2)/mG)
                   - atan((s_mid-half - mphi^2)/mG) ] / half
        w = p4 * E4^2 * P
 
    This single form covers on- and off-shell: as mG -> 0, P collapses onto the
    on-shell top-hat over the resonant E4 window; at finite mG it spreads. There
    is no cover switch and no branch.
 
    Design (all agreed):
      * ALWAYS off-shell -- one code path.
      * Integrate w*J directly. We never build x = J/f_eq (its tail spans
        hundreds of decades) and never rely on the feq*(J/feq) cancellation,
        which the old code did inconsistently (interp of J/feq at grid nodes,
        re-multiplied by feq at the E4 nodes).
      * E4 nodes are refined per E3 around the resonant window [E4l, E4u]
        (via chibar_energy_limits), the way the rate kernel places its edges --
        plus a broad geomspace base. Not a uniform linspace.
      * The propagator P is RADIUS/T-INDEPENDENT (depends only on kinematics and
        mG(g)); built once as [N_p, n_nodes] and reused across all radii. Only
        f_eq(E4,T) and the J interpolation are per-radius.
      * chi carries NO chemical potential -> plain Fermi-Dirac.
      * G is not used downstream; returned as ones for interface compatibility.
 
    Notes / open items:
       * f_max: F = actual/equilibrium partner density CAN exceed 1 when the
        partner is non-thermally over-dense (free-streaming spike above the local
        f_eq). If kappa_ann is the EQUILIBRIUM-partner rate (detailed balance,
        kappa_ann_0=None), that enhancement is physical and f_max should be
        np.inf. Default here is 1.0 to preserve the OLD capped behaviour until
        the normalization question is settled -- flip to np.inf to allow F>1.
        (The separate cold-zone finite/underflow artifact is handled by flooring
        the denominator below; it is NOT what f_max controls.)
    """
    N_r, N_p = len(T_grid), len(p)
    Fout = np.ones((N_r, N_p))
    Gout = np.ones((N_r, N_p))                 # vestigial
 
    # Need a finite mediator width to build the propagator. Without g (or with
    # mphi <= 2 mchi, no s-channel pole) there is no off-shell weight to form;
    # return the neutral (no-correction) factor.
    if g is None or mphi <= 2.0 * mass:
        return Fout, Gout, None, None
    mG = mphi * _chi_width(g, mass, mphi)
    if not (mG > 0.0):
        return Fout, Gout, None, None
 
    MPHI2 = mphi * mphi
    E3 = np.sqrt(p * p + mass * mass)                       # [N_p]
    p3 = np.sqrt(np.maximum(E3 * E3 - mass * mass, 0.0))    # [N_p]
 
    # --- E4 nodes: broad geomspace base + per-E3 refinement in [E4l, E4cap] ----
    Tmax  = float(np.max(T_grid))
    n_T   = 50.0 + 2.0 * max(0.0, np.log(1.0 / min(g, 1.0)))
    E4cap = mass + n_T * Tmax                               # fixed (Tmax): rows share shape
    n_base = max(int(n_E4) // 2, 128)
    n_win  = max(int(n_E4) - n_base, 128)
    base = np.geomspace(mass * (1.0 + 1e-9), E4cap, n_base)  # [n_base]
 
    E4 = np.empty((N_p, n_base + n_win))
    for k in range(N_p):
        win = chibar_energy_limits(E3[k], mass, mphi)       # (E4l, E4u) or (None, None)
        if win is None or win[0] is None:
            lo, hi = mass, E4cap
        else:
            lo = min(max(win[0], mass), E4cap)
            hi = min(max(win[1], lo + 1e-9), E4cap)         # clamp the (huge) upper edge to E4cap
        wl = np.linspace(lo, hi, n_win)                     # dense across the on-grid window
        E4[k] = np.sort(np.concatenate((base, wl)))         # dup nodes -> zero-width bins, harmless
    p4 = np.sqrt(np.maximum(E4 * E4 - mass * mass, 0.0))    # [N_p, n_nodes]
 
    # --- angle-integrated Breit-Wigner weight P  (RADIUS-INDEPENDENT) ----------
    # s_mid = 2.0 * mass * mass + 2.0 * E3[:, None] * E4      # [N_p, n_nodes]
    # half  = 2.0 * p3[:, None] * p4
    # with np.errstate(divide='ignore', invalid='ignore'):
    #     P = (np.arctan((s_mid + half - MPHI2) / mG)
    #          - np.arctan((s_mid - half - MPHI2) / mG)) / half
    # P = np.where(half > 1e-300, P, 0.0)
    # P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    # w = p4 * E4 * E4 * P                                    # [N_p, n_nodes] kernel (no |M|^2)

    # --- angle-integrated annihilation kernel -------------------------------
    Gamma = _chi_width(g, mass, mphi)
    
    I = I_bw(
        E3,
        E4,
        mass,
        mphi,
        Gamma
    )
    
    w = p4 * I
    
    # --- per-radius occupation integrals --------------------------------------
    NJ  = np.zeros((N_r, N_p))
    NEQ = np.zeros((N_r, N_p))
    for i in range(N_r):
        Ti = float(T_grid[i])
        Jrow = np.maximum(J[i, :], 0.0)
        good = Jrow > 0.0
        if good.sum() >= 2:
            # interpolate log J(E3) and evaluate at the E4 nodes; integrate w*J.
            lJ = interp1d(E3[good], np.log(Jrow[good]), kind='linear',
                          bounds_error=False,
                          fill_value=(np.log(Jrow[good][0]), np.log(Jrow[good][-1])))
            J4 = np.exp(lJ(E4))                             # [N_p, n_nodes]
        elif good.sum() == 1:
            J4 = np.full_like(E4, Jrow[good][0])
        else:
            continue                                        # J == 0 row -> NJ=0 -> F=1 later
        feq4 = _safe_feq_Tscalar(E4, Ti)                         # [N_p, n_nodes]
        NJ[i]  = _trapz_rows(w * J4,   E4)
        NEQ[i] = _trapz_rows(w * feq4, E4)
 
    # --- assemble F -----------------------------------------------------------
    #neq_max = float(np.max(NEQ)) if NEQ.size else 0.0
    #floor   = neq_max * 1e-25 if np.isfinite(neq_max) and neq_max > 0.0 else 0.0
    with np.errstate(divide='ignore', invalid='ignore'):
        F = NJ / NEQ
    # cold/dead zone: equilibrium partner density negligible -> annihilation off,
    # F irrelevant (kappa_ann ~ 0 there) -> set neutral 1.0 (NOT NJ/floor).
    #F = np.where(NEQ > floor, F, 1.0)
    F = np.where(np.isfinite(F), F, 1.0)
    F = np.clip(F, 0.0, f_max)                              # lower: occupation >= 0; upper: OPEN (see f_max)
    Fout = F
 
    if return_diag:
        return Fout, Gout, NJ, NEQ
    return Fout, Gout, None, None

def compute_F_G_factors_legacy(J, p, mass, mphi, T_grid, g=None, n_E4=20,
                        n_E4_off=200, return_diag=False):
    """
    F, G correction factors per (r, p3).

    `cover` (fraction of the on-shell partner window that lies on the momentum
    grid) is the switch:

      * cover > 0  -> ORIGINAL on-shell window integral (unchanged, validated):
          F = clip(int_window w f_eq x dE4 / int_window w f_eq dE4, 0, 1),  w = p4 E4^2

      * cover == 0 -> the on-shell pole needs an unproducible (off-grid) partner,
        so annihilation is purely off-shell (g^4). Replace the old blanket F=1
        with the off-shell partner weight on the on-grid thermal range, which
        reproduces the stored annihilation rate's E4-profile:
          w_off(E4) = p4 E4^2 * P(E4),
          P(E4) = [atan((s_hi-mphi^2)/mG) - atan((s_lo-mphi^2)/mG)] / (2 p3 p4),
          s_{lo,hi} = 2 mchi^2 + 2 E3 E4 -/+ 2 p3 p4,   mG = mphi * Gamma(g),
        over E4 in [mchi, mchi + n_T T]  (rate's own on-grid cap).

    If g is None the off-shell branch is unavailable and cover==0 cells keep the
    original F=1 (old behaviour exactly). G is only defined in the on-shell branch.
    """
    N_r, N_p = len(T_grid), len(p)
    F     = np.ones((N_r, N_p))
    G     = np.ones((N_r, N_p))
    cover = np.zeros((N_r, N_p))
    branch = np.zeros((N_r, N_p), dtype=np.int8)

    if mphi <= 2.0 * mass:
        return (F, G, cover, branch) if return_diag else (F, G, None, None)

    THRESH = 50.0

    def _feq(E, T):
        ET = E / T
        return np.where(ET < THRESH, 1.0 / (np.exp(np.minimum(ET, THRESH)) + 1.0),
                        np.exp(-ET))

    mG = mphi * _chi_width(g, mass, mphi) if g is not None else None
    E3all  = np.sqrt(p**2 + mass**2)
    E_grid = E3all

    for i in range(N_r):
        T = T_grid[i]

        x_row = J[i, :] / np.maximum(_feq(E_grid, T), 1e-300)
        good  = np.isfinite(x_row) & (x_row >= 0.0)
        if good.sum() >= 2:
            xi = interp1d(E_grid[good], x_row[good], kind='linear',
                          bounds_error=False,
                          fill_value=(x_row[good][0], x_row[good][-1]))
        elif good.sum() == 1:
            xi = (lambda E, _v=x_row[good][0]: np.full(np.shape(E), _v))
        else:
            continue
        E_lo_g, E_hi_g = E_grid[good][0], E_grid[good][-1]

        for k in range(N_p):
            E3 = E3all[k]
            E4l, E4u = chibar_energy_limits(E3, mass, mphi)
            if E4l is None:
                cover[i, k] = 0.0
            else:
                E4cap = min(E4u, E4l + 80.0 * T)
                E4g   = np.linspace(E4l, E4cap, n_E4)
                cover[i, k] = np.mean((E4g >= E_lo_g) & (E4g <= E_hi_g))

            if cover[i, k] > 0.0:
                # ---- ORIGINAL on-shell window branch (verbatim) ----
                p4g   = np.sqrt(np.maximum(E4g**2 - mass**2, 0.0))
                w     = p4g * E4g**2
                feq4  = _feq(E4g, T)
                x4    = np.clip(xi(E4g), 0.0, None)
                N_tot = trapezoid(w,             E4g)
                N_eq  = trapezoid(w * feq4,      E4g)
                N_J   = trapezoid(w * feq4 * x4, E4g)
                if N_eq > 1e-300 and np.isfinite(N_J / N_eq):
                    F[i, k] = np.clip(N_J / N_eq, 0.0, 1.0)
                else:
                    F[i, k] = 1.0
                denom_G = N_tot - N_eq
                if denom_G > 1e-300:
                    G[i, k] = np.clip((N_tot - N_J) / denom_G, 1.0, N_tot / denom_G)

            elif mG is not None:
                # ---- OFF-SHELL branch: replaces the old blanket F=1 ----
                p3 = np.sqrt(max(E3**2 - mass**2, 0.0))
                if p3 <= 0.0:
                    continue
                branch[i, k] = 1
                n_T   = 50.0 + 2.0 * max(0.0, np.log(1.0 / min(g, 1.0)))
                E4cap = mass + n_T * T
                E4o   = np.linspace(mass + 1e-9, E4cap, n_E4_off)
                p4o   = np.sqrt(np.maximum(E4o**2 - mass**2, 0.0))
                s_mid = 2.0 * mass**2 + 2.0 * E3 * E4o
                half  = 2.0 * p3 * p4o
                P     = (np.arctan((s_mid + half - mphi**2) / mG)
                         - np.arctan((s_mid - half - mphi**2) / mG)) / np.maximum(half, 1e-300)
                w     = p4o * E4o**2 * P
                feq4  = _feq(E4o, T)
                x4    = np.clip(xi(E4o), 0.0, None)
                N_eq  = trapezoid(w * feq4,      E4o)
                N_J   = trapezoid(w * feq4 * x4, E4o)
                if N_eq > 1e-300 and np.isfinite(N_J / N_eq):
                    F[i, k] = np.clip(N_J / N_eq, 0.0, 1.0)
                else:
                    F[i, k] = 1.0
            # else (cover==0 and g is None): F stays 1 -> original behaviour

    if return_diag:
        return F, G, cover, branch
    return F, G, None, None


def build_ray_chi_S(Gamma_prod, kappa_ann, phi_0, phi_1, J, H, F, G,
                    pauli_blocking_chi=True, init_regime=None):
    """
    Build chi_ray and the two source components (isotropic + anisotropic)
    for the formal solution along rays.

    The scattering collision term truncated at Legendre order l=1 is:

        C_scat(r, p, mu) = phi_0(J - f) + 3 * phi_1 * H * mu

    Combined with absorption/emission this gives total extinction and a
    source S(r, mu) = S_iso(r) + mu * S_aniso_coef(r):

        chi_ray      = G*Gamma_prod + F*kappa_ann + phi_0   [pb]
                     =               F*kappa_ann + phi_0    [nopb]

        S_iso        = (G*Gamma_prod + phi_0 * J) / chi_ray  [pb]
                     = (  Gamma_prod + phi_0 * J) / chi_ray  [nopb]

        S_aniso_coef = 3 * phi_1 * H / chi_ray

    phi_0 is the total isotropic scattering opacity (zeroth Legendre moment
    of the kernel), entering both as extinction and as the isotropic
    in-scattering source. phi_1 is the first Legendre moment, entering only
    as the anisotropic in-scattering source weighted by mu in integrate_ray.
    The transport opacity kappa_tr = phi_0 - phi_1 enters separately in the
    moment-equation flux damping (chi_flux), not in the ray sweep.

    Parameters
    ----------
    Gamma_prod, kappa_ann : [N_r, N_p] or [N_r]
    phi_0, phi_1          : [N_r, N_p] or [N_r]   scattering opacity moments
    J, H                  : [N_r, N_p] or [N_r]   current moments from solver
    F, G                  : [N_r, N_p] or [N_r]
    pauli_blocking_chi    : bool

    Returns
    -------
    chi_ray, S_iso, S_aniso_coef : arrays of the same shape as inputs.
    """
    # ---- delta-M scaling (Wiscombe 1977) -------------------------------
    # The l<=1 truncated kernel  R = phi_0/2 + 3/2 phi_1 P_1  goes negative at
    # backscattering once g = phi_1/phi_0 > 1/3.  Split off a fraction f of the
    # forward peak as a delta function (a null operation) and renormalise:
    #     phi_0' = phi_0 (1-f),  phi_1' = phi_1 - f phi_0,  g' = (g-f)/(1-f)
    # choosing the smallest f that brings g' down to G_TARGET.  Continuous in g,
    # hence in radius: no switch.  kappa_tr = phi_0 - phi_1 is invariant, so the
    # moment equations (which use kappa_tr) are unchanged.
    G_TARGET = 0.30
    with np.errstate(divide='ignore', invalid='ignore'):
        g_asym = np.where(phi_0 > 0, phi_1 / np.maximum(phi_0, 1e-300), 0.0)
    g_asym = np.nan_to_num(g_asym, nan=0.0, posinf=0.0, neginf=0.0)
    f_dm   = np.clip((g_asym - G_TARGET) / (1.0 - G_TARGET), 0.0, 0.999999)
    phi_0  = phi_0 * (1.0 - f_dm)
    phi_1  = phi_1 - f_dm * phi_0 / np.maximum(1.0 - f_dm, 1e-300)
    # --------------------------------------------------------------------

    if pauli_blocking_chi:
        #removed G
        chi_ray  = Gamma_prod + F * kappa_ann + phi_0
        src_prod = Gamma_prod
    else:
        chi_ray  = F * kappa_ann + phi_0
        src_prod = Gamma_prod
    with np.errstate(divide='ignore', invalid='ignore'):
        S_iso = np.where(chi_ray > 0,
                         (src_prod + phi_0 * J) / chi_ray,
                         0.0)
        S_aniso_coef = np.where(chi_ray > 0,
                                3.0 * phi_1 * H / chi_ray,
                                0.0)
    S_iso        = np.nan_to_num(S_iso,        nan=0.0, posinf=0.0, neginf=0.0)
    S_aniso_coef = np.nan_to_num(S_aniso_coef, nan=0.0, posinf=0.0, neginf=0.0)
    #applying a flux limiter, only for trapping???
    if init_regime=='trapping':
        S_aniso_coef = np.clip(S_aniso_coef, -S_iso, S_iso)
    # print('S isotropic: ', S_iso)
    # print('S anisotropic: ', S_aniso_coef)
    return chi_ray, S_iso, S_aniso_coef

def compute_sphere_radii(r, p, chi_ray, kappa_ann_eff, kappa_sc, E_over_p):
    """
    Compute the three sphere radii per momentum bin.

    Number sphere    (r_number)   : outermost r where tau_ann  >= 1
                                    tau_ann  = (E/p) * int_r^out kappa_ann_eff dr
                                    kappa_ann_eff = G*Gamma_prod + F*kappa_ann

    Scattering sphere (r_scatter) : outermost r where tau_sc >= 1
                                    tau_sc = (E/p) * int_r^out kappa_sc dr

    Transport sphere  (r_transport): outermost r where tau_ray >= 1
                                    tau_ray = (E/p) * int_r^out chi_ray dr
                                    chi_ray = G*Gamma_prod + F*kappa_ann + kappa_sc
    """
    N_r = len(r)
    N_p = len(p)
    tau_ann   = np.zeros((N_r, N_p))
    tau_sc    = np.zeros((N_r, N_p))
    tau_ray   = np.zeros((N_r, N_p))
    for k in range(N_p):
        ca = cumulative_trapezoid(kappa_ann_eff[:, k], r, initial=0.0)
        cs = cumulative_trapezoid(kappa_sc[:, k],      r, initial=0.0)
        ct = cumulative_trapezoid(chi_ray[:, k],       r, initial=0.0)
        tau_ann[:, k] = (ca[-1] - ca) * E_over_p[k]
        tau_sc[:, k]  = (cs[-1] - cs) * E_over_p[k]
        tau_ray[:, k] = (ct[-1] - ct) * E_over_p[k]
    r_number    = np.full(N_p, np.nan)
    r_scatter   = np.full(N_p, np.nan)
    r_transport = np.full(N_p, np.nan)
    for k in range(N_p):
        ia  = np.where(tau_ann[:, k]  >= 1.0)[0]
        isc = np.where(tau_sc[:, k]   >= 1.0)[0]
        it  = np.where(tau_ray[:, k]  >= 1.0)[0]
        if len(ia)  > 0: r_number[k]    = r[ia[-1]]
        if len(isc) > 0: r_scatter[k]   = r[isc[-1]]
        if len(it)  > 0: r_transport[k] = r[it[-1]]
    return r_number, r_scatter, r_transport, tau_ann, tau_sc, tau_ray

def solve_moment_equations(r, f_Edd, chi_ray, chi_flux,
                           Gamma_prod, kappa_ann, kappa_sc,
                           F_fac, G_fac, E_over_p,
                           J_ray, H_ray,
                           f_flux,
                           i_cut,
                           pauli_blocking_chi=True,
                           tau_avg=None,
                           diagnose=False, diag_label=''):
    """
    Coupled (J, H) two-moment solve on the staggered grid, closed by f_Edd in
    Eq2, with the R&J flux-factor outer BC at i_cut and a vacuum carry beyond it.
    Non-singular in free streaming because H is NOT eliminated (no 1/chi_flux).
    Returns (J_new, H_new), both [N_r], same interface as before.
    """
    N_r = len(r)
 
    # ---- Eq1 collision term: C0 = src_prod - kappa_abs*J -------------------
    if pauli_blocking_chi:
        kappa_abs = Gamma_prod + F_fac * kappa_ann
        src_prod  = Gamma_prod
    else:
        kappa_abs = F_fac * kappa_ann
        src_prod  = Gamma_prod
 
    # ---- staggered geometry (unchanged) -----------------------------------
    dr      = np.diff(r)
    r_edge  = 0.5 * (r[:-1] + r[1:])
    r2_edge = r_edge**2
    dr_cen        = np.zeros(N_r)
    dr_cen[0]     = r[1] - r[0]
    dr_cen[-1]    = r[-1] - r[-2]
    dr_cen[1:-1]  = 0.5 * (r[2:] - r[:-2])
 
    # ---- Eq2 edge coefficients (unchanged EXCEPT: no inverse) --------------
    f_Edd_edge    = 0.5 * (f_Edd[:-1] + f_Edd[1:])
    chi_flux_edge = 0.5 * (chi_flux[:-1] + chi_flux[1:])
    geo = (3.0 * f_Edd_edge - 1.0) / (2.0 * r_edge)
    A_u =  f_Edd[1:]  / dr + geo
    A_l = -f_Edd[:-1] / dr + geo
 
    # ---- boundary indices / BC data (unchanged) ---------------------------
    i_last      = int(i_cut)
    H_inner     = H_ray[0]
    f_flux_last = float(np.clip(f_flux[i_last], 0.0, 1.0))
 
    # Degenerate guard: need at least one edge for the coupled system.
    if i_last < 1:
        return J_ray.copy(), H_ray.copy()
 
    # ---- assemble the interleaved (J,H) tridiagonal -----------------------
    #   unknown layout:  x[2i]   = J_i          (i = 0 .. i_last)
    #                    x[2i+1] = H_{i+1/2}    (i = 0 .. i_last-1)
    #   row layout:      row 2i   = Eq1 at center i
    #                    row 2i+1 = Eq2 at edge  i+1/2
    M   = 2 * i_last + 1
    low = np.zeros(M); dia = np.zeros(M); up = np.zeros(M); b = np.zeros(M)
 
    # --- Eq1, inner center i = 0 (H_{-1/2} = H_inner -> RHS) ---
    fac0    = r2_edge[0] / (r[0]**2 * dr_cen[0])
    fac0_in = 1.0 / dr_cen[0]                       # r[0]^2/(r[0]^2 dr_cen[0])
    dia[0] = E_over_p * kappa_abs[0]                # J_0
    up[0]  = fac0                                   # H_{1/2}
    b[0]   = E_over_p * src_prod[0] + fac0_in * H_inner
 
    # --- Eq1, interior centers i = 1 .. i_last-1 ---
    for i in range(1, i_last):
        R    = 2 * i
        re_r = r2_edge[i]   / (r[i]**2 * dr_cen[i])
        re_l = r2_edge[i-1] / (r[i]**2 * dr_cen[i])
        low[R] = -re_l                              # H_{i-1/2}  (col 2i-1)
        dia[R] =  E_over_p * kappa_abs[i]           # J_i        (col 2i)
        up[R]  = +re_r                              # H_{i+1/2}  (col 2i+1)
        b[R]   =  E_over_p * src_prod[i]
 
    # --- Eq1, outer center i = i_last: outer edge closed by H = f_flux*J ---
    R = 2 * i_last                                  # == M-1
    re_l    = r2_edge[i_last-1] / (r[i_last]**2 * dr_cen[i_last])
    re_r_bc = r2_edge[i_last]   / (r[i_last]**2 * dr_cen[i_last])
    low[R] = -re_l                                  # H_{i_last-1/2} (col 2 i_last-1)
    dia[R] =  E_over_p * kappa_abs[i_last] + re_r_bc * f_flux_last   # J_{i_last}
    b[R]   =  E_over_p * src_prod[i_last]
 
    # --- Eq2, interior edges i = 0 .. i_last-1 ---
    #     A_u J_{i+1} + A_l J_i + (E/p) chi_flux_edge H_{i+1/2} = 0
    for i in range(0, i_last):
        R = 2 * i + 1
        low[R] = A_l[i]                             # J_i        (col 2i)
        dia[R] = E_over_p * chi_flux_edge[i]        # H_{i+1/2}  (col 2i+1)  <-- multiplies, not inverts
        up[R]  = A_u[i]                             # J_{i+1}    (col 2i+2)
        b[R]   = 0.0
 
    # ---- solve (partial-pivoted banded: robust to the ~0 Eq2 diagonal) ----
    ab = np.zeros((3, M))
    ab[0, 1:]  = up[:-1]
    ab[1, :]   = dia
    ab[2, :-1] = low[1:]
    try:
        x = solve_banded((1, 1), ab, b)
        if not np.all(np.isfinite(x)):
            raise ValueError("non-finite block solve")
    except Exception:
        return J_ray.copy(), H_ray.copy()
 
    # ---- unpack ------------------------------------------------------------
    J_new = np.zeros(N_r)
    J_new[:i_last + 1] = x[0::2]                     # J_0 .. J_{i_last}
    H_edge = x[1::2]                                 # H_{1/2} .. H_{i_last-1/2}  (len i_last)
 
    # ---- cell-centre H (same convention as before) ------------------------
    H_new     = np.zeros(N_r)
    H_new[0]  = 0.5 * H_edge[0]                      # H_{-1/2} ~ 0 at the centre
    if i_last >= 2:
        H_new[1:i_last] = 0.5 * (H_edge[:-1] + H_edge[1:])
    H_new[i_last] = H_edge[i_last - 1]               # boundary cell: last interior edge
 
    # ---- vacuum region: carry r^2 H = const, set J = H/f_flux -------------
    r2H_cut = r[i_last]**2 * H_new[i_last]
    for j in range(i_last + 1, N_r):
        H_new[j] = r2H_cut / r[j]**2
    with np.errstate(divide='ignore', invalid='ignore'):
        for j in range(i_last, N_r):
            ff = f_flux[j]
            if ff > 1e-6:
                J_new[j] = H_new[j] / ff
    J_new = np.maximum(J_new, 1e-300)
 
    return J_new, H_new

_F_FLUX_STREAM_GATE = 0.9

def solve_moment_equations_og(r, f_Edd, chi_ray, chi_flux,
                           Gamma_prod, kappa_ann, kappa_sc,
                           F_fac, G_fac, E_over_p,
                           J_ray, H_ray,
                           f_flux,                       # RENAMED from f_H; now REQUIRED
                           i_cut,                        # NEW: vacuum boundary index
                           pauli_blocking_chi=True,
                           tau_avg=None,
                           diagnose=False, diag_label=''):
    """
    Stationary spherical moment solve (Eq1 zeroth + Eq2 first), closed by the
    variable Eddington factor f_Edd inside Eq2, with a RADIUS-based vacuum
    boundary applied at index i_cut.
 
    f_flux : the sweep's flux factor H_ray/J_ray, clipped to [0,1] (passed from
             solve_transport as f_flux_arr[:,k]).  Used ONLY at the boundary.
    i_cut  : last non-vacuum cell.  Cells j > i_cut are vacuum: no moment
             equation; r^2 H carried const, J = H/f_flux.
    """
    N_r = len(r)
 
    # ---- Eq1 collision term split: C0 = src_prod - kappa_abs*J -------------
    #   pauli branch:  C0 = Gamma_prod(1-J) - F*kappa_ann*J
    #                     = Gamma_prod - (Gamma_prod + F*kappa_ann) J
    if pauli_blocking_chi:
        kappa_abs = Gamma_prod + F_fac * kappa_ann
        src_prod  = Gamma_prod
    else:
        kappa_abs = F_fac * kappa_ann
        src_prod  = Gamma_prod
 
    # ---- staggered-grid geometry ------------------------------------------
    dr      = np.diff(r)
    r_edge  = 0.5 * (r[:-1] + r[1:])
    r2_edge = r_edge**2
    dr_cen        = np.zeros(N_r)
    dr_cen[0]     = r[1] - r[0]
    dr_cen[-1]    = r[-1] - r[-2]
    dr_cen[1:-1]  = 0.5 * (r[2:] - r[:-2])
 
    # ---- Eq2 edge coefficients (H_{i+1/2} = -1/((E/p)chi_flux)[A_u J_{i+1}+A_l J_i]) ----
    f_Edd_edge    = 0.5 * (f_Edd[:-1] + f_Edd[1:])
    chi_flux_edge = 0.5 * (chi_flux[:-1] + chi_flux[1:])
    #print("chi_flux_edge: ", chi_flux_edge[i_cut-1:i_cut+1])
    geo = (3.0 * f_Edd_edge - 1.0) / (2.0 * r_edge)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_chi_flux_edge = np.where(chi_flux_edge > 0,
                                     1.0 / (E_over_p * chi_flux_edge), 0.0)
    A_u =  f_Edd[1:]  / dr + geo
    A_l = -f_Edd[:-1] / dr + geo
 
    # ---- RADIUS-based vacuum masking (everything keyed on i_cut) -----------
    i_last = int(i_cut)
    #   edge j (between cells j and j+1) is interior iff both cells <= i_last
    interior_edge = np.arange(N_r - 1) < i_last
    inv_chi_flux_edge = np.where(interior_edge, inv_chi_flux_edge, 0.0)
 
    # ---- inner BC (unchanged): H_{-1/2} = H_ray[0] -------------------------
    H_inner = H_ray[0]
 
    # ---- outer BC closure factor: the FLUX factor at i_last ----------------
    f_flux_last = float(np.clip(f_flux[i_last], 0.0, 1.0))
 
    # ---- assemble tridiagonal in J ----------------------------------------
    lower = np.zeros(N_r); diag = np.zeros(N_r)
    upper = np.zeros(N_r); rhs  = np.zeros(N_r)
 
    # i = 0 inner row
    fac0     = r2_edge[0] / (r[0]**2 * dr_cen[0])
    fac0_in  = r[0]**2    / (r[0]**2 * dr_cen[0])
    diag[0]  = -fac0 * inv_chi_flux_edge[0] * A_l[0] + E_over_p * kappa_abs[0]
    upper[0] = -fac0 * inv_chi_flux_edge[0] * A_u[0]
    rhs[0]   = +E_over_p * src_prod[0] + fac0_in * H_inner
 
    # interior rows 1 .. N_r-2
    for i in range(1, N_r - 1):
        re_r     = r2_edge[i]   / (r[i]**2 * dr_cen[i])
        re_l     = r2_edge[i-1] / (r[i]**2 * dr_cen[i])
        lower[i] = +re_l * inv_chi_flux_edge[i-1] * A_l[i-1]
        diag[i]  = (-re_r * inv_chi_flux_edge[i]   * A_l[i]
                    +re_l * inv_chi_flux_edge[i-1] * A_u[i-1]
                    +E_over_p * kappa_abs[i])
        upper[i] = -re_r * inv_chi_flux_edge[i] * A_u[i]
        rhs[i]   = +E_over_p * src_prod[i]
 
    def _outer_bc(i):
        # R&J outer closure inside the moment equation: H(i) = f_flux * J(i),
        # placed on the diagonal (keeps flux physics; uses f_flux; no ray value).
        re_l = r2_edge[i-1] / (r[i]**2 * dr_cen[i])
        re_r_bc = r2_edge[i] / (r[i]**2 * dr_cen[i])
        lower[i] = +re_l * inv_chi_flux_edge[i-1] * A_l[i-1]
        base_diag = (+re_l * inv_chi_flux_edge[i-1] * A_u[i-1]
                     + E_over_p * kappa_abs[i])
        diag[i]  = base_diag + re_r_bc * f_flux_last
        upper[i] = 0.0
        rhs[i]   = +E_over_p * src_prod[i]
 
    # outer boundary is at i_last (which may be < N_r-1 when there is vacuum)
    if i_last >= 1:
        _outer_bc(i_last)
    # rows beyond i_last are vacuum: pin J (no equation there); H set by carry.
    if i_last < N_r - 1:
        for i in range(i_last + 1, N_r):
            lower[i] = 0.0; diag[i] = 1.0; upper[i] = 0.0
            rhs[i]   = J_ray[i]          # placeholder; overwritten by J=H/f_flux below
        # ensure the last real row's upper coupling is clean
        if i_last >= 1:
            upper[i_last] = 0.0
 
    # ---- solve the banded system for J ------------------------------------
    ab = np.zeros((3, N_r))
    ab[0, 1:]  = upper[:-1]
    ab[1, :]   = diag
    ab[2, :-1] = lower[1:]
    try:
        J_new = solve_banded((1, 1), ab, rhs)
        #print("J_new from solve: ", J_new[i_cut-2:i_cut+2])
        J_new = np.maximum(J_new, 1e-300) if np.all(np.isfinite(J_new)) else J_ray.copy()
    except Exception:
        J_new = J_ray.copy()
        #print("J_new from ray: ", J_new[i_cut-2:i_cut+2])
 
    # ---- recover H on edges from Eq2 (interior only) ----------------------
    H_edge = np.zeros(N_r - 1)
    H_edge[interior_edge] = -inv_chi_flux_edge[interior_edge] * (
        A_u[interior_edge] * J_new[1:][interior_edge] +
        A_l[interior_edge] * J_new[:-1][interior_edge])
 
    # ---- cell-centre H ----------------------------------------------------
    H_new        = np.zeros(N_r)
    H_new[1:-1]  = 0.5 * (H_edge[:-1] + H_edge[1:])
    H_new[0]     = 0.5 * H_edge[0]
    
    
    # boundary cell: NO outer edge -> use the last interior edge directly
    # (the factor-of-2 fix; do NOT average with a non-existent outer edge).
    H_new[i_last] = H_edge[i_last - 1] if i_last >= 1 else H_edge[0]
    #print("H_edge[i_last - 1]: ", H_edge[i_last - 1])
    #print("J_new[i_last - 1]: ", J_new[i_last])
    #print("inv_chi_flux_edge[interior_edge]: ", inv_chi_flux_edge[interior_edge])
    
    # if i_last >= 1:
    #     if f_flux_last >= _F_FLUX_STREAM_GATE:
    #         # streaming: propagate the last POPULATED cell's physical outward flux,
    #         # not the ill-conditioned diffusion gradient (−1e17) and not the floored
    #         # cut cell. (r[i_last-1]/r[i_last])^2 ≈ 1 for adjacent cells, so drop it.
    #         H_new[i_last] = f_flux_last * J_new[i_last - 1]
    #     else:
    #         H_new[i_last] = H_edge[i_last - 1]          # trapped: diffusion, unchanged
    # else:
    #     H_new[i_last] = H_edge[0]
    # ---- vacuum region: carry r^2 H = const, set J = H/f_flux -------------
    r2H_cut = r[i_last]**2 * H_new[i_last]
    for j in range(i_last + 1, N_r):
        H_new[j] = r2H_cut / r[j]**2
    with np.errstate(divide='ignore', invalid='ignore'):
        for j in range(i_last, N_r):
            ff = f_flux[j]
            if ff > 1e-6:
                J_new[j] = H_new[j] / ff
    J_new = np.maximum(J_new, 1e-300)
 
    return J_new, H_new

def vef_ray_sweep(r, chi_ray, S_iso, S_aniso_coef, E_over_p, ang_weights):
    """
    Full ray sweep for all impact parameters (regular + core), with the
    Legendre-l=1 anisotropic source included.

    The source along each ray is S(r, mu) = S_iso(r) + mu * S_aniso_coef(r),
    where mu varies along the ray geometry. Both source components are
    passed through to integrate_ray, which evaluates the full mu-dependent
    source at each node before applying the formal-solution weights.

    Returns J_ray, H_ray, K_ray, tau_avg, f_Edd  (all [N_r]).

    chi_ray, S_iso, S_aniso_coef are built from build_ray_chi_S. The
    Eddington factor f_Edd = K/J is the primary output; J_ray and H_ray are
    byproducts used for the outer BC and fallback cells.
    """
    N_r = len(r)

    b_set = set()
    for entry in ang_weights:
        if len(entry[0]) > 0:
            for bv in entry[2]:
                b_set.add(float(bv))
    b_list = sorted(b_set)
    N_rays = len(b_list)
    b_arr  = np.array(b_list)

    b_to_idx = {bv: k for k, bv in enumerate(b_list)}

    f_out_all   = np.zeros((N_rays, N_r))
    f_in_all    = np.zeros((N_rays, N_r))
    tau_out_all = np.zeros((N_rays, N_r))
    # print('chi_ray, S_iso, S_aniso_coef: ')
    # print(chi_ray[134], S_iso[134], S_aniso_coef[134])
    for k, bv in enumerate(b_list):
        fo, fi, to = integrate_ray(bv, r, chi_ray, S_iso, S_aniso_coef, E_over_p)
        f_out_all[k]   = fo
        f_in_all[k]    = fi
        tau_out_all[k] = to

    N_rays_max = max((len(e[0]) for e in ang_weights), default=0)
    f_out_loc   = np.zeros((N_rays_max, N_r))
    f_in_loc    = np.zeros((N_rays_max, N_r))
    tau_out_loc = np.zeros((N_rays_max, N_r))

    for i in range(N_r):
        entry = ang_weights[i]
        if len(entry[0]) == 0:
            continue
        b_j = entry[2]
        for local_j, bv in enumerate(b_j):
            k = b_to_idx[float(bv)]
            f_out_loc[local_j, i]   = f_out_all[k, i]
            f_in_loc[local_j, i]    = f_in_all[k, i]
            tau_out_loc[local_j, i] = tau_out_all[k, i]
    # print('f_out_loc, f_in_loc, tau_out_loc: ')
    # print(f_out_loc[10,:], f_in_loc[10,:], tau_out_loc[10,:])
    J_ray, H_ray, K_ray, tau_avg = compute_moments(
        f_out_loc, f_in_loc, tau_out_loc, ang_weights)
    # print('J_ray, H_ray, K_ray, tau_avg: ')
    # print(J_ray[134], H_ray[134], K_ray[134], tau_avg[134])
    with np.errstate(divide='ignore', invalid='ignore'):
       f_Edd = np.where(J_ray > 0, K_ray / J_ray, 1.0/3.0) #set to trapping
       f_flux = np.where(J_ray > 0, H_ray / J_ray, 0.0)
    # f_Edd = K_ray/J_ray
    # print(np.any(J_ray[:134]<0), np.any(K_ray[:134]<0), f_Edd[134])
    
    f_Edd = np.clip(f_Edd, 0.0, 1.0)
    f_flux = np.clip(f_flux, 0.0, 1.0)
    
    # print('tau ave at rns: ', tau_avg[134])
    # print('fEdd ray > 1? :', np.any(f_Edd>1))
    return J_ray, H_ray, K_ray, tau_avg, f_Edd, f_flux

def compute_diffusion_H(r, chi, tau_avg, kappa_1, J, H_transport,
                        T_grid, p, E,
                        tau_threshold=1.0,
                        tau_local_threshold=1.0,
                        grad_threshold=0.3,
                        abs_scat_threshold=50.0,
                        thermal_consistency_eps=0.1,
                        verbose=True):
    """
    Post-loop diffusion switch.
    Returns H_out [N_r, N_p], regime [N_r, N_p] int
        0 = transport
        1 = thermal diffusion
        3 = scattering diffusion

    Both diffusion regimes use:
        H = -(p/E) / (3*chi) * dJ/dr
    with dJ/dr = df_eq/dr for regime-1, numerical dJ/dr for regime-3.

    Regime 1 requires ALL of:
        1. tau_avg   > tau_threshold
        2. tau_local > tau_local_threshold
        3. lambda_mfp * |d ln feq / dr| < grad_threshold
        4. abs_to_scat >= abs_scat_threshold

    Regime 3 requires:
        1. tau_avg > tau_threshold
        2. lambda_mfp * |d ln J / dr| < grad_threshold
        (and does NOT satisfy regime-1 conditions)
    """
    THRESH = 50.0
    N_r = len(r)
    N_p = len(p)

    dTdr = np.gradient(T_grid, r)
    dJdr = np.gradient(J, r, axis=0)

    with np.errstate(divide='ignore', invalid='ignore'):
        dln_T_dr = np.where(T_grid > 0, np.abs(dTdr) / T_grid, 0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        tau_local = np.where(dln_T_dr[:, np.newaxis] > 0,
                             (E[np.newaxis, :] / p[np.newaxis, :]) * chi
                             / dln_T_dr[:, np.newaxis],
                             np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        lambda_mfp = np.where(chi > 0,
                              p[np.newaxis, :] / (E[np.newaxis, :] * chi),
                              np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        abs_to_scat = np.where(kappa_1 > 0,
                               (chi - kappa_1) / kappa_1,
                               np.inf)

    feq_grid     = np.zeros_like(chi)
    dfeq_dr_grid = np.zeros_like(chi)
    for i in range(N_r):
        T   = T_grid[i]
        ET  = E / T
        feq = np.where(ET < THRESH,
                       1.0 / (np.exp(np.minimum(ET, THRESH)) + 1.0),
                       np.exp(-ET))
        feq_grid[i]     = feq
        dfeq_dr_grid[i] = (E / T**2) * feq * (1.0 - feq) * dTdr[i]

    with np.errstate(divide='ignore', invalid='ignore'):
        grad_feq = np.where(feq_grid > 0,
                            lambda_mfp * np.abs(dfeq_dr_grid) / feq_grid,
                            0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        grad_J = np.where(J > 0,
                          lambda_mfp * np.abs(dJdr) / J,
                          0.0)

    H_out  = H_transport.copy()
    regime = np.zeros((N_r, N_p), dtype=int)

    n_thermal_inconsistent = 0
    inconsistent_p = []
    inconsistent_r = []
    
    for i in range(N_r):
        for k in range(N_p):
            # primary: escape optical depth
            if tau_avg[i, k] <= tau_threshold:
                regime[i, k] = 0
                continue
            
            # regime-1: thermal diffusion
            if (tau_local[i, k]   >  tau_local_threshold and
                grad_feq[i, k]    <  grad_threshold      and
                abs_to_scat[i, k] >= abs_scat_threshold):
                regime[i, k] = 1
                if chi[i, k] > 0:
                    H_out[i, k] = -(p[k]/E[k]) / (3.0*chi[i,k]) * dfeq_dr_grid[i,k]
                # consistency check
                if feq_grid[i, k] > 0:
                    err = abs(J[i,k] - feq_grid[i,k]) / feq_grid[i,k]
                    if err > thermal_consistency_eps:
                        n_thermal_inconsistent += 1
                        inconsistent_p.append(p[k])
                        inconsistent_r.append(r[i])
                        # print('radius [km] and momentum [MeV]: ', r[i]/km2invmev, p[k])
                        # print('tau local: ', tau_local[i,k])
                        # print('abs to scat ratio: ', abs_to_scat[i,k])
                        # print('J: ', J[i,k])
                        # print('f eq: ', feq_grid[i,k])
                continue

            # regime-3: scattering diffusion
            if grad_J[i, k] < grad_threshold:
                regime[i, k] = 3
                if chi[i, k] > 0:
                    H_out[i, k] = -(p[k]/E[k]) / (3.0*chi[i,k]) * dJdr[i,k]
                continue

            # fallback: transport
            regime[i, k] = 0

    if verbose and n_thermal_inconsistent > 0:
        inconsistent_p = np.array(inconsistent_p)
        inconsistent_r = np.array(inconsistent_r)
        km = 5.1e15
        print(f"  WARNING: {n_thermal_inconsistent} regime-1 bins have "
              f"|J-feq|/feq > {thermal_consistency_eps:.2f}")
        print(f"    r=[{inconsistent_r.min()/km:.1f},{inconsistent_r.max()/km:.1f}]km "
              f"p=[{inconsistent_p.min():.1f},{inconsistent_p.max():.1f}]MeV")

    return H_out, regime

def solve_transport(r, p, mass, mphi,
                       Gamma_prod_0, kappa_ann_0, kappa_sc_0, kappa_tr_0,
                       T_grid, g, ig, g0,
                       coupling_power_n, coupling_power_m,
                       g_s=2.0,
                       n_iter=200,
                    n_iter_vef=200,
                       tol_J=1e-6,
                    tol=1e-6,
                    tol_vef=1e-6,
                       atol_J=1e-10,
                       w_fEdd=1.0,
                       init_regime='trapping',
                       use_kappa_star=True, n_E4=20,
                       pauli_blocking_chi=True,
                       r_NS_idx=None,
                       r_cut = None, 
                       compute_spheres=False,
                       n_core=10,
                       verbose=True,
                       diagnose_vef=False):
    """
    Stationary VEF transport with a SINGLE self-consistent iteration loop,
    following Friesen/Auer ordering and warm-start.

    Structural features (Friesen-aligned):

      * ONE loop, not two. Because the momentum bins are decoupled and
        F, G, f_Edd are all local closure factors (functions of the current
        J at each (r,p) point), they are ALL recomputed together each pass.
        There is no separate inner f_Edd loop with F/G frozen.

      * FRIESEN ORDERING (the fix). Within a pass, per bin:
            (1) moment-solve  -> J_new   using the PREVIOUS pass's closure
                                          (f_Edd, and J_ray/H_ray/tau from the
                                          previous ray sweep). This is Friesen's
                                          solve_scatt_prob, closed by the prior
                                          VEFs. J ALWAYS comes from here.
            (2) rebuild the source from J_new (Friesen calc_source_fn), then
            (3) ray-sweep      -> new f_Edd / J_ray / H_ray / K / tau, stored
                                  for the NEXT pass. This is Friesen's
                                  solve_rte + calc_2nd_moment_k + calc_vefs.
        So J LAGS the closure by one pass, exactly as in Friesen — not the
        old same-pass tight coupling where the ray sweep for THIS pass's
        closure ran before the moment solve.

      * FRIESEN WARM-START (the other fix). The starting J is NOT the raw
        analytic seed. The field is seeded UNCONDITIONALLY at LTE (thermal
        equilibrium, J = f_eq — Friesen always warm-starts from S = B, never
        from a vacuum J = 0, and lets the NLTE iteration relax toward the
        actual regime). One ray sweep per bin is then done; at J = f_eq its
        source reduces by detailed balance to the thermal S = B while keeping
        full extinction, i.e. Friesen's LTE solve_rte. The swept J_ray is the
        starting field (Friesen's J_LTE), and the swept (J_ray, H_ray, tau)
        are the previous-pass closure package the pass-0 moment solve reads.
        The pass-0 source built from this J_ray is exactly Friesen's NLTE seed
        S_NLTE = S(J_LTE). The closure ratio f_Edd is seeded at 1/3 for that
        first moment solve (Friesen: VEFs start at 1/3, independent of J_LTE).

      * Convergence is PER-BIN on the closure ratios f_Edd = K/J and F (G is
        slaved to F via compute_G_from_F). Each bin converges when BOTH ratios
        have settled — plain RMS-over-radius change below the shared tolerance
        tol_vef. Converged bins are FROZEN (skipped on later passes); valid
        because the bins are decoupled. RMS norm matches Friesen's calc_rmsd
        on f_K and dilutes single noisy points rather than letting the worst
        point gate the whole solve.
    """
    N_r = len(r)
    N_p = len(p)

    E        = np.sqrt(p**2 + mass**2)
    E_over_p = E / p
    ET = E[np.newaxis, :] / T_grid[:, np.newaxis]

    gn = (g / g0) ** coupling_power_n
    gm = (g / g0) ** coupling_power_m

    # Gamma_prod = Gamma_prod_0[ig]
    kappa_sc   = gm * kappa_sc_0
    kappa_tr   = gm * kappa_tr_0
    phi_0 = kappa_sc
    phi_1 = kappa_sc - kappa_tr

    # print('Gamma prod all: ', Gamma_prod[r_NS_idx-15])

    f_eq = safe_feq(E, T_grid)

    if kappa_ann_0 is None:
        Gamma_prod = Gamma_prod_0[ig]
        kappa_ann = (Gamma_prod * (1.0 / np.maximum(f_eq, 1e-300) - 1.0)
                     if pauli_blocking_chi
                     else Gamma_prod * (1.0 / np.maximum(f_eq, 1e-300)))
    else:
        kappa_ann = kappa_ann_0[ig]

    if Gamma_prod_0 is None:
        kappa_ann = kappa_ann_0[ig]
        Gamma_prod = (kappa_ann * np.exp(-ET)
                     if pauli_blocking_chi
                     else kappa_ann * f_eq)
    else:
        Gamma_prod = Gamma_prod_0[ig]

    if r_cut is not None:
        i_cut_vec = int(np.where(r <= r_cut)[0][-1])
    else:
        chi_prof = np.max(chi_ray, axis=1)           # (N_r,)
        floor    = chi_prof.max() * 1e-10
        nz       = np.where(chi_prof >= floor)[0]
        i_cut_vec = int(nz[-1]) if len(nz) else N_r - 1
 
 
    if r_NS_idx is None:
        r_NS_idx = np.argmin(np.abs(r - r[-1] / 4.0))

    if np.max(Gamma_prod) < 1e-100:
        if verbose:
            print("  Gamma_prod negligible everywhere — skipping transport, L=0.")
        zero = np.zeros(N_r)
        return {'J': np.zeros((N_r, N_p)), 'H': np.zeros((N_r, N_p)),
                'K': np.zeros((N_r, N_p)),
                'f_Edd': np.full((N_r, N_p), 1/3), 'L': zero,
                'F': np.zeros((N_r, N_p)), 'G': np.ones((N_r, N_p)),
                'f_eq': f_eq, 'tau_avg': np.zeros((N_r, N_p)),
                'chi_ray': np.zeros((N_r, N_p)),
                'err_conv': 0.0, 'err_conv_min': 0.0,
                'err_F': 0.0, 'err_L_NS': 0.0,
                'n_iter_outer': 0, 'n_iter_vef_last': 0,
                'unconv_bins': np.array([], dtype=int), 'err_J_last': 0.0,
                'err_vef_last': 0.0, 'converged': True, 'stalled': False}

    # # Per-bin analogue of the global Gamma_prod guard above: a momentum column
    # # with no production at ANY radius can never be populated (elastic scattering
    # # doesn't move particles in energy), so it's dead from the start.
    # prod_per_bin = np.max(np.abs(Gamma_prod), axis=0)      # (N_p,)
    # dead_bin     = prod_per_bin < 1e-50                    # columns with no source

    if n_core > 0:
        b_core = r[0] * np.arange(n_core) / n_core
    else:
        b_core = None
    ang_weights = build_angular_weights(r, b_core=b_core)

    # --- seed the FIELD (J, H). Friesen ALWAYS warm-starts from LTE (S = B),
    #     so the starting field is the thermal-equilibrium occupation J = f_eq
    #     UNCONDITIONALLY — not a regime-dependent seed, and never a vacuum
    #     (J = 0) start. The NLTE iteration then relaxes toward the actual
    #     regime. The closure is seeded with the Eddington approximation
    #     (f_Edd = 1/3). J is refined below by the warm-start ray sweep, whose
    #     source at J = f_eq reduces (by detailed balance) to the thermal S = B
    #     while keeping full extinction — i.e. Friesen's LTE solve_rte stage.
    #     init_regime is retained only for the F-closure fallback below
    #     (use_kappa_star=False); it no longer changes the LTE start.
    if init_regime == 'free_streaming':
        # rising side of L(g): no trapped radiation. F/G at their no-radiation
        # limit (computed from J=0), zero field. Cheap and self-consistent.
        J     = 1e-10*f_eq.copy() #np.zeros((N_r, N_p))
        H_new = np.zeros((N_r, N_p))
        if use_kappa_star:
            F_fac, G_fac, _, _ = compute_F_G_factors(
                J, p, mass, mphi, T_grid, g=g, n_E4=n_E4)
        else:
            F_fac = np.zeros((N_r, N_p))
            G_fac = np.ones((N_r, N_p))
        prod_per_bin = np.max(np.abs(Gamma_prod), axis=0)      # (N_p,)
        dead_bin     = prod_per_bin < 1e-100
        #print('dead bins: ', dead_bin) 
        print('initial F factor at r_ns: ', F_fac[r_NS_idx])
    elif init_regime == 'trapping':
        J = f_eq.copy()             # copy: zeroth sweep writes J in place,
                                    # aliasing f_eq would corrupt result['f_eq']
        if use_kappa_star:
            F_fac, G_fac, _, _ = compute_F_G_factors(
                J, p, mass, mphi, T_grid, g=g, n_E4=n_E4)
        else:
            F_fac = np.ones((N_r, N_p))
            G_fac = np.ones((N_r, N_p))
        print('initial F factor at r_ns: ', F_fac[r_NS_idx])
        if pauli_blocking_chi:
            #removed G
            chi_eq = Gamma_prod + F_fac * kappa_ann + kappa_tr
        else:
            chi_eq = F_fac * kappa_ann + kappa_tr
        chi_floor = 1e-300
        
        dJdr_eq = np.gradient(J, r, axis=0)
        # import matplotlib.pyplot as plt
        # plt.loglog(r/km2invmev,T_grid)
        # plt.show()
        # plt.loglog(r/km2invmev,dJdr_eq)
        # plt.show()
        # print('feq gradient: ', dJdr_eq)
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            H_new = -p / E * 1.0 / (3.0 * chi_eq) * dJdr_eq
        H_new = np.where(chi_eq > chi_floor, H_new, 0.0)
        gradient_mask = dJdr_eq>0.0
        radial_mask = r[:,None]/km2invmev < 1
        mask = gradient_mask | radial_mask
        H_new[mask] = 0.0
        H_new = np.abs(np.nan_to_num(H_new, nan=0.0, posinf=0.0, neginf=0.0))
        # print('any flux at all? ', np.any(np.abs(H_new)>0))
        # print('J gradient: ', dJdr_eq[134,29:42])
        flux_mask = np.abs(H_new) > J
        # print('invalid initial J: ', J[flux_mask])
        # H_new[flux_mask] = 0.0
        #J[flux_mask] = 0.0
        # print('initial J: ', J)
        # print('initial flux H: ', H_new)
        # prod_per_bin = np.max(np.abs(J), axis=0)      # (N_p,)
        prod_per_bin = np.max(np.abs(Gamma_prod), axis=0)    
        dead_bin     = prod_per_bin < 1e-100                    # columns with no source
        print('dead bins: ', dead_bin)  
        print('shape of dead bins: ', dead_bin.shape)
       
    
    if init_regime not in ('trapping', 'free_streaming'):
        raise ValueError(f"init_regime must be 'trapping' or 'free_streaming', "
                         f"got {init_regime!r}")

    f_Edd_arr = np.full((N_r, N_p), 1.0/3.0)
    #np.full((N_r, N_p), 1.0 / 3.0)   # Eddington approximation seed
    f_flux_arr = np.full((N_r, N_p), 0.0)
    #np.full((N_r, N_p), 1.0)   # Flux approximation seed
    
    K_new     = np.zeros((N_r, N_p))
    tau_avg   = np.zeros((N_r, N_p))

    converged = False
    err_J     = np.inf
    err_F     = np.inf
    err_L_NS  = np.inf

    # --- per-bin convergence state (option b: independent bins + freezing) ---
    # A bin is converged when BOTH closure ratios — f_Edd = K/J and F — have
    # settled, measured as the plain RMS-over-radius change between passes,
    # below the shared tolerance tol_ratio. Once converged, a bin is FROZEN:
    # its ray sweep + moment solve are skipped on later passes. Valid because
    # the bins are decoupled (F, G local; no cross-bin coupling). The loop ends
    # when every bin converges OR the cap n_iter is reached.
    #
    # F DAMPING (consistent with the original two-loop solver):
    #   - F_new      : RAW closure from compute_F_G_factors(J) — undamped.
    #   - F_fac      : DAMPED, F_fac = (1-alpha)*F_prev + alpha*F_new. This is
    #                  what feeds chi_flux and the source. Damping converts the
    #                  raw-F period-2 limit cycle into a damped spiral.
    #   - G_fac      : compute_G_from_F(F_fac, ...) — consistent with DAMPED F.
    #   - convergence: tested on RAW F_new vs F_new_prev, NOT on damped F_fac.
    #   - alpha      : adaptive — halve on rising err_F (oscillation), else *1.2,
    #                  bounded [0.02, 1.0].

    converged_bin = np.zeros(N_p, dtype=bool)
    err_fEdd_bin  = np.full(N_p, np.inf)
    err_f_flux_bin= np.full(N_p, np.inf)
    err_F_bin     = np.full(N_p, np.inf)
    tol_ratio     = tol_vef          # shared tolerance for both ratios
    empty_bin     = np.zeros(N_p, dtype=bool)

    # Production-dead columns: flag out of the gate from iteration 1, seed to
    # the same state the global early-return uses (f_Edd=1/3, J=H=0, G=1).
    converged_bin[dead_bin] = True
    empty_bin[dead_bin]     = True
    J[:, dead_bin]          = 0.0
    H_new[:, dead_bin]      = 0.0
    f_Edd_arr[:, dead_bin]  = 1.0/3.0 #value shouldnt matter for dead bins
    f_flux_arr[:, dead_bin]  = 0.0 #value shouldnt matter for dead bins
    alpha      = 1.0
    err_F_prev = np.inf

    # Seed raw F_new and the damped F_fac from the seed J, so the first pass
    # has both an F_prev (for damping) and an F_new_prev (for the convergence
    # test) to difference against.
    if use_kappa_star:
        F_new, G_new, N_tot, N_eq = compute_F_G_factors(
            J, p, mass, mphi, T_grid, g=g, n_E4=n_E4)
    else:
        F_new = (np.ones((N_r, N_p)) if init_regime == 'trapping'
                 else np.zeros((N_r, N_p)))
        G_new = np.ones((N_r, N_p))

    F_fac      = F_new.copy()       # damped == raw at the seed
    # print('second inital F factor: ', F_fac)
    G_fac      = G_new.copy()
    F_new_prev = F_new.copy()       # previous RAW F, for the convergence test

    # =====================================================================
    # FRIESEN WARM-START (LTE analog).
    # Build the source from the equilibrium-seeded field and do ONE ray sweep
    # per bin. The swept J_ray becomes the starting field (Friesen's J_LTE from
    # solve_rte), and (J_ray, H_ray, tau) become the previous-pass closure
    # package the pass-0 moment solve reads for its boundary/regime data.
    # f_Edd stays at the 1/3 Eddington seed (the swept f_Edd is DISCARDED here,
    # matching Friesen: VEFs start at 1/3, independent of the warm-start J).
    # =====================================================================
    J_ray_arr = J.copy()
    H_ray_arr = H_new.copy()
    
    chi_ray_ws, S_iso_ws, S_aniso_ws = build_ray_chi_S(
        Gamma_prod, kappa_ann, phi_0, phi_1, J, H_new,
        F_fac, G_fac, pauli_blocking_chi=pauli_blocking_chi, init_regime=init_regime)
    chi_ray_ws = np.maximum(chi_ray_ws, 1e-300)
    # print('chi ray warm start: ', chi_ray_ws[10])
    for k in range(N_p):
        if dead_bin[k]:
            continue
        J_ray_k, H_ray_k, K_ray_k, tau_k, f_Edd_k, f_flux_k = vef_ray_sweep(
            r, chi_ray_ws[:, k], S_iso_ws[:, k], S_aniso_ws[:, k],
            E_over_p[k], ang_weights)
        J_ray_arr[:, k] = J_ray_k
        H_ray_arr[:, k] = H_ray_k
        tau_avg[:, k]   = tau_k
        K_new[:, k]     = K_ray_k
        J[:, k]         = J_ray_k     # J_LTE analog: transfer-processed seed
        # f_Edd_arr[:, k] = f_Edd_k #stays 1/3 (Friesen); swept f_Edd_k intentionally unused.

    H_new = H_ray_arr.copy()          # seed H consistent with the swept J
    # print('warm-started flux H: ', H_new[132:136,32:])
    # print('warm-started J: ', J[132:136,32:])
    # print('warm-started f_Edd: ', f_Edd_arr[134,23:39])
    L_old = compute_luminosity(r, H_new, p, E, g_s)

    for it in range(n_iter):
        # ---- step 1: closures from current J, with F damping ----------------
        # Raw F_new from J; damped F_fac feeds the physics; G from damped F.
        # Frozen bins have a frozen J column, so their raw F_new column is
        # reproduced unchanged and the damping leaves them put.
        if use_kappa_star:
            F_new, G_new, N_tot, N_eq = compute_F_G_factors(
                J, p, mass, mphi, T_grid, g=g, n_E4=n_E4)
        else:
            F_new = (np.ones((N_r, N_p)) if init_regime == 'trapping'
                     else np.zeros((N_r, N_p)))
            G_new = np.ones((N_r, N_p))
            N_tot = None; N_eq = None

        F_fac = (1.0 - alpha) * F_fac + alpha * F_new      # damped
        if use_kappa_star:
            
            G_fac = G_new#compute_G_from_F(F_fac, N_tot, N_eq)   # G | damped F
        else:
            G_fac = G_new

        # ---- step 2: opacities and source from current (J, H, F, G) ----
        # This is the source S(J_{n-1}) that Friesen's solve_scatt_prob uses:
        # built from the promoted field of the previous pass.
        if pauli_blocking_chi:
            #removed G
            chi_flux = Gamma_prod + F_fac * kappa_ann + kappa_tr
        else:
            chi_flux = F_fac * kappa_ann + kappa_tr
        chi_flux = np.maximum(chi_flux, 1e-300)
        # print('Gamma prod: ', Gamma_prod[-2])
        # print('kappa tr: ', kappa_tr[-2])

        chi_ray, S_iso, S_aniso_coef = build_ray_chi_S(
            Gamma_prod, kappa_ann, phi_0, phi_1, J, H_new,
            F_fac, G_fac, pauli_blocking_chi=pauli_blocking_chi, init_regime=init_regime)
        chi_ray = np.maximum(chi_ray, 1e-300)
        # print('chi ray: ', chi_ray[-2])
        # print('F factor in iteration ', it)
        # print(F_fac)
        J_new     = J.copy()
        H_new_p   = H_new.copy()
        K_new_p   = K_new.copy()
        f_Edd_old = f_Edd_arr.copy()
        f_flux_old = f_flux_arr.copy()

        # ---- LOOP 1 (Friesen solve_scatt_prob): moment-solve -> J ----------
        # J from the moment solve, closed by the PREVIOUS pass's closure
        # (f_Edd_arr, and J_ray_arr/H_ray_arr/tau_avg from the previous ray
        # sweep — or the warm-start sweep on pass 0). J ALWAYS from here.
        # Frozen bins are skipped (columns retain their converged values).
        for k in range(N_p):
            if converged_bin[k]:
                continue
            
            J_sol, H_sol = solve_moment_equations(
                r, f_Edd_arr[:, k], chi_ray[:, k], chi_flux[:, k],
                tau_avg=tau_avg[:, k],
                Gamma_prod=Gamma_prod[:, k],
                kappa_ann=kappa_ann[:, k],
                kappa_sc=kappa_sc[:, k],
                F_fac=F_fac[:, k],
                G_fac=G_fac[:, k],
                E_over_p=E_over_p[k],
                J_ray=J_ray_arr[:, k],
                H_ray=H_ray_arr[:, k],
                f_flux = f_flux_arr[:, k],
                i_cut = i_cut_vec,
                pauli_blocking_chi=pauli_blocking_chi,
                diagnose=False, diag_label='')
            
            # print("F factor: ", F_fac[:,k])
            # print('J sol > 1? :', np.any(J_sol>1))

            J_new[:, k]   = J_sol
            H_new_p[:, k] = H_sol

        # clip unphysical |H| > J (ill-conditioned tiny-chi rows)
        mask_unphys = np.abs(H_new_p) > np.abs(J_new)
        if mask_unphys.any():
            H_new_p = np.where(mask_unphys,
                               np.sign(H_new_p) * np.abs(J_new), H_new_p)

        # ---- rebuild source from the NEW field (Friesen calc_source_fn) ----
        # So the closure sweep reflects the just-computed J. F_fac/G_fac are
        # reused (they lag one pass by the damping design); only the explicit
        # J/H-dependent source terms follow the newest moments.
        chi_ray_new, S_iso_new, S_aniso_new = build_ray_chi_S(
            Gamma_prod, kappa_ann, phi_0, phi_1, J_new, H_new_p,
            F_fac, G_fac, pauli_blocking_chi=pauli_blocking_chi, init_regime=init_regime)
        chi_ray_new = np.maximum(chi_ray_new, 1e-300)
        # print('chi ray new: ', chi_ray_new[10])
        
        # ---- LOOP 2 (Friesen solve_rte + calc_2nd_moment_k + calc_vefs) ----
        # Ray-sweep with the NEW source -> the closure for the NEXT pass.
        # The ray solve does ONE job: produce the closure (f_Edd) and the
        # boundary/regime data (J_ray, H_ray, tau). It never feeds J.
        for k in range(N_p):
            if converged_bin[k]:
                continue

            J_ray_k, H_ray_k, K_ray_k, tau_k, f_Edd_k, f_flux_k = vef_ray_sweep(
                r, chi_ray_new[:, k], S_iso_new[:, k], S_aniso_new[:, k],
                E_over_p[k], ang_weights)

            if w_fEdd < 1.0:
                f_Edd_k = (1.0 - w_fEdd) * f_Edd_old[:, k] + w_fEdd * f_Edd_k

            f_Edd_arr[:, k] = f_Edd_k        # closure for the NEXT pass
            f_flux_arr[:, k] = f_flux_k
            J_ray_arr[:, k] = J_ray_k
            H_ray_arr[:, k] = H_ray_k
            tau_avg[:, k]   = tau_k
            K_new_p[:, k]   = K_ray_k
       
        # print('Initial Eddington factor: ', f_Edd_old[10])
        # print('New Eddington factor: ', f_Edd_arr[10])
        # print('K/J from ray sweep: ', K_new_p[10]/J_ray_arr[10])
        
        # ---- convergence: per-bin, BOTH ratios, plain RMS over r ----
        # f_Edd and F are both closure ratios (functions of J); converge when
        # both have stopped changing. G is slaved to F (compute_G_from_F), so
        # gating on F covers G. Only un-frozen bins are (re)tested.
        #
        # F is tested on the RAW F_new vs the previous RAW F_new_prev — NOT the
        # damped F_fac. With small alpha the damped F_fac barely moves and would
        # report false convergence; the raw closure is the true signal.

        # per-iteration support: a column whose moment-solver field underflowed
        # is unconverable (K/J and N_J/N_eq are noise). Relative floor, matching
        # the chi_floor = max(chi)*1e-20 convention used in the moment solver.
        # print('J moment solver: ', J_new[10])
        # print('J ray sweep: ', J_ray_arr[10])
        
        J_floor   = max(np.max(np.abs(J_new)) * 1e-20, 1e-300)
        # print('J new: ', J_new[:,42])
        supported = np.max(np.abs(J_new), axis=0) > J_floor
        # supported = np.max(np.abs(J_new), axis=0) > max(np.max(J_new) * 1e-10, 1e-300)

        for k in range(N_p):
            if converged_bin[k]: # or empty_bin[k]:
                continue
            if not supported[k]:
                converged_bin[k] = True      # remove from gate
                empty_bin[k]     = True       # but tag — not a real convergence
                continue
            d_fEdd = f_Edd_arr[:, k] - f_Edd_old[:, k]
            # print('checking momentum bin ', k)
            # print('eddington factor difference: ', d_fEdd)
            d_f_flux = f_flux_arr[:, k] - f_flux_old[:, k]
            d_F    = F_new[:, k]     - F_new_prev[:, k]
            err_fEdd_bin[k] = float(np.sqrt(np.mean(d_fEdd**2)))
            err_f_flux_bin[k] = float(np.sqrt(np.mean(d_f_flux**2)))

            rel_F = d_F / (np.abs(F_new_prev[:, k]) + 1e-300)
            # err_F_bin[k]    = float(np.sqrt(np.mean(d_F**2)))
            err_F_bin[k]    = float(np.sqrt(np.mean(rel_F**2)))
            
            if (it > 0 and err_fEdd_bin[k] < tol_ratio and err_F_bin[k] < tol_ratio):
                converged_bin[k] = True

        # snapshot the raw F for the next pass's convergence test
        F_new_prev = F_new.copy()

        # promote  (tau_avg, J_ray_arr, H_ray_arr already updated in LOOP 2)
        J       = J_new
        H_new   = H_new_p
        K_new   = K_new_p

        # H_for_L = np.where((converged_bin & empty_bin)[np.newaxis, :], 1e-300, H_new)
        L_new   = compute_luminosity(r, H_new, p, E, g_s) #H_for_L
        floor_L  = max(abs(L_old[r_NS_idx]), 1e-300)
        err_L_NS = abs(L_new[r_NS_idx] - L_old[r_NS_idx]) / floor_L
        L_collapsed = abs(L_new[r_NS_idx]) < abs(L_old[r_NS_idx]) * 1e-10
        # print('L collapsed: ', L_collapsed)    
        
        L_old    = L_new

        # worst-bin diagnostics over the still-active bins
        active = ~converged_bin
        err_fEdd = float(np.max(err_fEdd_bin[active])) if active.any() else 0.0
        err_f_flux = float(np.max(err_f_flux_bin[active])) if active.any() else 0.0
        err_F    = float(np.max(err_F_bin[active]))    if active.any() else 0.0

        unconv_bins = np.where(~converged_bin)[0]
        n_done   = int(converged_bin.sum())

        # adaptive damping on F: halve alpha if err_F rose (oscillation), else
        # relax it. Gated on it>0 (pass-0 err_F is the degenerate seed diff).
        if it > 0 and err_F > err_F_prev:
            alpha = max(alpha * 0.5, 0.02)
        else:
            alpha = min(alpha * 1.2, 1.0)
        err_F_prev = err_F

        # ratio_Jeq = J/f_eq

        if verbose:
            print(f"  iter {it+1:3d} | bins {n_done:3d}/{N_p} conv | "
                  f"max err_fEdd={err_fEdd:.2e},  max err_F={err_F:.2e}, max err_f_flux={err_f_flux:.2e} | "
                  f"err_L_NS={err_L_NS:.2e}  alpha={alpha:.3f} | "
                  f"L(R_NS)={L_new[r_NS_idx]:.4e} | "
                  f"unconv={unconv_bins} | ")
            #print('J unconverged: ', J[r_NS_idx][unconv_bins])
            #print('unconverged momenta: ', p[unconv_bins])
            F_unc = F_fac[:][unconv_bins]
            print('len F unc: ', len(F_unc))
            if len(F_unc) > 1:
                print('min and max F unconverged: ', np.min(F_unc), np.max(F_unc))
                #print('F unconverged at r_ns: ', F_fac[r_NS_idx][unconv_bins])

            integrand = H_new * E[np.newaxis, :] * p[np.newaxis, :]**2   # (N_r, N_p)
            L_per_bin = np.trapz(integrand, r, axis=0)                # contribution of each bin
            L_total   = np.sum(np.abs(L_per_bin))
            frac = np.abs(L_per_bin) / max(L_total, 1e-300)
            # print("bin 39, 46, 47 luminosity fractions:", frac[[39,46,47]])
            # print('f_Edd at bin 47: ', f_Edd_arr[:,47])
            # print('J at bin 47: ', J[:,47])
            # # print('H for L at bin 47: ', H_for_L[:,47])
            # print('H new at bin 47: ', H_new[:,47])
        
        # truly_done = (converged_bin & ~empty_bin) | dead_bin
        if converged_bin.all():
        # if truly_done.all():
            converged = True
            if verbose:
                print(f"  All {N_p} bins converged at iter {it+1}.")
            break
    else:
        if verbose:
            print(f"  Warning: {int((~converged_bin).sum())} bins did NOT "
                  f"converge in {n_iter} iters "
                  f"(max err_fEdd={err_fEdd:.2e}, max err_F={err_F:.2e}), max err_f_flux={err_f_flux:.2e}. "
                  f"unconv bins: {np.where(~converged_bin)[0]}")

    f_Edd = f_Edd_arr.copy()
    f_flux = f_flux_arr.copy()

    H_live, regime = compute_diffusion_H(
        r, chi_flux, tau_avg, kappa_tr, J, H_new, T_grid, p, E)
    L_live = compute_luminosity(r, H_live, p, E, g_s)

    result = {
        'J': J, 'H': H_new, 'H_live': H_live, 'K': K_new,
        'f_Edd': f_Edd,'f_flux': f_flux, 'L': L_new, 'L_live': L_live, 'regime': regime,
        'n_diff_bins': np.sum(regime > 0),
        'F': F_fac, 'G': G_fac, 'f_eq': f_eq, 'tau_avg': tau_avg,
        'chi_ray': chi_ray,
        'err_conv': err_fEdd, 'err_conv_min': err_fEdd,
        'err_F': err_F, 'err_L_NS': err_L_NS,
        'n_iter_outer': it + 1, 'n_iter_vef_last': it + 1,
        'unconv_bins': unconv_bins,
        'err_fEdd_bin': err_fEdd_bin, 'err_F_bin': err_F_bin,
        'converged_bin': converged_bin,
        'err_J_last': float(err_fEdd), 'err_vef_last': float(err_fEdd),
        'converged': converged, 'stalled': False,
    }

    if compute_spheres:
        if pauli_blocking_chi:
            #removed G
            kappa_ann_eff = Gamma_prod + F_fac * kappa_ann
        else:
            kappa_ann_eff = F_fac * kappa_ann
        r_num, r_scat, r_trans, tau_ann, tau_sc, tau_ray = compute_sphere_radii(
            r, p, chi_ray, kappa_ann_eff, kappa_sc, E_over_p)
        result['r_number']    = r_num
        result['r_scatter']   = r_scat
        result['r_transport'] = r_trans
        result['tau_ann']     = tau_ann
        result['tau_sc']      = tau_sc
        result['tau_ray']     = tau_ray

    return result

def coupling_scan(r, p, mass, mphi,
                  Gamma_prod_0, kappa_ann_0, kappa_sc_0, kappa_tr_0,
                  T_grid, coupling_grid, g0,
                  coupling_power_n, coupling_power_m,
                  g_s=2.0,
                  n_iter=20, n_iter_vef=10,
                  tol=1e-3, tol_vef=1e-6,
                  atol_J=1e-10,
                  w_fEdd=1.0,
                  peak_drop_frac=0.9,
                  use_kappa_star=True, n_E4=20,
                  pauli_blocking_chi=True,
                  r_NS_idx=None,
                  r_cut = None,
                  compute_spheres=False,
                  n_core=10,
                  verbose=True,
                  diagnose_vef=True):
    """
    Run VEF transport solve for each coupling in coupling_grid.
 
    kappa_ann_0 : reference annihilation opacity
    kappa_sc_0  : reference isotropic scattering opacity kappa_0 (= phi_0)
    kappa_tr_0  : reference transport scattering opacity kappa_tr (= phi_0-phi_1)
 
    init_regime latching
    --------------------
    The scan starts each solve in 'free_streaming' init on the rising side of
    L(g), and latches (one-directional) to 'trapping' the first time L(g_NS)
    falls below peak_drop_frac of its running max — i.e. once past the
    luminosity peak. This matches the solver's starting basin to the physical
    regime and removes the unphysical-positive-slope artifact past the peak
    (a free-streaming start there can fail to relax down within n_iter).
    peak_drop_frac closer to 1.0 latches sooner (more sensitive to a sharp
    peak) but is more easily tripped by noise on the rising side.
 
    Three reference luminosities are computed per coupling for diagnostics:
 
      L_fs   : pure free-streaming. F=0, G=G_max, J=0, H=0,
               and scattering switched off (phi_0 = phi_1 = 0). All produced
               radiation escapes — upper bound on L.
 
      L_trap : detailed-balance trapping reference. F=1, G=1, J=f_eq, H=0.
               Radiation locked to absorption-emission equilibrium.
               Flux comes purely from spatial gradient of f_eq (i.e. of T).
 
      L_scat : scattering-modified trapping. F=1, G=1, J=J_converged, H=0.
               Same opacity-correction limits as L_trap, but using the
               actual converged J instead of f_eq. The difference
               L_trap - L_scat measures how much scattering pushes J
               away from the absorption-emission equilibrium.
 
    Returns
    -------
    (results, L_live_scan, L_no_app,
     L_fs_scan, L_trap_scan, L_scat_scan,
     H_no_app, H_live_scan, regime_scan)
    + sphere arrays if compute_spheres=True
    """
    N_r  = len(r)
 
    N_g             = len(coupling_grid)
    N_p             = len(p)
    L_no_app        = np.zeros((N_g, N_r))
    L_live_scan     = np.zeros((N_g, N_r))
    
    L_max_NS        = 0.0
    L_prev_NS       = None
    g_prev          = None
    past_peak       = False     # latched once L(g) falls past its peak
    results         = []
 
    L_fs_scan   = np.zeros((N_g, N_r))
    L_trap_scan = np.zeros((N_g, N_r))
    L_scat_scan = np.zeros((N_g, N_r))
    H_no_app    = np.zeros((N_g, N_r, N_p))
    H_live_scan = np.zeros((N_g, N_r, N_p))
    regime_scan = np.zeros((N_g, N_r, N_p), dtype=int)
 
 
    if compute_spheres:
        r_number_scan    = np.full((N_g, N_p), np.nan)
        r_scatter_scan   = np.full((N_g, N_p), np.nan)
        r_transport_scan = np.full((N_g, N_p), np.nan)
 
    for ig, g in enumerate(coupling_grid):
        if verbose:
            print(f"\nCoupling g = {g:.3e}")
 
        # Regime select: free-streaming on the rising side of L(g), trapping
        # once the latch has flipped (past the peak). Latched from previous
        # couplings, so it applies from the coupling AFTER the peak onward.
        force_regime = "trapping"
        init_regime = force_regime if force_regime is not None else ('trapping' if past_peak else 'free_streaming')
        # init_regime = 'trapping' if past_peak else 'free_streaming'
        if verbose:
            print(f"  init_regime = {init_regime}"
                  + ("  (past L-peak)" if past_peak else ""))
 
        res = solve_transport(
            r, p, mass, mphi,
            Gamma_prod_0, kappa_ann_0, kappa_sc_0, kappa_tr_0,
            T_grid, g, ig, g0,
            coupling_power_n, coupling_power_m,
            g_s=g_s,
            n_iter=n_iter, n_iter_vef=n_iter_vef,
            tol=tol, tol_vef=tol_vef,
            atol_J=atol_J,
            w_fEdd=w_fEdd,
            init_regime=init_regime,
            use_kappa_star=use_kappa_star, n_E4=n_E4,
            pauli_blocking_chi=pauli_blocking_chi,
            r_NS_idx=r_NS_idx,
            r_cut=r_cut,
            compute_spheres=compute_spheres,
            n_core=n_core,
            verbose=verbose,
            diagnose_vef=diagnose_vef)
        results.append(res)
 
        print(f'[grid] g={g:.3e} mphi={mphi:.3e} | '
      f'vef_converged={res["err_vef_last"] < tol_vef}  '
      f'n_vef={res["n_iter_vef_last"]}  '
      f'err_vef={res["err_vef_last"]:.2e}  '
      f'unconv_bins={res["unconv_bins"]}  '
      f'outer_conv={res["converged"]}  '
      f'L_NS={res["L"][r_NS_idx]:.3e}')
        
        # #F=0 and F=1 reference sweeps
        # E_loc    = np.sqrt(p**2 + mass**2)
        # E_over_p = E_loc / p
        # ET = E_loc[np.newaxis, :] / T_grid[:, np.newaxis]
        # gn       = (g/g0)**coupling_power_n
        # gm       = (g/g0)**coupling_power_m
        # # Gamma_prod_g = Gamma_prod_0[ig] #now the production rate input is a 3D array
        # kappa_sc_g   = gm * kappa_sc_0
        # kappa_tr_g   = gm * kappa_tr_0
        # phi_0_g      = kappa_sc_g
        # phi_1_g      = kappa_sc_g - kappa_tr_g
        # f_eq_loc     = safe_feq(E_loc, T_grid)
 
        # if kappa_ann_0 is None:
        #     Gamma_prod_g = Gamma_prod_0[ig]
        #     kappa_ann_g = (Gamma_prod_g * (1.0/np.maximum(f_eq_loc,1e-300) - 1.0)
        #                    if pauli_blocking_chi
        #                    else Gamma_prod_g / np.maximum(f_eq_loc, 1e-300))
        # else:
        #     kappa_ann_g = kappa_ann_0[ig] #same for the annihilation rate

        # if Gamma_prod_0 is None:
        #     kappa_ann_g = kappa_ann_0[ig]
        #     Gamma_prod_g = (kappa_ann_g * np.exp(-ET)
        #                  if pauli_blocking_chi
        #                  else kappa_ann_g * f_eq)
        # else:
        #     Gamma_prod_g = Gamma_prod_0[ig]
            
        # ang_weights_ref = build_angular_weights(
        #     r, b_core=(r[0]*np.arange(10)/10 if len(r) > 1 else None))
 
        # if pauli_blocking_chi:
        #     _, G_max_fac,_,_ = compute_F_G_factors(
        #         np.zeros((N_r, N_p)), p, mass, mphi, T_grid, n_E4=n_E4)
        # else:
        #     G_max_fac = np.ones((N_r, N_p))
        
        # # Three reference luminosities for diagnostic bracketing of L_conv:
        # #
        # #   L_fs   : pure free-streaming (F=0, G=G_max, J=0, H=0,
        # #            phi_0=phi_1=0). No re-absorption, no in-scattering,
        # #            no scattering attenuation. Upper bound on L.
        # #
        # #   L_trap : detailed-balance trapping (F=1, G=1, J=f_eq, H=0).
        # #            Flux from spatial gradient of f_eq alone.
        # #
        # #   L_scat : scattering-modified trapping (F=1, G=1, J=J_conv, H=0).
        # #            Same limits as L_trap but with actual converged J;
        # #            measures how scattering pushes J away from f_eq.
        # #
        # # All three use H=0, so the anisotropic ray-sweep source vanishes.
        # # Each case carries its own (phi_0, phi_1) so the free-streaming
        # # case can zero them out.
        # zero_phi = np.zeros((N_r, N_p))
        # J_conv   = res['J']
        # cases = [
        #     # (F_fixed,                 G_fixed,             J_ref,                phi_0_use, phi_1_use, L_scan_out)
        #     (np.zeros((N_r, N_p)),     G_max_fac,           np.zeros((N_r, N_p)), zero_phi,  zero_phi,  L_fs_scan),
        #     (np.ones((N_r, N_p)),      np.ones((N_r, N_p)), f_eq_loc,             phi_0_g,   phi_1_g,   L_trap_scan),
        #     (np.ones((N_r, N_p)),      np.ones((N_r, N_p)), J_conv,               phi_0_g,   phi_1_g,   L_scat_scan),
        # ]
 
        # for F_fixed, G_fixed, J_ref, phi_0_use, phi_1_use, L_scan_F in cases:
        #     H_ref = np.zeros((N_r, N_p))
        #     chi_ray_F, S_iso_F, S_aniso_F = build_ray_chi_S(
        #         Gamma_prod_g, kappa_ann_g, phi_0_use, phi_1_use,
        #         J_ref, H_ref,
        #         F_fixed, G_fixed,
        #         pauli_blocking_chi=pauli_blocking_chi, init_regime=init_regime)
        #     H_F = np.zeros((N_r, N_p))
        #     for k in range(N_p):
        #         _, H_F[:,k], _, _, _, _ = vef_ray_sweep(
        #             r, chi_ray_F[:,k], S_iso_F[:,k], S_aniso_F[:,k],
        #             E_over_p[k], ang_weights_ref)
        #     L_scan_F[ig] = compute_luminosity(r, H_F, p, E_loc, g_s)
        
        L_NS = res['L'][r_NS_idx]
 
        # Latch free-streaming → trapping for the NEXT coupling: once L has
        # dropped below peak_drop_frac of the running max, we're on the
        # trapping side. Compared against the max from PREVIOUS couplings
        # (before folding L_NS in) and one-directional — never reverts.
        if L_max_NS > 0 and L_NS < peak_drop_frac * L_max_NS:
            past_peak = True
        L_max_NS = max(L_max_NS, L_NS)
 
        if (L_prev_NS is not None and L_NS < 0.5 * L_max_NS
                and L_prev_NS > 0 and L_NS > 0):
            slope = ((np.log10(L_NS) - np.log10(L_prev_NS))
                     / (np.log10(g)  - np.log10(g_prev)))
            if slope > 0:
                print(f"  WARNING Unphysical slope {slope:.2f} at g={g:.3e}")
 
        H_no_app[ig]      = res['H']
        H_live_scan[ig]   = res['H_live']
        regime_scan[ig]   = res['regime']
        L_no_app[ig]      = res['L']
        L_live_scan[ig]   = res['L_live']
        L_prev_NS = L_NS
        g_prev    = g
 
        if verbose and res['n_diff_bins'] > 0:
            regime             = res['regime']
            switched_r_idx, switched_p_idx = np.where(regime > 0)
            print(f"  Post-loop diffusion ({res['n_diff_bins']} bins)  "
                  f"r=[{r[switched_r_idx].min()/km2invmev:.1f}, "
                  f"{r[switched_r_idx].max()/km2invmev:.1f}] km  "
                  f"p=[{p[switched_p_idx].min():.1f}, {p[switched_p_idx].max():.1f}] MeV  "
                  f"regime1(therm)={np.sum(regime==1)}  "
                  f"regime3(scat)={np.sum(regime==3)}  "
                  f"stalled={res['stalled']}")
 
        if compute_spheres:
            r_number_scan[ig]    = res['r_number']
            r_scatter_scan[ig]   = res['r_scatter']
            r_transport_scan[ig] = res['r_transport']
    
    if compute_spheres:
        return (results, L_live_scan, L_no_app,
                L_fs_scan, L_trap_scan, L_scat_scan,
                H_no_app, H_live_scan, regime_scan,
                r_number_scan, r_scatter_scan, r_transport_scan)
    else:
        return (results, L_live_scan, L_no_app,
                L_fs_scan, L_trap_scan, L_scat_scan,
                H_no_app, H_live_scan, regime_scan)

def coupling_scan_reference_sweep(r, p, mass, mphi,
                  Gamma_prod_0, kappa_ann_0, kappa_sc_0, kappa_tr_0,
                  T_grid, coupling_grid, g0,
                  coupling_power_n, coupling_power_m,
                  g_s=2.0,
                  n_iter=20, n_iter_vef=10,
                  tol=1e-3, tol_vef=1e-6,
                  atol_J=1e-10,
                  w_fEdd=1.0,
                  peak_drop_frac=0.9,
                  use_kappa_star=True, n_E4=20,
                  pauli_blocking_chi=True,
                  r_NS_idx=None,
                  compute_spheres=False,
                  n_core=10,
                  verbose=True,
                  diagnose_vef=True,
                  ref_cases=None):
    """
    Three reference luminosities are computed per coupling for diagnostics:
 
      L_fs   : pure free-streaming. F=0, G=G_max, J=0, H=0,
               and scattering switched off (phi_0 = phi_1 = 0). All produced
               radiation escapes — upper bound on L.
 
      L_trap : detailed-balance trapping reference. F=1, G=1, J=f_eq, H=0.
               Radiation locked to absorption-emission equilibrium.
               Flux comes purely from spatial gradient of f_eq (i.e. of T).
 
      L_scat : scattering-modified trapping. F=1, G=1, J=J_converged, H=0.
               Same opacity-correction limits as L_trap, but using the
               actual converged J instead of f_eq. The difference
               L_trap - L_scat measures how much scattering pushes J
               away from the absorption-emission equilibrium.
 
    Returns
    -------
    (results, L_live_scan, L_no_app,
     L_fs_scan, L_trap_scan, L_scat_scan,
     H_no_app, H_live_scan, regime_scan)
    + sphere arrays if compute_spheres=True
    """
    N_r  = len(r)
 
    N_g             = len(coupling_grid)
    N_p             = len(p)
    L_no_app        = np.zeros((N_g, N_r))
    L_live_scan     = np.zeros((N_g, N_r))
    
    L_max_NS        = 0.0
    L_prev_NS       = None
    g_prev          = None
    past_peak       = False     # latched once L(g) falls past its peak
    results         = []
 
    L_fs_scan   = np.zeros((N_g, N_r))
    L_trap_scan = np.zeros((N_g, N_r))
    L_trap_scan_ann = np.zeros((N_g, N_r))
    L_scatloss_scan    = np.zeros((N_g, N_r))
    L_scatloss_tr_scan = np.zeros((N_g, N_r))
    L_scatabs_scan     = np.zeros((N_g, N_r))
    L_scat_scan = np.zeros((N_g, N_r))
    H_no_app    = np.zeros((N_g, N_r, N_p))
    H_live_scan = np.zeros((N_g, N_r, N_p))
    regime_scan = np.zeros((N_g, N_r, N_p), dtype=int)

    cases_to_run = tuple(ref_cases) if ref_cases is not None else REFERENCE_CASES
    _unknown = [c for c in cases_to_run if c not in ('ann', 'scatloss', 'scatloss_tr', 'scatabs')]
    if _unknown:
        raise ValueError(f"Unknown reference case(s): {_unknown}. "
                         f"Valid: 'ann', 'scatloss', 'scatloss_tr', 'scatabs'.")
 
 
    for ig, g in enumerate(coupling_grid):
        if verbose:
            print(f"\nCoupling g = {g:.3e}")
 
        # Regime select: free-streaming on the rising side of L(g), trapping
        # once the latch has flipped (past the peak). Latched from previous
        # couplings, so it applies from the coupling AFTER the peak onward.
        
        # force_regime = None
        # init_regime = force_regime if force_regime is not None else ('trapping' if past_peak else 'free_streaming')
        # # init_regime = 'trapping' if past_peak else 'free_streaming'
        # if verbose:
        #     print(f"  init_regime = {init_regime}"
        #           + ("  (past L-peak)" if past_peak else ""))
        
        #reference sweeps
        E_loc    = np.sqrt(p**2 + mass**2)
        E_over_p = E_loc / p
        ET = E_loc[np.newaxis, :] / T_grid[:, np.newaxis]
        gn       = (g/g0)**coupling_power_n
        gm       = (g/g0)**coupling_power_m
        # Gamma_prod_g = Gamma_prod_0[ig] #now the production rate input is a 3D array
        kappa_sc_g   = gm * kappa_sc_0
        kappa_tr_g   = gm * kappa_tr_0
        phi_0_g      = kappa_sc_g
        phi_1_g      = kappa_sc_g - kappa_tr_g
        f_eq_loc     = safe_feq(E_loc, T_grid)
 
        if kappa_ann_0 is None:
            Gamma_prod_g = Gamma_prod_0[ig]
            kappa_ann_g = (Gamma_prod_g * (1.0/np.maximum(f_eq_loc,1e-300) - 1.0)
                           if pauli_blocking_chi
                           else Gamma_prod_g / np.maximum(f_eq_loc, 1e-300))
        else:
            kappa_ann_g = kappa_ann_0[ig] #same for the annihilation rate
 
        if Gamma_prod_0 is None:
            kappa_ann_g = kappa_ann_0[ig]
            Gamma_prod_g = (kappa_ann * np.exp(-ET)
                         if pauli_blocking_chi
                         else kappa_ann * f_eq)
        else:
            Gamma_prod_g = Gamma_prod_0[ig]
            
        ang_weights_ref = build_angular_weights(
            r, b_core=(r[0]*np.arange(10)/10 if len(r) > 1 else None))
 
        if pauli_blocking_chi:
            _, G_max_fac,_,_ = compute_F_G_factors(
                np.zeros((N_r, N_p)), p, mass, mphi, T_grid, n_E4=n_E4)
        else:
            G_max_fac = np.ones((N_r, N_p))
        
        # Three reference luminosities for diagnostic bracketing of L_conv:
        #
        #   L_fs   : pure free-streaming (F=0, G=G_max, J=0, H=0,
        #            phi_0=phi_1=0). No re-absorption, no in-scattering,
        #            no scattering attenuation. Upper bound on L.
        #
        #   L_trap : detailed-balance trapping (F=1, G=1, J=f_eq, H=0).
        #            Flux from spatial gradient of f_eq alone.
        #
        #   L_scat : scattering-modified trapping (F=1, G=1, J=J_conv, H=0).
        #            Same limits as L_trap but with actual converged J;
        #            measures how scattering pushes J away from f_eq.
        #
        # All three use H=0, so the anisotropic ray-sweep source vanishes.
        # Each case carries its own (phi_0, phi_1) so the free-streaming
        
        # case can zero them out.
        zero_phi = np.zeros((N_r, N_p))
        # J_conv   = res['J']
        
        # Case definitions. Only F, J_ref, phi_0_use actually affect the sweep:
        #   F      -> annihilation extinction (F*kappa_ann in chi_ray),
        #   J_ref  -> in-scattering gain, enters ONLY as phi_0*J in S_iso,
        #   phi_0  -> scattering extinction.
        # G_fixed is unused (removed inside build_ray_chi_S); phi_1_use is inert
        # because H=0 here, so S_aniso=3*phi_1*H/chi_ray vanishes regardless.
        #
        # 'ann'      : (F=1, J=f_eq, phi_0=0). phi_0=0 => J irrelevant, so this is
        #              production+annihilation only. Byte-identical to the prior
        #              single-case behaviour.
        # 'scatloss' : (F=1, J=0, phi_0=kappa_sc). J=0 kills the in-scattering
        #              source, leaving C_scat = -phi_0*f_chi (scatter = pure loss).
        # 'scatabs' : same pure-loss form as 'scatloss'. Structurally identical;
        #             the difference is the OPACITY fed in kappa_sc_0 -- the driver
        #             runs a separate sweep call with the non-isoenergetic
        #             absorption rate for this case.
        # 'scatloss'   : iso TOTAL out-scatter as pure loss (phi_0 = kappa_sc_g).
        # 'scatloss_tr': iso TRANSPORT out-scatter as pure loss (phi_0 = kappa_tr_g).
        #                Both keep phi_1 = 0, so drag = phi_0 directly; they differ
        #                only in whether the total or the (1-cos)-weighted opacity is
        #                the loss rate. The driver feeds the matching rate file into
        #                kappa_sc_0 / kappa_tr_0 respectively.
        case_defs = {
            #  name         : (F_fixed,               G_fixed,             J_ref,                phi_0_use,  phi_1_use, L_scan_out)
            'ann':         (np.ones((N_r, N_p)),  np.ones((N_r, N_p)), f_eq_loc,             zero_phi,   zero_phi, L_trap_scan_ann),
            'scatloss':    (np.ones((N_r, N_p)),  np.ones((N_r, N_p)), np.zeros((N_r, N_p)), kappa_sc_g, zero_phi, L_scatloss_scan),
            'scatloss_tr': (np.ones((N_r, N_p)),  np.ones((N_r, N_p)), np.zeros((N_r, N_p)), kappa_tr_g, zero_phi, L_scatloss_tr_scan),
            'scatabs':     (np.ones((N_r, N_p)),  np.ones((N_r, N_p)), np.zeros((N_r, N_p)), phi_0_g,    zero_phi, L_scatabs_scan),
        }
        cases = [case_defs[name] for name in cases_to_run]
        init_regime = 'trapping' 
        for F_fixed, G_fixed, J_ref, phi_0_use, phi_1_use, L_scan_F in cases:
            H_ref = np.zeros((N_r, N_p))
            chi_ray_F, S_iso_F, S_aniso_F = build_ray_chi_S(
                Gamma_prod_g, kappa_ann_g, phi_0_use, phi_1_use,
                J_ref, H_ref,
                F_fixed, G_fixed,
                pauli_blocking_chi=pauli_blocking_chi, init_regime=init_regime)
            H_F = np.zeros((N_r, N_p))
            for k in range(N_p):
                _, H_F[:,k], _, _, _, _ = vef_ray_sweep(
                    r, chi_ray_F[:,k], S_iso_F[:,k], S_aniso_F[:,k],
                    E_over_p[k], ang_weights_ref)
            L_scan_F[ig] = compute_luminosity(r, H_F, p, E_loc, g_s)
        # print('Luminosity: ', L_scan_F[ig][-2]) 
    _out_arr = {'ann': L_trap_scan_ann, 'scatloss': L_scatloss_scan,
                'scatloss_tr': L_scatloss_tr_scan, 'scatabs': L_scatabs_scan}
    return {name: _out_arr[name] for name in cases_to_run}

