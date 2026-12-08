"""
VEF transport solver for the DM / Z' pipeline.

Stationary Boltzmann transport of a Dirac fermion chi in a proto-neutron-star profile, solved
per momentum bin with the variable-Eddington-factor (VEF) method: a formal solution along
tangent rays gives the closures (Eddington factor f_Edd = K/J and flux factor f_flux = H/J),
and a coupled two-moment (J, H) solve gives the moments. Entry points:
    coupling_scan                  full VEF solve at each coupling
    coupling_scan_reference_sweep  reference sweeps (one ray sweep with fixed closures)

Physics content
  * production Gamma_prod and annihilation kappa_ann = Gamma_prod (1/f_eq - 1) (detailed balance
    with a thermal partner), rescaled by F, the actual-to-thermal partner (chibar) occupation
    ratio (compute_F_factors). With the unblocked production rate, production uses the actual
    partner occupation: Gamma_prod = (1 - F_prod) Gamma_noblock + F_prod Gamma_blocked.
  * chi-nu scattering, isoenergetic, kernel truncated at Legendre order l <= 1:
    C_scat = phi_0 (J - f) + 3 phi_1 H mu, transport opacity kappa_tr = phi_0 - phi_1.
  * vacuum beyond r_cut: the moment solve ends at i_cut with the flux-factor outer boundary
    condition H = f_flux J, and r^2 H is carried outward.

Approximations and safeguards (documented in the functions):
  * delta-M scaling of the l <= 1 kernel, positivity-driven: the smallest fraction of the forward
    peak is removed so that g = phi_1/phi_0 <= 0.3 (kappa_tr unchanged); not Wiscombe's phi_2/phi_0.
  * the anisotropic source is clipped to |S_aniso| <= S_iso, so S_iso + mu S_aniso >= 0.
  * after each moment solve |H| is clipped to <= J.
  * F and F_prod use the vacuum angle-integrated Breit-Wigner kernel (no neutrino blocking in the
    final state), isotropic partners (l = 0), and J held flat above the momentum grid (R_tail
    reports that share).
  * L_diffusion: post-processing that replaces H by the diffusion flux in optically thick bins
    (compute_diffusion_H); stored for diagnostics, the bound uses L.

Convergence: per bin, on f_Edd, F (through the opacities it changes), f_flux at i_cut and the
inner-boundary H; converged bins are frozen; one undamped all-bin verification pass is reported
(verify_dH, verify_dL).
"""

import os
import numpy as np
from scipy.integrate import trapezoid, cumulative_trapezoid
from scipy.linalg import solve_banded
from scipy.interpolate import interp1d, make_interp_spline
import matplotlib.pyplot as plt

km2invmev = 1e5 / 1.973269804e-11      # 1 km in MeV^-1 (hbar c = 1.973269804e-11 MeV cm)

# Default reference-sweep cases of coupling_scan_reference_sweep (the driver passes the
# config's reference_cases). Options:
#   'ann'      : production + annihilation (F=1), scattering off  -> legacy L_*_trap
#   'scatabs'  : same PURE-LOSS structure, but fed the NON-ISOENERGETIC
#                scatter-as-absorption rate (paper-style: any scatter removes the
#                DM, energy transfer allowed).
# Use any subset, e.g. ('ann', 'scatabs','scatloss', 'scatloss_tr').
REFERENCE_CASES = ('ann',)

# Extinction used in each ray cell of integrate_ray:
#   "upper"   : chi at the cell's outer radial node
#   "logmean" : logarithmic mean of chi at the cell's two end nodes, (a-b)/ln(a/b)
#               = exact cell average for chi exponential between the nodes
CHI_CELL = "logmean"

def compute_weights(dtau):
    """
    Weights for piecewise-linear formal solution:
        f_{i+1} = f_i*exp(-dtau) + alpha*S_i + beta*S_{i+1}

    with S linear in tau across the cell, f_{i+1} - f_i e^{-dtau} = int_0^dtau S(t) e^{-(dtau-t)} dt:
        alpha (weight of S_i,     the cell's START) = [1-(1+dtau)*exp(-dtau)] / dtau
        beta  (weight of S_{i+1}, the cell's END)   = 1 - exp(-dtau) - alpha = 1 - (1-exp(-dtau))/dtau
    so that a thick cell gives f_{i+1} -> S_{i+1} - (S_{i+1}-S_i)/dtau (diffusion limit).

    dtau = inf (overflow) is capped at 1e300 (f -> S_{i+1}).

    Taylor expansion for dtau < THRESH to avoid cancellation.
    """
    THRESH = 1e-4
    alpha  = np.empty_like(dtau, dtype=float)
    beta   = np.empty_like(dtau, dtype=float)

    thick = dtau >= THRESH
    thin  = ~thick

    if np.any(thick):
        d = np.minimum(dtau[thick], 1e300)
        e = np.exp(-d)
        alpha[thick] = (1.0 - (1.0 + d) * e) / d
        beta[thick]  = 1.0 - e - alpha[thick]

    if np.any(thin):
        d  = dtau[thin]
        d2 = d*d; d3 = d2*d; d4 = d3*d
        alpha[thin] = d/2.0 - d2/3.0  + d3/8.0  - d4/30.0
        beta[thin]  = d/2.0 - d2/6.0  + d3/24.0 - d4/120.0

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

    chi_ray, S_iso, S_aniso_coef may also be [N_r, M] with E_over_p [M]
    (M momentum bins solved together: the ray geometry is the same for all bins);
    the outputs are then [N_r, M]. 1D inputs give 1D outputs as before.

    Returns
    -------
    f_out[N_r], f_in[N_r], tau_out[N_r].
    """
    N_r = len(r)
    one_bin = np.ndim(chi_ray) == 1
    if one_bin:
        chi_ray, S_iso, S_aniso_coef = chi_ray[:, None], S_iso[:, None], S_aniso_coef[:, None]
    E_over_p = np.atleast_1d(np.asarray(E_over_p, float))
    M = chi_ray.shape[1]
    idx = np.where(r >= b)[0] #indices where the ray intersects this radial shell
    if len(idx) == 0:
        z = np.zeros((N_r, M)) if not one_bin else np.zeros(N_r)
        return z, z.copy(), z.copy() #if ray doesnt intersect

    s_pos   = np.sqrt(r[idx]**2 - b**2) #positive branch, outgoing direction along the ray
    s_neg = -s_pos[::-1] #negative branch, incoming direction
    s_grid  = np.concatenate([s_neg, s_pos]) #from -smax to smax

    # Mirror source components across the tangent point.
    # On the s < 0 leg, the underlying r values are the same as on s > 0
    # but the propagation direction is reversed (mu changes sign).
    S_iso_grid    = np.concatenate([ S_iso[idx][::-1],         S_iso[idx]])
    S_aniso_grid  = np.concatenate([ S_aniso_coef[idx][::-1],  S_aniso_coef[idx]])

    # Local mu at each s-node (signed: negative on inward leg).
    mu_grid = (s_grid / np.sqrt(b**2 + s_grid**2))[:, None]

    # Full source at each node: isotropic part + mu * anisotropic coefficient.
    S_grid = S_iso_grid + mu_grid * S_aniso_grid

    n  = len(s_grid)
    ds = np.diff(s_grid)

    s_mid   = 0.5 * (s_grid[:-1] + s_grid[1:])
    r_mid   = np.sqrt(b**2 + s_mid**2)
    if CHI_CELL == "logmean":
        chi_grid = np.concatenate([chi_ray[idx][::-1], chi_ray[idx]])   # chi at the s-nodes
        ca, cb = chi_grid[:-1], chi_grid[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            lm = (ca - cb) / np.log(ca / cb)
        # a cell with a zero end (medium -> vacuum, e.g. at the vacuum cut) is vacuum: the log-linear
        # profile goes to 0 there, so the medium ends at the last node with chi > 0; equal ends: that value
        edge = (ca <= 0) | (cb <= 0)
        same = ~edge & (np.abs(ca - cb) <= 1e-12 * np.maximum(ca, cb))
        chi_mid = np.where(edge, 0.0, np.where(same, 0.5 * (ca + cb), lm))
    else:
        j_mid   = np.searchsorted(r, r_mid, side='left')
        j_mid   = np.clip(j_mid, 0, N_r - 1)
        chi_mid = chi_ray[j_mid]

    Source_mid   = 0.5 * (S_grid[:-1] + S_grid[1:])
    dtau     = np.maximum(E_over_p[None, :] * chi_mid * ds[:, None], 0.0)
    exp_dtau = np.exp(-dtau)
    alpha, beta = compute_weights(dtau)

    f_grid    = np.zeros((n, M))
    f_grid[0] = 0.0
    for i in range(n - 1):
        f_grid[i+1] = (f_grid[i] * exp_dtau[i]
                       + alpha[i] * S_grid[i]
                       + beta[i]  * S_grid[i+1])

    n_shells = len(idx)

    dtau_out     = dtau[n_shells:]
    tau_cumright = np.concatenate([np.cumsum(dtau_out[::-1], axis=0)[::-1], np.zeros((1, M))])

    tau_out_ray = np.zeros((N_r, M))
    tau_out_ray[idx] = tau_cumright[:n_shells]

    f_in  = np.zeros((N_r, M));  f_in[idx]  = f_grid[:n_shells][::-1]
    f_out = np.zeros((N_r, M));  f_out[idx] = f_grid[n_shells:]
    if one_bin:
        return f_out[:, 0], f_in[:, 0], tau_out_ray[:, 0]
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

    # atan(Amax/MG) - atan(Amin/MG) without cancellation (same map as rates.py)
    u_hi = Amax / MGamma
    u_lo = Amin / MGamma
    den = 1.0 + u_lo * u_hi
    with np.errstate(divide='ignore', invalid='ignore'):
        atan_term = np.arctan((u_hi - u_lo) / den) + np.where(den < 0.0, np.pi, 0.0)
    atan_term = np.where(den == 0.0, 0.5 * np.pi, atan_term)

    I_exact = (
        8.0 / 3.0
        + 2.0 * (M2 + mchi**2) / (3.0 * p3 * p4) * log_term
        + 2.0 * M * (M2 + 2.0 * mchi**2)
        / (3.0 * p3 * p4 * Gamma) * atan_term
    )

    I[exact] = I_exact[exact]

    # far from the pole the three terms above cancel to ~ s^2/M^4; integrate
    #     I = 2/(3 p3 p4) INT_{smin}^{smax} [s(s+2m^2) + M^2 Gamma^2] / ((s-M^2)^2 + M^2 Gamma^2) ds
    #     directly (integrand smooth: pole farther than the interval width).
    gap = np.where(smax < M2, M2 - smax, smin - M2)
    far = exact & (gap > np.maximum(smax - smin, MGamma))
    if np.any(far):
        xg, wg = np.polynomial.legendre.leggauss(32)
        a, b = smin[far], smax[far]
        s = 0.5 * (b - a)[:, None] * xg + 0.5 * (b + a)[:, None]
        f = (s * (s + 2.0 * mchi**2) + MGamma**2) / ((s - M2)**2 + MGamma**2)
        I[far] = 2.0 / (3.0 * p3[far] * p4[far]) * 0.5 * (b - a) * (f @ wg)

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

def compute_F_factors(J, p, mass, mphi, T_grid, g=None, n_E4=400,
                      f_max=np.inf, return_tail=False, return_Fprod=False):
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
      * return_Fprod=True: also returns F_prod, the
        partner-occupancy factor of the PRODUCTION blocking (1 - f_chibar). By detailed
        balance (mu_nu + mu_nubar = 0, E1 + E2 = E3 + E4) the production kernel is the
        annihilation kernel times exp(-(E3+E4)/T); exp(-E3/T) cancels in the ratio, so
        F_prod(r, E3) = INT w e^{-E4/T} J dE4 / INT w e^{-E4/T} f_eq dE4.
      * return_tail=True: also returns R_tail, the share of the F numerator from E4 above the
        momentum grid (where J is held flat at its last value).

    Returns F, or (F, F_prod), or (F, R_tail).

    f_max: F = actual/equilibrium partner density can exceed 1 when the partner is over-dense
    (chibar streaming in from hotter layers). kappa_ann is the equilibrium-partner rate, so the
    enhancement is physical and the default is f_max = np.inf (no cap).
    """
    N_r, N_p = len(T_grid), len(p)
    Fout = np.ones((N_r, N_p))

    # Need a finite mediator width to build the propagator. Without g (or with
    # mphi <= 2 mchi, no s-channel pole) there is no off-shell weight to form;
    # return the neutral (no-correction) factor.
    if g is None or mphi <= 2.0 * mass or not (mphi * _chi_width(g, mass, mphi) > 0.0):
        if return_tail:
            return Fout, np.zeros((N_r, N_p))
        if return_Fprod:
            return Fout, np.ones((N_r, N_p))
        return Fout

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
    NJ_tail = np.zeros((N_r, N_p))       # diagnostic: numerator part above the J grid
    NJ_prod  = np.zeros((N_r, N_p))      # F_prod: same integrals with weight w e^{-E4/T}
    NEQ_prod = np.zeros((N_r, N_p))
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
        if return_Fprod:
            w_prod = w * np.exp(-E4 / Ti)                   # detailed-balance weight of production
            NJ_prod[i]  = _trapz_rows(w_prod * J4,   E4)
            NEQ_prod[i] = _trapz_rows(w_prod * feq4, E4)
        if return_tail:
            # J is held flat at its last grid value above E_top: that part of NJ
            E_top = E3[good][-1]
            NJ_tail[i] = _trapz_rows(np.where(E4 >= E_top, w * J4, 0.0), E4)

    # --- assemble F -----------------------------------------------------------
    with np.errstate(divide='ignore', invalid='ignore'):
        F = NJ / NEQ
    # cold/dead zone: equilibrium partner density negligible -> annihilation off,
    # F irrelevant (kappa_ann ~ 0 there) -> set neutral 1.0.
    F = np.where(np.isfinite(F), F, 1.0)
    F = np.clip(F, 0.0, f_max)                              # lower: occupation >= 0; upper: OPEN (see f_max)
    Fout = F

    if return_tail:
        with np.errstate(divide='ignore', invalid='ignore'):
            R_tail = np.where(NJ > 0.0, NJ_tail / NJ, 0.0)
        R_tail = np.nan_to_num(R_tail, nan=0.0, posinf=0.0, neginf=0.0)
        return Fout, R_tail

    if return_Fprod:
        with np.errstate(divide='ignore', invalid='ignore'):
            F_prod = NJ_prod / NEQ_prod
        F_prod = np.where(np.isfinite(F_prod), F_prod, 1.0)   # same neutral value as F
        F_prod = np.clip(F_prod, 0.0, f_max)
        return Fout, F_prod
    return Fout

def build_ray_chi_S(Gamma_prod, kappa_ann, phi_0, phi_1, J, H, F,
                    pauli_blocking_chi=True):
    """
    Build chi_ray and the two source components (isotropic + anisotropic)
    for the formal solution along rays.

    The scattering collision term truncated at Legendre order l=1 is:

        C_scat(r, p, mu) = phi_0(J - f) + 3 * phi_1 * H * mu

    Combined with absorption/emission this gives total extinction and a
    source S(r, mu) = S_iso(r) + mu * S_aniso_coef(r):

        chi_ray      = Gamma_prod + F*kappa_ann + phi_0   [pb]
                     =              F*kappa_ann + phi_0   [nopb]

        S_iso        = (Gamma_prod + phi_0 * J) / chi_ray

        S_aniso_coef = 3 * phi_1 * H / chi_ray, clipped to |S_aniso_coef| <= S_iso so that the
                       source S_iso + mu S_aniso_coef stays non-negative for every mu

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
    F                     : [N_r, N_p] or [N_r]
    pauli_blocking_chi    : bool

    Returns
    -------
    chi_ray, S_iso, S_aniso_coef : arrays of the same shape as inputs.
    """
    # ---- delta-M scaling (positivity-driven) --------------------------
    # The l<=1 truncated kernel  R = phi_0/2 + 3/2 phi_1 P_1  goes negative at
    # backscattering once g = phi_1/phi_0 > 1/3.  Split off a fraction f of the
    # forward peak as a delta function (a null operation) and renormalise
    # (the delta-M form of Wiscombe 1977, with f fixed by positivity, not by phi_2/phi_0):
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
    # source positivity: S_iso + mu S_aniso_coef >= 0 for every mu
    S_aniso_coef = np.clip(S_aniso_coef, -S_iso, S_iso)
    return chi_ray, S_iso, S_aniso_coef

def compute_sphere_radii(r, p, chi_ray, kappa_ann_eff, kappa_sc, E_over_p):
    """
    Compute the three sphere radii per momentum bin.

    Number sphere    (r_number)   : outermost r where tau_ann  >= 1
                                    tau_ann  = (E/p) * int_r^out kappa_ann_eff dr
                                    kappa_ann_eff = Gamma_prod + F*kappa_ann

    Scattering sphere (r_scatter) : outermost r where tau_sc >= 1
                                    tau_sc = (E/p) * int_r^out kappa_sc dr

    Transport sphere  (r_transport): outermost r where tau_ray >= 1
                                    tau_ray = (E/p) * int_r^out chi_ray dr
                                    chi_ray = Gamma_prod + F*kappa_ann + kappa_sc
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
                           F_fac, E_over_p,
                           J_ray, H_ray,
                           f_flux,
                           i_cut,
                           pauli_blocking_chi=True,
                           tau_avg=None):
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
    # outer face of the boundary cell; if the cut is the last node there is no stored
    # edge beyond it, so take it half a cell out
    r2_out  = (r2_edge[i_last] if i_last < N_r - 1
               else (r[-1] + 0.5 * (r[-1] - r[-2]))**2)
    re_r_bc = r2_out / (r[i_last]**2 * dr_cen[i_last])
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
    # the boundary cell's outer face carries the BC flux H = f_flux*J (the flux
    # that leaves into the vacuum); its centre value is the mean of its two faces,
    # as for every other cell.
    H_out = f_flux_last * max(J_new[i_last], 0.0)
    H_new[i_last] = 0.5 * (H_edge[i_last - 1] + H_out)

    # ---- vacuum region: carry r^2 H of the OUTER face, set J = H/f_flux ---
    # (the solved J of the boundary cell is kept)
    r2H_cut = r2_out * H_out
    for j in range(i_last + 1, N_r):
        H_new[j] = r2H_cut / r[j]**2
    with np.errstate(divide='ignore', invalid='ignore'):
        for j in range(i_last + 1, N_r):
            ff = f_flux[j]
            if ff > 1e-6:
                J_new[j] = H_new[j] / ff
    J_new = np.maximum(J_new, 1e-300)

    return J_new, H_new

_RAY_W_CACHE = {"aw": None, "w": None}

def _ray_moment_weights(ang_weights):
    """Per ray b: (node indices, a, bw, c weights) it carries in compute_moments, i.e.
    J_i = 1/2 sum_rays a (f_out + f_in), H_i = 1/2 sum bw (f_out - f_in), K_i = 1/2 sum c (f_out + f_in),
    tau_avg_i = sum a tau_out. Cached for the ang_weights object last seen."""
    if _RAY_W_CACHE["aw"] is ang_weights:
        return _RAY_W_CACHE["w"]
    acc = {}
    for i, entry in enumerate(ang_weights):
        if len(entry[0]) == 0:
            continue
        a_j, b_j, bw_j, c_j = entry[1], entry[2], entry[3], entry[4]
        for jj, bv in enumerate(b_j):
            acc.setdefault(float(bv), []).append((i, a_j[jj], bw_j[jj], c_j[jj]))
    w = {bv: (np.array([x[0] for x in l], dtype=int), np.array([x[1] for x in l]),
              np.array([x[2] for x in l]), np.array([x[3] for x in l])) for bv, l in acc.items()}
    _RAY_W_CACHE["aw"], _RAY_W_CACHE["w"] = ang_weights, w
    return w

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

    # moments accumulated ray by ray (same weights as compute_moments), so the
    # ray solutions of all momentum bins are never stored together; chi_ray, S_iso,
    # S_aniso_coef may be [N_r] or [N_r, M] (M bins in one sweep, E_over_p [M]).
    w_ray = _ray_moment_weights(ang_weights)
    tail  = np.shape(chi_ray)[1:]
    sh    = (-1,) + (1,) * len(tail)
    J_ray = np.zeros((N_r,) + tail); H_ray = np.zeros((N_r,) + tail)
    K_ray = np.zeros((N_r,) + tail); tau_avg = np.zeros((N_r,) + tail)
    for bv in b_list:
        if bv not in w_ray:
            continue
        fo, fi, to = integrate_ray(bv, r, chi_ray, S_iso, S_aniso_coef, E_over_p)
        ii, wa, wb, wc = w_ray[bv]
        fp, fm = fo[ii] + fi[ii], fo[ii] - fi[ii]
        J_ray[ii]   += 0.5 * wa.reshape(sh) * fp
        H_ray[ii]   += 0.5 * wb.reshape(sh) * fm
        K_ray[ii]   += 0.5 * wc.reshape(sh) * fp
        tau_avg[ii] += wa.reshape(sh) * to[ii]
    with np.errstate(divide='ignore', invalid='ignore'):
       f_Edd = np.where(J_ray > 0, K_ray / J_ray, 1.0/3.0) #set to trapping
       f_flux = np.where(J_ray > 0, H_ray / J_ray, 0.0)

    f_Edd = np.clip(f_Edd, 0.0, 1.0)
    f_flux = np.clip(f_flux, 0.0, 1.0)

    return J_ray, H_ray, K_ray, tau_avg, f_Edd, f_flux

def compute_diffusion_H(r, chi, tau_avg, kappa_1, J, H_transport,
                        T_grid, p, E,
                        tau_threshold=1.0,
                        tau_local_threshold=1.0,
                        grad_threshold=0.3,
                        abs_scat_threshold=50.0,
                        thermal_consistency_eps=0.1,
                        verbose=True,
                        i_cut=None):
    """
    Post-loop diffusion switch.

    Vacuum-cut node (i_cut given): tau_avg there is the ray depth to a vacuum
    (~0 by construction), so the escape-depth gate is replaced by the local one,
    tau_local = (E/p) chi / |dlnT/dr| > tau_local_threshold, i.e. the medium is
    taken to continue beyond the cut for about a temperature scale height. The
    regime-3 gradient there uses nodes i_cut-2, i_cut-1 (the cut node's J is
    depleted by the vacuum BC); regime 1 uses df_eq/dr from the T profile as
    everywhere else. For bins that switch at the cut node, r^2 H_out of that node
    is carried outward, so L_diffusion(r > r_cut) = L_diffusion(r_cut).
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

    ic = int(i_cut) if (i_cut is not None and 2 <= int(i_cut) < N_r) else None
    if ic is not None:                      # one-sided gradient away from the vacuum
        dJdr[ic] = (J[ic - 1] - J[ic - 2]) / (r[ic - 1] - r[ic - 2])
        with np.errstate(divide='ignore', invalid='ignore'):
            grad_J[ic] = np.where(J[ic - 1] > 0,
                                  lambda_mfp[ic] * np.abs(dJdr[ic]) / J[ic - 1], 0.0)

    H_out  = H_transport.copy()
    regime = np.zeros((N_r, N_p), dtype=int)

    n_thermal_inconsistent = 0
    inconsistent_p = []
    inconsistent_r = []

    for i in range(N_r):
        for k in range(N_p):
            # primary: escape optical depth (local depth at the vacuum-cut node)
            if (tau_local[i, k] <= tau_local_threshold if i == ic
                    else tau_avg[i, k] <= tau_threshold):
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
                    ii = i - 1 if i == ic else i   # cut node J is vacuum-depleted; check one node in
                    err = abs(J[ii, k] - feq_grid[ii, k]) / max(feq_grid[ii, k], 1e-300)
                    if err > thermal_consistency_eps:
                        n_thermal_inconsistent += 1
                        inconsistent_p.append(p[k])
                        inconsistent_r.append(r[i])
                continue

            # regime-3: scattering diffusion
            if grad_J[i, k] < grad_threshold:
                regime[i, k] = 3
                if chi[i, k] > 0:
                    H_out[i, k] = -(p[k]/E[k]) / (3.0*chi[i,k]) * dJdr[i,k]
                continue

            # fallback: transport
            regime[i, k] = 0

    if ic is not None and ic < N_r - 1:      # carry the switched cut-node flux outward
        sw = regime[ic] > 0
        if sw.any():
            H_out[ic + 1:, sw] = (r[ic]**2 * H_out[ic, sw])[None, :] / (r[ic + 1:]**2)[:, None]
        if verbose:
            print(f"  [diffusion] cut node: {int(sw.sum())}/{N_p} bins switched to diffusion "
                  f"(regime1={int((regime[ic]==1).sum())}, regime3={int((regime[ic]==3).sum())})")

    if verbose and n_thermal_inconsistent > 0:
        inconsistent_p = np.array(inconsistent_p)
        inconsistent_r = np.array(inconsistent_r)
        km = km2invmev
        print(f"  WARNING: {n_thermal_inconsistent} regime-1 bins have "
              f"|J-feq|/feq > {thermal_consistency_eps:.2f}")
        print(f"    r=[{inconsistent_r.min()/km:.1f},{inconsistent_r.max()/km:.1f}]km "
              f"p=[{inconsistent_p.min():.1f},{inconsistent_p.max():.1f}]MeV")

    return H_out, regime

def solve_transport(r, p, mass, mphi,
                    Gamma_prod_0, kappa_ann_0, kappa_sc_0, kappa_tr_0,
                    T_grid, g, ig, g0,
                    coupling_power_m,
                    g_s=2.0,
                    n_iter=200,
                    tol_vef=1e-6,
                    w_fEdd=1.0,
                    use_kappa_star=True, n_E4=20,
                    pauli_blocking_chi=True,
                    r_NS_idx=None,
                    r_cut=None,
                    compute_spheres=False,
                    n_core=10,
                    verbose=True,
                    tol_H=None,
                    Gamma_prod_noblock_0=None):
    """
    Stationary VEF transport at one coupling g (grid index ig), one self-consistent loop.

    Inputs (per particle, chi; chibar is identical)
      Gamma_prod_0 [N_g, N_r, N_p] : production rate with the thermal partner blocking
      kappa_ann_0  [N_g, N_r, N_p] or None : annihilation opacity; None -> detailed balance,
                                     kappa_ann = Gamma_prod (1/f_eq - 1)  (pauli_blocking_chi)
      kappa_sc_0, kappa_tr_0 [N_r, N_p] : scattering and transport opacities at g0, scaled by
                                     (g/g0)^coupling_power_m
      Gamma_prod_noblock_0 [N_g, N_r, N_p] or None : production rate without the partner blocking.
          If given, the production rate used in the solve is
              Gamma_prod = (1 - F_prod) Gamma_prod_noblock + F_prod Gamma_prod_blocked,
          with F_prod from compute_F_factors(return_Fprod=True), damped and updated with F;
          kappa_ann stays the equilibrium-partner rate. None: thermal-partner blocking everywhere.
      r_cut : vacuum beyond this radius (rates zeroed there by the caller); the moment solve ends
              at i_cut with the flux-factor boundary condition.

    Iteration (Friesen/Auer ordering):
      * warm start at LTE: J = f_eq, one ray sweep per bin; the swept J is the starting field and
        the swept closures (f_Edd, f_flux) seed the first moment solve.
      * each pass: closures F (and F_prod) from the current J, damped; moment solve -> J, H with the
        previous pass's f_Edd; source rebuilt from the new J; ray sweep -> f_Edd, f_flux, J_ray,
        H_ray, tau for the next pass.
      * per-bin convergence (r <= r_cut): f_Edd (RMS change), the F residual F[J^(n+1)] - F_fac^(n)
        measured through the opacities it changes, f_flux at i_cut, H_ray(r0) (inner boundary),
        optionally H (tol_H); converged bins are frozen. F damping is adaptive.
      * after the loop: one undamped all-bin verification pass (verify_dH, verify_dL), R_tail, the
        diffusion post-processing (H_diffusion, L_diffusion) and, if asked, the sphere radii.
    """
    N_r = len(r)
    N_p = len(p)

    E        = np.sqrt(p**2 + mass**2)
    E_over_p = E / p

    gm = (g / g0) ** coupling_power_m
    kappa_sc   = gm * kappa_sc_0
    kappa_tr   = gm * kappa_tr_0
    phi_0 = kappa_sc
    phi_1 = kappa_sc - kappa_tr

    f_eq = safe_feq(E, T_grid)

    Gamma_prod = Gamma_prod_0[ig]
    if kappa_ann_0 is None:
        kappa_ann = (Gamma_prod * (1.0 / np.maximum(f_eq, 1e-300) - 1.0)
                     if pauli_blocking_chi
                     else Gamma_prod * (1.0 / np.maximum(f_eq, 1e-300)))
    else:
        kappa_ann = kappa_ann_0[ig]

    # partner-occupation production: blocked (thermal partner) and unblocked (empty partner) rates
    Gamma_prod_blocked = Gamma_prod
    Gamma_prod_noblock = None if Gamma_prod_noblock_0 is None else Gamma_prod_noblock_0[ig]

    def _prod_from_Fprod(Fp):
        """Production rate for the actual partner occupation (F_prod); blocked rate if no unblocked one."""
        if Gamma_prod_noblock is None or Fp is None:
            return Gamma_prod_blocked
        return (1.0 - Fp) * Gamma_prod_noblock + Fp * Gamma_prod_blocked

    def _F_factors(Jx):
        """(F, F_prod) of the field Jx; F_prod is None without the unblocked rate."""
        if Gamma_prod_noblock is None:
            return compute_F_factors(Jx, p, mass, mphi, T_grid, g=g, n_E4=n_E4), None
        return compute_F_factors(Jx, p, mass, mphi, T_grid, g=g, n_E4=n_E4, return_Fprod=True)

    if r_cut is not None:
        i_cut_vec = int(np.where(r <= r_cut)[0][-1])
    else:
        # no vacuum cut: the medium ends where the total opacity becomes negligible
        chi_prof = np.max(Gamma_prod + kappa_ann + kappa_sc, axis=1)   # (N_r,)
        floor    = chi_prof.max() * 1e-10
        nz       = np.where(chi_prof >= floor)[0]
        i_cut_vec = int(nz[-1]) if len(nz) else N_r - 1

    if r_NS_idx is None:
        r_NS_idx = np.argmin(np.abs(r - r[-1] / 4.0))

    if np.max(Gamma_prod) < 1e-100:
        if verbose:
            print("  Gamma_prod negligible everywhere -- skipping transport, L=0.")
        zero = np.zeros(N_r)
        res0 = {'J': np.zeros((N_r, N_p)), 'H': np.zeros((N_r, N_p)),
                'K': np.zeros((N_r, N_p)),
                'f_Edd': np.full((N_r, N_p), 1/3), 'L': zero,
                'F': np.zeros((N_r, N_p)), 'F_prod': None,
                'f_eq': f_eq, 'tau_avg': np.zeros((N_r, N_p)),
                'chi_ray': np.zeros((N_r, N_p)),
                'err_conv': 0.0, 'err_F': 0.0, 'err_L_NS': 0.0,
                'n_iter_outer': 0,
                'unconv_bins': np.array([], dtype=int),
                'converged': True,
                'H_diffusion': np.zeros((N_r, N_p)), 'L_diffusion': zero.copy(),
                'f_flux': np.zeros((N_r, N_p)),
                'regime': np.zeros((N_r, N_p), dtype=int), 'n_diff_bins': 0,
                'verify_dH': 0.0, 'verify_dL': 0.0,
                'R_tail': np.zeros((N_r, N_p))}
        if compute_spheres:
            res0.update({'r_number': np.full(N_p, np.nan),
                         'r_scatter': np.full(N_p, np.nan),
                         'r_transport': np.full(N_p, np.nan),
                         'tau_ann': np.zeros((N_r, N_p)),
                         'tau_sc': np.zeros((N_r, N_p)),
                         'tau_ray': np.zeros((N_r, N_p))})
        return res0

    if n_core > 0:
        b_core = r[0] * np.arange(n_core) / n_core
    else:
        b_core = None
    ang_weights = build_angular_weights(r, b_core=b_core)

    # --- seed the field at LTE: J = f_eq (Friesen warm start, S = B), H from the diffusion
    #     gradient of f_eq (outward only; zero inside 1 km)
    J = f_eq.copy()             # copy: the warm-start sweep writes J in place
    if use_kappa_star:
        F_fac, Fp_fac = _F_factors(J)
    else:
        F_fac = np.ones((N_r, N_p))
        Fp_fac = None if Gamma_prod_noblock is None else F_fac.copy()
    if verbose:
        print('initial F factor at r_ns: ', F_fac[r_NS_idx])
        if Fp_fac is not None:
            print('initial F_prod factor at r_ns: ', Fp_fac[r_NS_idx])
    Gamma_prod = _prod_from_Fprod(Fp_fac)       # F_prod ~ 1 at J = f_eq: the blocked rate
    if pauli_blocking_chi:
        chi_eq = Gamma_prod + F_fac * kappa_ann + kappa_tr
    else:
        chi_eq = F_fac * kappa_ann + kappa_tr
    chi_floor = 1e-300

    dJdr_eq = np.gradient(J, r, axis=0)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        H_new = -p / E * 1.0 / (3.0 * chi_eq) * dJdr_eq
    H_new = np.where(chi_eq > chi_floor, H_new, 0.0)
    gradient_mask = dJdr_eq > 0.0
    radial_mask = r[:, None] / km2invmev < 1
    H_new[gradient_mask | radial_mask] = 0.0
    H_new = np.abs(np.nan_to_num(H_new, nan=0.0, posinf=0.0, neginf=0.0))
    # momentum columns with no production at any radius are dead (never populated)
    prod_per_bin = np.max(np.abs(Gamma_prod), axis=0)
    dead_bin     = prod_per_bin < 1e-100
    if verbose and dead_bin.any():
        print(f'  dead momentum bins (no production): {np.where(dead_bin)[0]}')

    f_Edd_arr = np.full((N_r, N_p), 1.0/3.0)
    f_flux_arr = np.full((N_r, N_p), 0.0)

    K_new     = np.zeros((N_r, N_p))
    tau_avg   = np.zeros((N_r, N_p))

    converged = False
    err_F     = np.inf
    err_L_NS  = np.inf

    # --- per-bin convergence state (independent bins + freezing) ---
    # A bin is converged when the closure inputs of its moment solve have settled
    # (f_Edd, F, f_flux at i_cut, H_ray(r0)) below tol_vef; it is then FROZEN (skipped
    # on later passes). The bins are not fully decoupled -- F at E3 integrates J over the
    # partner energies E4, i.e. over other bins; the verification pass after the loop
    # measures whether freezing left any drift.
    #
    # F DAMPING:
    #   - F_new      : RAW closure from compute_F_factors(J) -- undamped.
    #   - F_fac      : DAMPED, F_fac = (1-alpha)*F_prev + alpha*F_new; feeds chi_flux and the source.
    #   - convergence: residual F[J^(n+1)] - F_fac^(n), F_fac^(n) being the factor that
    #                  produced J^(n+1); r <= r_cut only.
    #   - alpha      : adaptive -- halve on rising F residual (oscillation), else *1.2,
    #                  bounded [0.02, 1.0].

    converged_bin = np.zeros(N_p, dtype=bool)
    err_fEdd_bin  = np.full(N_p, np.inf)
    err_f_flux_bin= np.full(N_p, np.inf)
    err_F_bin     = np.full(N_p, np.inf)
    tol_ratio     = tol_vef          # shared tolerance for all tested quantities
    empty_bin     = np.zeros(N_p, dtype=bool)
    err_Hray0_bin   = np.full(N_p, np.inf)   # inner BC H_ray(r0)
    err_H_bin       = np.full(N_p, np.inf)   # H change inside the cut (reported; gated if tol_H)
    err_Frel_bin    = np.full(N_p, np.inf)   # plain relative F residual (reported only)
    err_F_bin_prev  = np.full(N_p, np.inf)   # for the like-for-like damping decision
    rin = slice(0, i_cut_vec + 1)            # radii where the closures enter the solve

    # Production-dead columns: out of the gate from iteration 1
    converged_bin[dead_bin] = True
    empty_bin[dead_bin]     = True
    J[:, dead_bin]          = 0.0
    H_new[:, dead_bin]      = 0.0
    f_Edd_arr[:, dead_bin]  = 1.0/3.0
    f_flux_arr[:, dead_bin] = 0.0
    alpha      = 1.0

    # Seed raw F_new and the damped F_fac from the seed J
    if use_kappa_star:
        F_new, Fp_new = _F_factors(J)
    else:
        F_new = np.ones((N_r, N_p))
        Fp_new = None if Gamma_prod_noblock is None else F_new.copy()

    F_fac      = F_new.copy()       # damped == raw at the seed
    Fp_fac     = None if Fp_new is None else Fp_new.copy()   # damped F_prod, as F_fac
    Gamma_prod = _prod_from_Fprod(Fp_fac)

    # =====================================================================
    # WARM START (LTE analog): one ray sweep per bin from the equilibrium-seeded field.
    # The swept J_ray becomes the starting field; (J_ray, H_ray, tau, f_Edd, f_flux)
    # are the closure package the pass-0 moment solve reads.
    # =====================================================================
    J_ray_arr = J.copy()
    H_ray_arr = H_new.copy()

    chi_ray_ws, S_iso_ws, S_aniso_ws = build_ray_chi_S(
        Gamma_prod, kappa_ann, phi_0, phi_1, J, H_new,
        F_fac, pauli_blocking_chi=pauli_blocking_chi)
    chi_ray_ws = np.maximum(chi_ray_ws, 1e-300)
    ks = np.where(~dead_bin)[0]           # all live bins in one sweep
    if ks.size:
        J_ray_k, H_ray_k, K_ray_k, tau_k, f_Edd_k, f_flux_k = vef_ray_sweep(
            r, chi_ray_ws[:, ks], S_iso_ws[:, ks], S_aniso_ws[:, ks],
            E_over_p[ks], ang_weights)
        J_ray_arr[:, ks] = J_ray_k
        H_ray_arr[:, ks] = H_ray_k
        tau_avg[:, ks]   = tau_k
        K_new[:, ks]     = K_ray_k
        J[:, ks]         = J_ray_k     # transfer-processed seed
        f_Edd_arr[:, ks]  = f_Edd_k
        f_flux_arr[:, ks] = f_flux_k

    H_new = H_ray_arr.copy()          # seed H consistent with the swept J

    # F of the current J: consumed by the damping step at the start of the next pass and
    # recomputed after every moment solve.
    if use_kappa_star:
        F_next, Fp_next = _F_factors(J)
    else:
        F_next = F_new.copy()
        Fp_next = None if Fp_new is None else Fp_new.copy()
    L_old = compute_luminosity(r, H_new, p, E, g_s)

    for it in range(n_iter):
        # ---- step 1: closures from current J, with F damping ----------------
        # F_new = F[J] of the CURRENT J, computed after the previous moment solve
        # (or after the warm start). Frozen bins keep their column unchanged.
        F_new = F_next

        F_fac = (1.0 - alpha) * F_fac + alpha * F_new      # damped
        if Fp_fac is not None:                             # F_prod damped like F; production follows
            Fp_fac = (1.0 - alpha) * Fp_fac + alpha * Fp_next
            Gamma_prod = _prod_from_Fprod(Fp_fac)
        H_ray0_old = H_ray_arr[0, :].copy()                # inner BC used in this solve

        # ---- step 2: opacities and source from current (J, H, F, G) ----
        # This is the source S(J_{n-1}) that Friesen's solve_scatt_prob uses:
        # built from the promoted field of the previous pass.
        if pauli_blocking_chi:
            chi_flux = Gamma_prod + F_fac * kappa_ann + kappa_tr
        else:
            chi_flux = F_fac * kappa_ann + kappa_tr
        chi_flux = np.maximum(chi_flux, 1e-300)

        chi_ray, S_iso, S_aniso_coef = build_ray_chi_S(
            Gamma_prod, kappa_ann, phi_0, phi_1, J, H_new,
            F_fac, pauli_blocking_chi=pauli_blocking_chi)
        chi_ray = np.maximum(chi_ray, 1e-300)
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
                E_over_p=E_over_p[k],
                J_ray=J_ray_arr[:, k],
                H_ray=H_ray_arr[:, k],
                f_flux = f_flux_arr[:, k],
                i_cut = i_cut_vec,
                pauli_blocking_chi=pauli_blocking_chi)

            J_new[:, k]   = J_sol
            H_new_p[:, k] = H_sol

        # clip unphysical |H| > J (ill-conditioned tiny-chi rows)
        mask_unphys = np.abs(H_new_p) > np.abs(J_new)
        if mask_unphys.any():
            H_new_p = np.where(mask_unphys,
                               np.sign(H_new_p) * np.abs(J_new), H_new_p)

        # ---- rebuild source from the NEW field (Friesen calc_source_fn) ----
        # So the closure sweep reflects the just-computed J. F_fac is
        # reused (they lag one pass by the damping design); only the explicit
        # J/H-dependent source terms follow the newest moments.
        chi_ray_new, S_iso_new, S_aniso_new = build_ray_chi_S(
            Gamma_prod, kappa_ann, phi_0, phi_1, J_new, H_new_p,
            F_fac, pauli_blocking_chi=pauli_blocking_chi)
        chi_ray_new = np.maximum(chi_ray_new, 1e-300)

        # ---- LOOP 2 (Friesen solve_rte + calc_2nd_moment_k + calc_vefs) ----
        # Ray-sweep with the NEW source -> the closure for the NEXT pass.
        # The ray solve does ONE job: produce the closure (f_Edd) and the
        # boundary/regime data (J_ray, H_ray, tau). It never feeds J.
        ks = np.where(~converged_bin)[0]      # all unconverged bins in one sweep
        if ks.size:
            J_ray_k, H_ray_k, K_ray_k, tau_k, f_Edd_k, f_flux_k = vef_ray_sweep(
                r, chi_ray_new[:, ks], S_iso_new[:, ks], S_aniso_new[:, ks],
                E_over_p[ks], ang_weights)

            if w_fEdd < 1.0:
                f_Edd_k = (1.0 - w_fEdd) * f_Edd_old[:, ks] + w_fEdd * f_Edd_k

            f_Edd_arr[:, ks] = f_Edd_k        # closure for the NEXT pass
            f_flux_arr[:, ks] = f_flux_k
            J_ray_arr[:, ks] = J_ray_k
            H_ray_arr[:, ks] = H_ray_k
            tau_avg[:, ks]   = tau_k
            K_new_p[:, ks]   = K_ray_k


        # ---- convergence: per-bin, BOTH ratios, plain RMS over r ----
        # f_Edd and F are both closure ratios (functions of J); converge when
        # both have stopped changing. G is slaved to F (compute_G_from_F), so
        # gating on F covers G. Only un-frozen bins are (re)tested.
        #
        # tested quantities are the moment-solve inputs (f_Edd, F, f_flux at
        # i_cut, H_ray(r0)), each as (value from this pass's J) - (value the solve
        # used). F uses the fixed-point residual F[J_new] - F_fac, so a small alpha
        # cannot fake convergence.

        # per-iteration support: a column whose moment-solver field underflowed
        # is unconverable (K/J and N_J/N_eq are noise). Relative floor, matching
        # the chi_floor = max(chi)*1e-20 convention used in the moment solver.

        J_floor   = max(np.max(np.abs(J_new)) * 1e-20, 1e-300)
        supported = np.max(np.abs(J_new), axis=0) > J_floor

        # F of the J just solved. Residual against F_fac, the factor that
        # produced it (same pass, no lag); reused as F_new by the next pass.
        if use_kappa_star:
            F_next, Fp_next = _F_factors(J_new)
        else:
            F_next = F_new

        active_start = ~converged_bin            # bins solved in this pass

        for k in range(N_p):
            if converged_bin[k]: # or empty_bin[k]:
                continue
            if not supported[k]:
                converged_bin[k] = True      # remove from gate
                empty_bin[k]     = True       # but tag — not a real convergence
                continue
            # every residual is (new sweep / new F) minus what this solve used,
            # restricted to the radii where it enters the solve (r <= r_cut)
            d_fEdd = f_Edd_arr[rin, k] - f_Edd_old[rin, k]
            err_fEdd_bin[k] = float(np.sqrt(np.mean(d_fEdd**2)))

            err_f_flux_bin[k] = float(abs(f_flux_arr[i_cut_vec, k]
                                          - f_flux_old[i_cut_vec, k]))

            Hscale = max(float(np.max(np.abs(H_ray_arr[rin, k]))), 1e-300)
            err_Hray0_bin[k] = float(abs(H_ray_arr[0, k] - H_ray0_old[k])) / Hscale

            rel_F = (F_next[rin, k] - F_fac[rin, k]) / (np.abs(F_fac[rin, k]) + 1e-300)
            err_Frel_bin[k] = float(np.sqrt(np.mean(rel_F**2)))       # reported only
            # F residual measured by what the solve sees -- the change it makes
            # in kappa_abs = Gamma_prod + F kappa_ann (zeroth moment) and in chi_flux
            # (first moment), relative to each; cells where annihilation is
            # negligible no longer hold the bin (or the damping) back.
            dK = np.abs(F_next[rin, k] - F_fac[rin, k]) * kappa_ann[rin, k]
            with np.errstate(divide='ignore', invalid='ignore'):
                r_abs = dK / np.maximum(Gamma_prod[rin, k] + F_fac[rin, k] * kappa_ann[rin, k], 1e-300)
                r_flx = dK / np.maximum(chi_flux[rin, k], 1e-300)
            rw = np.nan_to_num(np.maximum(r_abs, r_flx), nan=0.0, posinf=0.0, neginf=0.0)
            err_F_bin[k] = float(np.sqrt(np.mean(rw**2)))

            Hprev = max(float(np.max(np.abs(H_new[rin, k]))), 1e-300)
            err_H_bin[k] = float(np.sqrt(np.mean((H_new_p[rin, k] - H_new[rin, k])**2))) / Hprev

            ok = (err_fEdd_bin[k] < tol_ratio and err_F_bin[k] < tol_ratio
                  and err_f_flux_bin[k] < tol_ratio and err_Hray0_bin[k] < tol_ratio
                  and (tol_H is None or err_H_bin[k] < tol_H))
            if it > 0 and ok:
                converged_bin[k] = True

        # damping input, like for like -- the bins solved in this pass, their
        # F residual now vs their own F residual in the previous pass
        cmp = active_start & np.isfinite(err_F_bin) & np.isfinite(err_F_bin_prev)
        err_F_now  = float(np.max(err_F_bin[cmp]))      if cmp.any() else 0.0
        err_F_then = float(np.max(err_F_bin_prev[cmp])) if cmp.any() else 0.0
        err_F_bin_prev = err_F_bin.copy()

        # promote  (tau_avg, J_ray_arr, H_ray_arr already updated in LOOP 2)
        J       = J_new
        H_new   = H_new_p
        K_new   = K_new_p

        L_new   = compute_luminosity(r, H_new, p, E, g_s)
        floor_L  = max(abs(L_old[r_NS_idx]), 1e-300)
        err_L_NS = abs(L_new[r_NS_idx] - L_old[r_NS_idx]) / floor_L

        L_old    = L_new

        # worst-bin diagnostics over the still-active bins
        active = ~converged_bin
        err_fEdd = float(np.max(err_fEdd_bin[active])) if active.any() else 0.0
        err_f_flux = float(np.max(err_f_flux_bin[active])) if active.any() else 0.0
        err_F    = float(np.max(err_F_bin[active]))    if active.any() else 0.0
        err_Hray0 = float(np.max(err_Hray0_bin[active])) if active.any() else 0.0
        err_H    = float(np.max(err_H_bin[active]))    if active.any() else 0.0
        err_Frel = float(np.max(err_Frel_bin[active])) if active.any() else 0.0

        unconv_bins = np.where(~converged_bin)[0]
        n_done   = int(converged_bin.sum())

        # adaptive damping on F: halve alpha if the F residual rose (oscillation),
        # else relax it; compared over the same bins (see err_F_now/then).
        if it > 0 and cmp.any() and err_F_now > err_F_then:
            alpha = max(alpha * 0.5, 0.02)
        else:
            alpha = min(alpha * 1.2, 1.0)

        if verbose:
            print(f"  iter {it+1:3d} | bins {n_done:3d}/{N_p} conv | "
                  f"max err_fEdd={err_fEdd:.2e},  max err_F(opacity)={err_F:.2e} [rel F {err_Frel:.2e}], max err_f_flux={err_f_flux:.2e}, "
                  f"max err_Hray0={err_Hray0:.2e}, max err_H={err_H:.2e} | "
                  f"err_L_NS={err_L_NS:.2e}  alpha={alpha:.3f} | "
                  f"L(R_NS)={L_new[r_NS_idx]:.4e} | "
                  f"unconv={unconv_bins} | ")
            if len(unconv_bins) > 0:
                F_unc = F_fac[:, unconv_bins]
                print('  min and max F unconverged: ', np.min(F_unc), np.max(F_unc))
                if Fp_fac is not None:
                    Fp_unc = Fp_fac[:, unconv_bins]
                    print('  min and max F_prod unconverged: ', np.min(Fp_unc), np.max(Fp_unc))

        if converged_bin.all():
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

    # =====================================================================
    # DIAGNOSTICS (reported only; the stored solution is not modified)
    # (1) verification pass: one more application of the full map, UNDAMPED
    #     (F = F[J]) and with EVERY non-dead bin re-solved, frozen ones included,
    #     from the final closure. If the state is a fixed point, H and L don't move.
    # (2) R_tail: fraction of the F numerator coming from E4 above the J grid,
    #     where J is held flat at its last value.
    # =====================================================================
    F_v = F_next                                   # F of the final J
    if Fp_fac is not None:                         # undamped F_prod of the final J, as F_v
        Gamma_prod = _prod_from_Fprod(Fp_next)
    if pauli_blocking_chi:
        chi_flux_v = Gamma_prod + F_v * kappa_ann + kappa_tr
    else:
        chi_flux_v = F_v * kappa_ann + kappa_tr
    chi_flux_v = np.maximum(chi_flux_v, 1e-300)
    J_v = J.copy()
    H_v = H_new.copy()
    for k in range(N_p):
        if dead_bin[k] or empty_bin[k]:
            continue
        J_v[:, k], H_v[:, k] = solve_moment_equations(
            r, f_Edd_arr[:, k], chi_ray[:, k], chi_flux_v[:, k],
            tau_avg=tau_avg[:, k],
            Gamma_prod=Gamma_prod[:, k], kappa_ann=kappa_ann[:, k],
            kappa_sc=kappa_sc[:, k], F_fac=F_v[:, k],
            E_over_p=E_over_p[k], J_ray=J_ray_arr[:, k], H_ray=H_ray_arr[:, k],
            f_flux=f_flux_arr[:, k], i_cut=i_cut_vec,
            pauli_blocking_chi=pauli_blocking_chi)
    H_v = np.where(np.abs(H_v) > np.abs(J_v), np.sign(H_v) * np.abs(J_v), H_v)
    L_v = compute_luminosity(r, H_v, p, E, g_s)
    verify_dH_bin = np.zeros(N_p)
    for k in range(N_p):
        if dead_bin[k] or empty_bin[k]:
            continue
        Hs = max(float(np.max(np.abs(H_new[rin, k]))), 1e-300)
        verify_dH_bin[k] = float(np.sqrt(np.mean((H_v[rin, k] - H_new[rin, k])**2))) / Hs
    verify_dH = float(np.max(verify_dH_bin)) if N_p else 0.0
    with np.errstate(divide='ignore', invalid='ignore'):
        dL = np.abs(L_v[rin] - L_new[rin]) / np.maximum(np.abs(L_new[rin]), 1e-300)
    verify_dL = float(np.max(dL)) if dL.size else 0.0

    if use_kappa_star:
        _, R_tail = compute_F_factors(
            J, p, mass, mphi, T_grid, g=g, n_E4=n_E4, return_tail=True)
    else:
        R_tail = np.zeros((N_r, N_p))
    if verbose:
        print(f"  [verify] one undamped all-bin pass: max dH/H (r<=r_cut) = {verify_dH:.2e} "
              f"(bin {int(np.argmax(verify_dH_bin))}), max dL/L (r<=r_cut) = {verify_dL:.2e}, "
              f"dL/L at r_NS = {dL[r_NS_idx] if r_NS_idx <= i_cut_vec else np.nan:.2e}")
        print(f"  [R_tail] max over r<=r_cut = {float(np.max(R_tail[rin])):.2e}, "
              f"max at r_NS = {float(np.max(R_tail[r_NS_idx])):.2e} "
              f"(bin {int(np.argmax(R_tail[r_NS_idx]))})")

    f_Edd = f_Edd_arr.copy()
    f_flux = f_flux_arr.copy()

    H_diffusion, regime = compute_diffusion_H(
        r, chi_flux, tau_avg, kappa_tr, J, H_new, T_grid, p, E,
        i_cut=(i_cut_vec if r_cut is not None else None))
    L_diffusion = compute_luminosity(r, H_diffusion, p, E, g_s)

    result = {
        'J': J, 'H': H_new, 'H_diffusion': H_diffusion, 'K': K_new,
        'f_Edd': f_Edd, 'f_flux': f_flux, 'L': L_new, 'L_diffusion': L_diffusion, 'regime': regime,
        'n_diff_bins': np.sum(regime > 0),
        'F': F_fac, 'f_eq': f_eq, 'tau_avg': tau_avg,
        'F_prod': Fp_fac,                    # None without the unblocked production rate
        'chi_ray': chi_ray,
        'err_conv': err_fEdd,
        'err_F': err_F, 'err_L_NS': err_L_NS,
        'n_iter_outer': it + 1,
        'unconv_bins': unconv_bins,
        'err_fEdd_bin': err_fEdd_bin, 'err_F_bin': err_F_bin,
        'converged_bin': converged_bin,
        'converged': converged,
        'err_f_flux_bin': err_f_flux_bin, 'err_Hray0_bin': err_Hray0_bin,
        'err_H_bin': err_H_bin, 'err_Frel_bin': err_Frel_bin, 'i_cut': i_cut_vec,
        'verify_dH': verify_dH, 'verify_dL': verify_dL,
        'verify_dH_bin': verify_dH_bin, 'R_tail': R_tail,
    }

    if compute_spheres:
        if pauli_blocking_chi:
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
                  coupling_power_m,
                  g_s=2.0,
                  n_iter=20,
                  tol_vef=1e-6,
                  w_fEdd=1.0,
                  use_kappa_star=True, n_E4=20,
                  pauli_blocking_chi=True,
                  r_NS_idx=None,
                  r_cut=None,
                  compute_spheres=False,
                  n_core=10,
                  verbose=True,
                  tol_H=None,
                  save_dir=None, save_tag=None, resume=False,
                  Gamma_prod_noblock_0=None):
    """
    Full VEF solve (solve_transport) at each coupling of coupling_grid.

    Every coupling starts from the same LTE seed, so couplings are independent. If save_dir is
    given, each coupling's result dict is saved as soon as it is solved, to
        <save_dir>/results_<save_tag>_ig<NN>_g<g>.npy   (np.load(f, allow_pickle=True).item())
    and with resume=True an existing per-coupling file is loaded instead of re-solved.

    Returns the list of result dicts (one per coupling, each carrying 'g' and 'ig').
    """
    results = []
    L_max_NS, L_prev_NS, g_prev = 0.0, None, None
    for ig, g in enumerate(coupling_grid):
        if verbose:
            print(f"\nCoupling g = {g:.3e}")
        f_g = (os.path.join(save_dir, f"results_{save_tag}_ig{ig:02d}_g{g:.4e}.npy")
               if save_dir is not None else None)
        if resume and f_g is not None and os.path.exists(f_g):
            res = np.load(f_g, allow_pickle=True).item()
            print(f"  loaded saved result for g={g:.3e} from {f_g}")
        else:
            res = solve_transport(
                r, p, mass, mphi,
                Gamma_prod_0, kappa_ann_0, kappa_sc_0, kappa_tr_0,
                T_grid, g, ig, g0,
                coupling_power_m,
                g_s=g_s,
                n_iter=n_iter,
                tol_vef=tol_vef,
                w_fEdd=w_fEdd,
                use_kappa_star=use_kappa_star, n_E4=n_E4,
                pauli_blocking_chi=pauli_blocking_chi,
                r_NS_idx=r_NS_idx,
                r_cut=r_cut,
                compute_spheres=compute_spheres,
                n_core=n_core,
                verbose=verbose,
                tol_H=tol_H,
                Gamma_prod_noblock_0=Gamma_prod_noblock_0)
            res['g'] = float(g); res['ig'] = int(ig)
            if f_g is not None:
                np.save(f_g, res, allow_pickle=True)    # per-coupling checkpoint
        results.append(res)

        L_NS = res['L'][r_NS_idx]
        print(f'[grid] g={g:.3e} mphi={mphi:.3e} | converged={res["converged"]}  '
              f'n_iter={res["n_iter_outer"]}  err_fEdd={res["err_conv"]:.2e}  '
              f'unconv_bins={res["unconv_bins"]}  L_NS={L_NS:.3e}')

        # L(g) should fall monotonically once past half its running maximum
        L_max_NS = max(L_max_NS, L_NS)
        if (L_prev_NS is not None and L_NS < 0.5 * L_max_NS
                and L_prev_NS > 0 and L_NS > 0):
            slope = ((np.log10(L_NS) - np.log10(L_prev_NS))
                     / (np.log10(g) - np.log10(g_prev)))
            if slope > 0:
                print(f"  WARNING unexpected rising slope {slope:.2f} of L(g) at g={g:.3e}")
        L_prev_NS, g_prev = L_NS, g

        if verbose and res['n_diff_bins'] > 0:
            regime = res['regime']
            switched_r_idx, switched_p_idx = np.where(regime > 0)
            print(f"  Post-loop diffusion ({res['n_diff_bins']} bins)  "
                  f"r=[{r[switched_r_idx].min()/km2invmev:.1f}, "
                  f"{r[switched_r_idx].max()/km2invmev:.1f}] km  "
                  f"p=[{p[switched_p_idx].min():.1f}, {p[switched_p_idx].max():.1f}] MeV  "
                  f"regime1(therm)={np.sum(regime==1)}  "
                  f"regime3(scat)={np.sum(regime==3)}")
    return results


def coupling_scan_reference_sweep(r, p, mass, mphi,
                                  Gamma_prod_0, kappa_ann_0, kappa_sc_0, kappa_tr_0,
                                  T_grid, coupling_grid, g0,
                                  coupling_power_m,
                                  g_s=2.0,
                                  pauli_blocking_chi=True,
                                  n_core=10,
                                  ref_cases=None,
                                  **_unused):
    """
    Reference sweeps: one ray sweep per coupling with fixed closures (F = 1, H = 0, so the
    anisotropic source vanishes), giving L(r) for each reference case:

      'ann'        : production + annihilation (F = 1), scattering off: the local-equilibrium
                     (detailed-balance) trapping reference.
      'scatloss'   : as 'ann', plus the isoenergetic TOTAL scattering opacity as a pure loss
                     (J = 0 kills the in-scattering source: C_scat = -phi_0 f).
      'scatloss_tr': as 'scatloss' with the isoenergetic TRANSPORT opacity as the loss rate.
      'scatabs'    : as 'scatloss' with the non-isoenergetic scatter-as-absorption opacity
                     (the caller feeds that rate as kappa_sc_0).

    Gamma_prod_0 [N_g, N_r, N_p]; kappa_ann_0 [N_g, N_r, N_p] or None (detailed balance);
    kappa_sc_0, kappa_tr_0 [N_r, N_p] at g0, scaled by (g/g0)^coupling_power_m.
    Extra solver keywords (n_iter, tol_vef, ...) are accepted and ignored.
    Returns {case: L [N_g, N_r]}.
    """
    N_r, N_g, N_p = len(r), len(coupling_grid), len(p)
    cases_to_run = tuple(ref_cases) if ref_cases is not None else REFERENCE_CASES
    _unknown = [c for c in cases_to_run if c not in ('ann', 'scatloss', 'scatloss_tr', 'scatabs')]
    if _unknown:
        raise ValueError(f"Unknown reference case(s): {_unknown}. "
                         f"Valid: 'ann', 'scatloss', 'scatloss_tr', 'scatabs'.")
    out = {c: np.zeros((N_g, N_r)) for c in cases_to_run}

    E_loc    = np.sqrt(p**2 + mass**2)
    E_over_p = E_loc / p
    f_eq_loc = safe_feq(E_loc, T_grid)
    ang_weights_ref = build_angular_weights(
        r, b_core=(r[0] * np.arange(n_core) / n_core if n_core > 0 else None))
    zero  = np.zeros((N_r, N_p))
    ones  = np.ones((N_r, N_p))

    for ig, g in enumerate(coupling_grid):
        gm           = (g / g0) ** coupling_power_m
        kappa_sc_g   = gm * kappa_sc_0
        kappa_tr_g   = gm * kappa_tr_0
        Gamma_prod_g = Gamma_prod_0[ig]
        if kappa_ann_0 is None:
            kappa_ann_g = (Gamma_prod_g * (1.0/np.maximum(f_eq_loc, 1e-300) - 1.0)
                           if pauli_blocking_chi
                           else Gamma_prod_g / np.maximum(f_eq_loc, 1e-300))
        else:
            kappa_ann_g = kappa_ann_0[ig]

        # case: (J_ref, phi_0); F = 1, phi_1 = 0 and H = 0 for every case. Only J_ref and phi_0
        # affect the sweep: J_ref enters only as phi_0 J in S_iso.
        case_defs = {
            'ann':         (f_eq_loc, zero),
            'scatloss':    (zero,     kappa_sc_g),
            'scatloss_tr': (zero,     kappa_tr_g),
            'scatabs':     (zero,     kappa_sc_g),
        }
        for name in cases_to_run:
            J_ref, phi_0_use = case_defs[name]
            chi_ray_F, S_iso_F, S_aniso_F = build_ray_chi_S(
                Gamma_prod_g, kappa_ann_g, phi_0_use, zero, J_ref, zero, ones,
                pauli_blocking_chi=pauli_blocking_chi)
            _, H_F, _, _, _, _ = vef_ray_sweep(
                r, chi_ray_F, S_iso_F, S_aniso_F, E_over_p, ang_weights_ref)
            out[name][ig] = compute_luminosity(r, H_F, p, E_loc, g_s)
    return out
