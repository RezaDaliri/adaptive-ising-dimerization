"""Exact analytical formulas for adaptive Ising dimerization, motifs, and bistability.

Covers:
- Isolated-dimer equilibrium y*(mu) and saddle-node mu_SN.
- Universal matching thresholds mu_mm and mu_bridge.
- Dimer-triangle wedge W_tri, unique threshold (x_tri, mu_tri), invasion
  threshold x_inv (for gamma*T^2 > 1), and thermal scaling limits (Theorem 3).
- Padovan constants (rho_P, C_P, u_Padovan), matching subshift SFT matrix M_Sigma,
  topological entropy, Parry measure u_Parry (Proposition 4), and Flory RSA e^{-2}.
- Infinite-chain uniform equilibrium, Peierls threshold (w_P, mu_P), period-2
  continuation mu_2(w_2), pitchfork C_PF, and exact determinant identity (Theorem 4).
- Exact kappa = 0 closure: Hermite-Hadamard derivative checks (Proposition 5),
  pair energy E(q, b), Maxwell point mu_M, and two-phase coexistence bound (Theorem 6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from .ising import sech2


def _find_plastic_constant() -> float:
    return float(brentq(lambda z: z**3 - z - 1.0, 1.0, 2.0, xtol=1e-15, rtol=1e-15))


RHO_PADOVAN: float = _find_plastic_constant()
C_PADOVAN: float = (RHO_PADOVAN**2 + RHO_PADOVAN + 1.0) / (2.0 * RHO_PADOVAN + 3.0)
U_PADOVAN: float = 1.0 / (2.0 * RHO_PADOVAN + 3.0)
U_FLORY: float = math.exp(-2.0)

# Matching subshift SFT on two-block states (00, 01, 10) [Proposition 4]
SFT_MATRIX: np.ndarray = np.array(
    [[0, 1, 0], [0, 0, 1], [1, 1, 0]],
    dtype=np.int64,
)
H_TOP_SUBSHIFT: float = math.log(RHO_PADOVAN)
PARRY_RIGHT: np.ndarray = np.array([1.0, RHO_PADOVAN, RHO_PADOVAN**2], dtype=np.float64)
PARRY_LEFT: np.ndarray = np.array([1.0, RHO_PADOVAN**2, RHO_PADOVAN], dtype=np.float64)
PARRY_PI: np.ndarray = (PARRY_LEFT * PARRY_RIGHT) / float(np.dot(PARRY_LEFT, PARRY_RIGHT))
U_PARRY: float = float(PARRY_PI[0])


def padovan_counts(n_max: int) -> list[int]:
    """Return [a_0, a_1, ..., a_{n_max}] with a_0=a_1=a_2=1, a_n=a_{n-2}+a_{n-3}."""
    if n_max < 0:
        raise ValueError(f"n_max must be >= 0, got {n_max}.")
    base = [1, 1, 1]
    if n_max < 3:
        return base[: n_max + 1]
    a = base[:]
    for n in range(3, n_max + 1):
        a.append(a[n - 2] + a[n - 3])
    return a


def params_effective(gamma: float, kappa: float, alpha_self: float) -> tuple[float, float, float]:
    """Return (c, A_mm, A_br)."""
    if gamma <= 0.0:
        raise ValueError(f"gamma must be > 0, got {gamma}.")
    if not (0.0 <= kappa <= 1.0):
        raise ValueError(f"kappa must lie in [0, 1], got {kappa}.")
    if alpha_self < 0.0:
        raise ValueError(f"alpha_self must be >= 0, got {alpha_self}.")
    c = gamma * kappa + alpha_self
    return c, c - 0.5 * gamma, c - gamma


def dimer_f(y: float, mu: float, c: float, beta: float = 1.0) -> float:
    """Isolated-dimer growth rate f_dimer(y) = tanh(beta y) + mu - c y^2."""
    return math.tanh(beta * y) + mu - c * y * y


def dimer_saddle_node(c: float, beta: float = 1.0) -> tuple[float, float]:
    """Return (y_SN, mu_SN < 0) for the isolated-dimer saddle-node bifurcation."""
    if c <= 0.0 or beta <= 0.0:
        raise ValueError("c and beta must be strictly positive.")
    y_hi = 0.5 * beta / c + 1.0
    y_sn = float(
        brentq(
            lambda y: beta * float(sech2(beta * y)) - 2.0 * c * y,
            0.0,
            y_hi,
            xtol=1e-15,
            rtol=1e-14,
        )
    )
    mu_sn = c * y_sn * y_sn - math.tanh(beta * y_sn)
    return y_sn, mu_sn


def y_star(mu: float, c: float, beta: float = 1.0) -> float:
    """Unique positive (upper-branch) root of tanh(beta y) + mu - c y^2 = 0."""
    if c <= 0.0 or beta <= 0.0:
        raise ValueError("c and beta must be strictly positive.")
    if mu >= 0.0:
        y_hi = max(1.0, math.sqrt((1.0 + mu) / c) + 1.0)
        if mu > 0.0:
            y_lo = 0.0
        else:
            y_lo = min(1.0 / beta, 0.5 * beta / c, 0.5 * y_hi)
            while dimer_f(y_lo, 0.0, c, beta) <= 0.0:
                y_lo *= 0.5
        return float(brentq(lambda y: dimer_f(y, mu, c, beta), y_lo, y_hi, xtol=1e-15, rtol=1e-14))

    y_sn, mu_sn = dimer_saddle_node(c, beta)
    if mu < mu_sn - 1e-15:
        raise ValueError(f"mu={mu} lies below dimer saddle-node mu_SN={mu_sn}.")
    if mu <= mu_sn or dimer_f(y_sn, mu, c, beta) <= 0.0:
        return y_sn
    y_hi = max(y_sn + 1.0, math.sqrt(1.0 / c) + 1.0)
    return float(brentq(lambda y: dimer_f(y, mu, c, beta), y_sn, y_hi, xtol=1e-15, rtol=1e-14))


def phi_profile(y: float, beta: float = 1.0) -> float:
    """Strictly decreasing saturation profile Phi(y) = tanh(beta y) / y^2."""
    return math.tanh(beta * y) / (y * y)


def _solve_phi_eq(target_A: float, beta: float) -> float:
    if target_A <= 0.0:
        return math.inf
    y_lo = min(1.0, 0.5 * beta / target_A)
    while phi_profile(y_lo, beta) <= target_A:
        y_lo *= 0.5
    y_hi = max(1.0, math.sqrt(1.0 / target_A) + 1.0)
    return float(brentq(lambda y: phi_profile(y, beta) - target_A, y_lo, y_hi, xtol=1e-15, rtol=1e-14))


def mu_mm(beta: float = 1.0, gamma: float = 1.0, kappa: float = 0.8, alpha_self: float = 1.2) -> float:
    """Graph-independent nonperfect maximal-matching stability threshold mu_mm."""
    _, A_mm, _ = params_effective(gamma, kappa, alpha_self)
    if A_mm <= 0.0:
        return math.inf
    y = _solve_phi_eq(A_mm, beta)
    return 0.5 * gamma * y * y


def mu_bridge(beta: float = 1.0, gamma: float = 1.0, kappa: float = 0.8, alpha_self: float = 1.2) -> float:
    """Graph-independent dimer-bridge (perfect-matching) stability threshold mu_bridge."""
    _, _, A_br = params_effective(gamma, kappa, alpha_self)
    if A_br <= 0.0:
        return math.inf
    y = _solve_phi_eq(A_br, beta)
    return gamma * y * y


def invasion_gap_lambda0(
    mu: float,
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.8,
    alpha_self: float = 1.2,
) -> float:
    """Return lambda_0 = (gamma/2) * y*(mu)^2 - mu (strictly positive on [0, mu_mm))."""
    c, _, _ = params_effective(gamma, kappa, alpha_self)
    ys = y_star(mu, c, beta)
    return 0.5 * gamma * ys * ys - mu


# ---------------------------------------------------------------------------
# Dimer-triangle wedge W_tri and unique threshold mu_tri (Theorem 3)
# ---------------------------------------------------------------------------

def in_triangle_wedge(kappa: float, a_ratio: float, tol: float = 1e-12) -> bool:
    """True iff (kappa, a_ratio = alpha_self/gamma) belongs to W_tri."""
    if not (tol < kappa < (1.0 / 3.0) - tol):
        return False
    upper = min(0.5 * (1.0 - 2.0 * kappa), 1.0 - 3.0 * kappa)
    return (2.0 * a_ratio + 3.0 * kappa > 1.0 + tol) and (a_ratio <= upper + tol)


def triangle_C(x: float) -> float:
    """Symmetric C_3 alignment C_tri(x) = (1 - e^{-4x}) / (1 + 3 e^{-4x}), x >= 0."""
    if x < 0.0:
        raise ValueError(f"x must be >= 0, got {x}.")
    if x >= 175.0:
        return 1.0
    e4 = math.exp(-4.0 * x)
    return -math.expm1(-4.0 * x) / (1.0 + 3.0 * e4)


def triangle_one_minus_C(x: float) -> float:
    """Cancellation-free 1 - C_tri(x) = 4 e^{-4x} / (1 + 3 e^{-4x})."""
    if x < 0.0:
        raise ValueError(f"x must be >= 0, got {x}.")
    if x >= 175.0:
        return 0.0
    e4 = math.exp(-4.0 * x)
    return 4.0 * e4 / (1.0 + 3.0 * e4)


def triangle_C_prime(x: float) -> float:
    """Derivative C_tri'(x) = (1 - C_tri)(1 + 3 C_tri)."""
    omc = triangle_one_minus_C(x)
    c_val = triangle_C(x)
    return omc * (1.0 + 3.0 * c_val)


def triangle_R(x: float, kappa: float, gamma_tilde: float) -> float:
    """Strictly decreasing profile R_{kappa, gamma_tilde}(x) [Eq. (eq:Rtri)]."""
    if x <= 0.0 or gamma_tilde <= 0.0:
        raise ValueError("x and gamma_tilde must be > 0.")
    omc = triangle_one_minus_C(x)
    return omc * (1.0 + gamma_tilde * kappa * x * (x + 1.0)) / (gamma_tilde * x)


def triangle_mu(x: float, kappa: float, a_ratio: float, gamma_tilde: float) -> float:
    """Symmetric triangle equilibrium bias mu_tri(x) [Eq. (eq:mutri)]."""
    c_val = triangle_C(x)
    return gamma_tilde * x * x * (1.0 + kappa + a_ratio + 2.0 * kappa * c_val) - c_val


def triangle_mu_prime(x: float, kappa: float, a_ratio: float, gamma_tilde: float) -> float:
    """Derivative d mu_tri / dx = -lambda_sym(x) / x."""
    c_val = triangle_C(x)
    cp = triangle_C_prime(x)
    return 2.0 * gamma_tilde * x * (1.0 + kappa + a_ratio + 2.0 * kappa * c_val) + (
        2.0 * gamma_tilde * kappa * x * x - 1.0
    ) * cp


def x_tri_threshold(
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.20,
    alpha_self: float = 0.25,
) -> float:
    """Unique positive dimensionless root x_tri solving R_{kappa, gamma_tilde}(x) = delta_3."""
    params_effective(gamma, kappa, alpha_self)
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}.")
    a_ratio = alpha_self / gamma
    delta3 = 2.0 * a_ratio + 3.0 * kappa - 1.0
    if delta3 <= 0.0:
        return math.inf
    g_t = gamma / (beta * beta)
    x_lo = 1.0
    while triangle_R(x_lo, kappa, g_t) <= delta3:
        x_lo *= 0.5
    x_hi = 2.0
    while triangle_R(x_hi, kappa, g_t) >= delta3:
        x_hi *= 2.0
    return float(
        brentq(lambda x: triangle_R(x, kappa, g_t) - delta3, x_lo, x_hi, xtol=1e-15, rtol=1e-14)
    )


def mu_tri(
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.20,
    alpha_self: float = 0.25,
) -> float:
    """Exact triangle asymmetric-stability threshold mu_tri(T) = mu_triangle(x_tri)."""
    x_t = x_tri_threshold(beta, gamma, kappa, alpha_self)
    if math.isinf(x_t):
        return math.inf
    a_ratio = alpha_self / gamma
    g_t = gamma / (beta * beta)
    return triangle_mu(x_t, kappa, a_ratio, g_t)


def x_tri_star(
    mu: float,
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.20,
    alpha_self: float = 0.25,
) -> float:
    """Unique symmetric-triangle dimensionless root x_tri*(mu) >= x_tri for mu >= mu_tri(T)."""
    x_t = x_tri_threshold(beta, gamma, kappa, alpha_self)
    if math.isinf(x_t):
        raise ValueError("2*alpha_self + 3*gamma*kappa <= gamma: no stable triangle branch.")
    a_ratio = alpha_self / gamma
    g_t = gamma / (beta * beta)
    m_t = triangle_mu(x_t, kappa, a_ratio, g_t)
    if mu < m_t - 1e-14:
        raise ValueError(f"mu={mu} lies below mu_tri={m_t}.")
    if mu <= m_t:
        return x_t
    x_hi = max(x_t + 1.0, math.sqrt((max(mu, 0.0) + 1.0) / g_t) + 1.0)
    while triangle_mu(x_hi, kappa, a_ratio, g_t) <= mu:
        x_hi *= 2.0
    return float(
        brentq(lambda x: triangle_mu(x, kappa, a_ratio, g_t) - mu, x_t, x_hi, xtol=1e-15, rtol=1e-14)
    )


def triangle_eigs(
    x: float,
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.20,
    alpha_self: float = 0.25,
) -> dict[str, float]:
    """Exact eigenvalues of symmetric C_3 (dimensionless weight x = beta * W) and C_3-free edge."""
    params_effective(gamma, kappa, alpha_self)
    a_ratio = alpha_self / gamma
    g_t = gamma / (beta * beta)
    delta3 = 2.0 * a_ratio + 3.0 * kappa - 1.0
    c_val = triangle_C(x)
    mu_val = triangle_mu(x, kappa, a_ratio, g_t)
    lam_sym = -x * triangle_mu_prime(x, kappa, a_ratio, g_t)
    lam_asym = g_t * x * x * (triangle_R(x, kappa, g_t) - delta3)
    lam_f_free = mu_val - g_t * x * x * (1.0 + c_val)
    return {
        "x": float(x),
        "mu": float(mu_val),
        "C_tri": float(c_val),
        "lambda_sym": float(lam_sym),
        "lambda_asym": float(lam_asym),
        "lambda_f_free": float(lam_f_free),
    }


def x_tri_invasion(
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.20,
    alpha_self: float = 0.25,
) -> float:
    """Largest root x_inv >= x_tri of C_3-free eigenvalue lambda_f(x) = 0 (or x_tri if always < 0)."""
    x_t = x_tri_threshold(beta, gamma, kappa, alpha_self)
    a_ratio = alpha_self / gamma
    if a_ratio + 3.0 * kappa > 1.0 + 1e-12:
        return math.inf
    g_t = gamma / (beta * beta)
    if g_t <= 1.0:
        return x_t

    def lam_f(x: float) -> float:
        c_val = triangle_C(x)
        return g_t * x * x * (a_ratio + kappa + (2.0 * kappa - 1.0) * c_val) - c_val

    x_hi = max(x_t + 2.0, 2.0)
    while lam_f(x_hi) >= 0.0 or (4.0 * g_t * x_hi * x_hi * math.exp(-4.0 * x_hi) >= 0.5):
        x_hi *= 1.5
        if x_hi > 100.0:
            break
    grid = np.linspace(x_t, x_hi, 4000)
    vals = np.array([lam_f(float(xv)) for xv in grid])
    pos = np.nonzero(vals >= 0.0)[0]
    if pos.size == 0:
        return x_t
    idx = int(pos[-1])
    if idx + 1 >= len(grid):
        return float(grid[-1])
    return float(brentq(lam_f, float(grid[idx]), float(grid[idx + 1]), xtol=1e-15, rtol=1e-14))


def triangle_x_inf(kappa: float, a_ratio: float) -> float:
    """High-T limit x_inf > 0 solving (1 - C_tri(x)) * kappa * (x + 1) = delta_3 when c < gamma/2."""
    delta3 = 2.0 * a_ratio + 3.0 * kappa - 1.0
    if not (0.0 < delta3 < kappa):
        raise ValueError("Require 0 < delta_3 < kappa (i.e., c < gamma/2 inside W_tri).")

    def r_inf(x: float) -> float:
        return triangle_one_minus_C(x) * kappa * (x + 1.0) - delta3

    x_lo = 1.0
    while r_inf(x_lo) <= 0.0:
        x_lo *= 0.5
    x_hi = 1.0
    while r_inf(x_hi) >= 0.0:
        x_hi *= 2.0
    return float(brentq(r_inf, x_lo, x_hi, xtol=1e-15, rtol=1e-14))


# ---------------------------------------------------------------------------
# Infinite chain P_inf: Peierls, period-2 branch, and kappa = 0 Maxwell point
# ---------------------------------------------------------------------------

def f_peierls(w: float, A_tilde: float) -> float:
    """Dimensionless auxiliary function f(w) = tanh(w) - A_tilde * w^2."""
    return math.tanh(w) - A_tilde * w * w


def w_peierls_dimless(beta: float = 1.0, gamma: float = 1.0, kappa: float = 0.8, alpha_self: float = 1.2) -> float:
    """Dimensionless Peierls weight w_P = beta * W_P solving sech^2(w) = 2 (A_br/beta^2) w."""
    _, _, A_br = params_effective(gamma, kappa, alpha_self)
    if A_br <= 0.0:
        return math.inf
    A_t = A_br / (beta * beta)
    w_hi = 0.5 / A_t + 0.2
    return float(
        brentq(lambda w: float(sech2(w)) - 2.0 * A_t * w, 0.0, w_hi, xtol=1e-15, rtol=1e-14)
    )


def mu_peierls(beta: float = 1.0, gamma: float = 1.0, kappa: float = 0.8, alpha_self: float = 1.2) -> float:
    """Exact infinite-chain Peierls threshold mu_P (invariant under thermal rescaling)."""
    c, _, A_br = params_effective(gamma, kappa, alpha_self)
    if A_br <= 0.0:
        return math.inf
    w_p = w_peierls_dimless(beta, gamma, kappa, alpha_self)
    g_t = gamma / (beta * beta)
    c_t = c / (beta * beta)
    p = w_p * math.tanh(w_p)
    return (c_t + g_t) * w_p * w_p + 2.0 * g_t * kappa * p * p - math.tanh(w_p)


def chain_g(w: float, mu: float, beta: float = 1.0, gamma: float = 1.0, kappa: float = 0.8, alpha_self: float = 1.2) -> float:
    """Uniform-chain relative growth rate on P_inf (w is dimensional weight W)."""
    c, _, _ = params_effective(gamma, kappa, alpha_self)
    p = w * math.tanh(beta * w)
    return math.tanh(beta * w) + mu - (c + gamma) * w * w - 2.0 * gamma * kappa * p * p


def chain_uniform_upper(
    mu: float,
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.8,
    alpha_self: float = 1.2,
) -> float:
    """Upper-branch positive uniform weight W on P_inf solving chain_g(W; mu) = 0."""
    c, _, _ = params_effective(gamma, kappa, alpha_self)
    g_t = gamma / (beta * beta)
    c_t = c / (beta * beta)

    def g_dim(w: float) -> float:
        p = w * math.tanh(w)
        return math.tanh(w) + mu - (c_t + g_t) * w * w - 2.0 * g_t * kappa * p * p

    def gp_dim(w: float) -> float:
        t = math.tanh(w)
        s2 = float(sech2(w))
        p = w * t
        r = t + w * s2
        return s2 - 2.0 * (c_t + g_t) * w - 4.0 * g_t * kappa * p * r

    w_hi = max(1.0, math.sqrt((1.0 + max(mu, 0.0)) / (c_t + g_t)) + 1.0)
    if mu >= 0.0:
        w_lo = 0.0 if mu > 0.0 else min(0.5 / (c_t + g_t), 0.5 * w_hi)
        if mu == 0.0:
            while g_dim(w_lo) <= 0.0:
                w_lo *= 0.5
        return float(brentq(g_dim, w_lo, w_hi, xtol=1e-15, rtol=1e-14)) / beta

    w_sn = float(brentq(gp_dim, 0.0, w_hi, xtol=1e-15, rtol=1e-14))
    mu_sn = -(g_dim(w_sn) - mu)
    if mu < mu_sn - 1e-15:
        raise ValueError(f"mu={mu} lies below chain saddle-node mu_SN={mu_sn}.")
    if mu <= mu_sn or g_dim(w_sn) <= 0.0:
        return w_sn / beta
    return float(brentq(g_dim, w_sn, w_hi, xtol=1e-15, rtol=1e-14)) / beta


def chain_pitchfork_coeff(
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.8,
    alpha_self: float = 1.2,
) -> float:
    """Exact pitchfork coefficient C_PF in mu_2 - mu_P = C_PF * eps^2 + O(eps^4)."""
    _, _, A_br = params_effective(gamma, kappa, alpha_self)
    if A_br <= 0.0:
        raise ValueError("C_PF is defined only for A_br > 0.")
    w_p = w_peierls_dimless(beta, gamma, kappa, alpha_self)
    g_t = gamma / (beta * beta)
    t = math.tanh(w_p)
    s2 = float(sech2(w_p))
    p = w_p * t
    r = t + w_p * s2
    rp = 2.0 * s2 * (1.0 - w_p * t)
    denom = 3.0 * (1.0 + 2.0 * w_p * t)
    bracket = (
        2.0
        + 2.0 * kappa * (p * rp - r * r)
        - 4.0 * w_p * (w_p + kappa * p * r) * (1.0 - 3.0 * t * t) / denom
    )
    return g_t * bracket + s2 * (1.0 + 2.0 * w_p * t) / (2.0 * w_p)


@dataclass(frozen=True)
class Period2Point:
    w1: float
    w2: float
    mu2: float
    w1_prime: float
    mu2_prime: float
    det_J2_0: float
    det_rhs: float
    trace_J2_0: float
    lambda_plus_0: float


def period2_point(
    w2: float,
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.8,
    alpha_self: float = 1.2,
) -> Period2Point:
    """Evaluate exact period-2 branch point on P_inf at dimensionless w2 in (0, w_P)."""
    c, _, A_br = params_effective(gamma, kappa, alpha_self)
    if A_br <= 0.0:
        raise ValueError("Period-2 branch exists only for A_br > 0.")
    g_t = gamma / (beta * beta)
    c_t = c / (beta * beta)
    A_t = A_br / (beta * beta)
    w_p = w_peierls_dimless(beta, gamma, kappa, alpha_self)
    if not (0.0 < w2 < w_p):
        raise ValueError(f"w2 must satisfy 0 < w2 < w_P={w_p}, got {w2}.")
    y_br = _solve_phi_eq(A_t, 1.0)

    fw2 = f_peierls(w2, A_t)
    w1 = float(brentq(lambda w: f_peierls(w, A_t) - fw2, w_p, y_br, xtol=1e-15, rtol=1e-14))

    t1, t2 = math.tanh(w1), math.tanh(w2)
    s1, s2 = float(sech2(w1)), float(sech2(w2))
    p1, p2 = w1 * t1, w2 * t2
    r1, r2 = t1 + w1 * s1, t2 + w2 * s2

    mu2 = g_t * (w1 * w1 + w2 * w2) + 2.0 * g_t * kappa * p1 * p2 - fw2
    fp1 = s1 - 2.0 * A_t * w1
    fp2 = s2 - 2.0 * A_t * w2
    w1_prime = fp2 / fp1
    mu2_prime = 2.0 * g_t * (w1 * w1_prime + w2) + 2.0 * g_t * kappa * (r1 * w1_prime * p2 + p1 * r2) - fp2

    a1 = w1 * (s1 - 2.0 * c_t * w1 - 2.0 * g_t * kappa * r1 * p2)
    a2 = w2 * (s2 - 2.0 * c_t * w2 - 2.0 * g_t * kappa * r2 * p1)
    b12 = -g_t * w1 * (w2 + kappa * p1 * r2)
    b21 = -g_t * w2 * (w1 + kappa * p2 * r1)

    det_val = a1 * a2 - 4.0 * b12 * b21
    det_rhs = -mu2_prime * w1 * w2 * fp1
    tr_val = a1 + a2
    disc = max(0.0, tr_val * tr_val - 4.0 * det_val)
    lam_plus = 0.5 * (tr_val + math.sqrt(disc))
    return Period2Point(
        w1=w1,
        w2=w2,
        mu2=mu2,
        w1_prime=w1_prime,
        mu2_prime=mu2_prime,
        det_J2_0=det_val,
        det_rhs=det_rhs,
        trace_J2_0=tr_val,
        lambda_plus_0=lam_plus,
    )


def period2_curve(
    n_points: int = 200,
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.8,
    alpha_self: float = 1.2,
    eps_end: float = 1e-4,
) -> list[Period2Point]:
    """Sample the global period-2 branch across w2 in (0, w_P)."""
    w_p = w_peierls_dimless(beta, gamma, kappa, alpha_self)
    grid = np.linspace(eps_end * w_p, (1.0 - eps_end) * w_p, n_points)
    return [period2_point(float(w2), beta, gamma, kappa, alpha_self) for w2 in grid]


def k0_period2_dz_derivs(
    z2: float,
    beta: float = 1.0,
    gamma: float = 1.0,
    alpha_self: float = 2.0,
) -> tuple[float, float, float, float]:
    """Exact Hermite-Hadamard quantities at kappa = 0 [Proposition 5].

    Returns (z1, dz1_dz2, dmu2_dz2, d2_minus_d1) in dimensionless beta=1 units.
    """
    if alpha_self <= gamma:
        raise ValueError("Require alpha_self > gamma at kappa = 0.")
    w2 = math.sqrt(z2)
    pt = period2_point(w2, beta=beta, gamma=gamma, kappa=0.0, alpha_self=alpha_self)
    z1 = pt.w1 * pt.w1
    g_t = gamma / (beta * beta)
    a_t = alpha_self / (beta * beta)
    A_t = a_t - g_t
    hp1 = 0.5 * float(sech2(pt.w1)) / pt.w1
    hp2 = 0.5 * float(sech2(w2)) / w2
    d2 = hp2 - A_t
    d1 = A_t - hp1
    dz1_dz2 = -d2 / d1
    dmu2_dz2 = -g_t * (d2 - d1) / d1 - d2
    return z1, dz1_dz2, dmu2_dz2, d2 - d1


def _int_w_tanh(w_upper: float) -> float:
    """Compute int_0^{w_upper} w * tanh(w) dw accurately (smooth at 0)."""
    val, _ = quad(lambda w: w * math.tanh(w), 0.0, w_upper, epsabs=1e-14, epsrel=1e-14)
    return float(val)


def k0_pair_energy(
    q: float,
    b: float,
    mu: float,
    beta: float = 1.0,
    gamma: float = 1.0,
    alpha_self: float = 2.0,
) -> float:
    """Exact kappa=0 pair energy E(q, b) [Eq. (eq:pair_energy)] in beta=1 units."""
    if q < 0.0 or b < 0.0:
        raise ValueError(f"q and b must be >= 0, got q={q}, b={b}.")
    if alpha_self <= gamma:
        raise ValueError("Require alpha_self > gamma at kappa = 0.")
    g_t = gamma / (beta * beta)
    a_t = alpha_self / (beta * beta)
    w_u = beta * chain_uniform_upper(mu, beta=beta, gamma=gamma, kappa=0.0, alpha_self=alpha_self)
    u = w_u * w_u

    def R_fn(z: float) -> float:
        wz = math.sqrt(z)
        return (
            0.5 * a_t * (z * z - u * u)
            - (mu - g_t * u) * (z - u)
            - 2.0 * (_int_w_tanh(wz) - _int_w_tanh(w_u))
        )

    return 0.5 * (R_fn(q) + R_fn(b)) + 0.5 * g_t * (q - u) * (b - u)


def maxwell_delta(
    mu: float,
    beta: float = 1.0,
    gamma: float = 1.0,
    alpha_self: float = 2.0,
) -> float:
    """Energy difference per bond Delta(mu) = e_dimer - e_unif at kappa = 0 [Theorem 6]."""
    if alpha_self <= gamma:
        raise ValueError("Require alpha_self > gamma at kappa = 0.")
    g_t = gamma / (beta * beta)
    a_t = alpha_self / (beta * beta)
    w_y = beta * y_star(mu, alpha_self, beta=beta)
    w_u = beta * chain_uniform_upper(mu, beta=beta, gamma=gamma, kappa=0.0, alpha_self=alpha_self)
    Y = w_y * w_y
    u = w_u * w_u
    return (
        0.25 * a_t * Y * Y
        - 0.5 * mu * Y
        - _int_w_tanh(w_y)
        - 0.5 * (a_t + g_t) * u * u
        + mu * u
        + 2.0 * _int_w_tanh(w_u)
    )


def mu_maxwell(
    beta: float = 1.0,
    gamma: float = 1.0,
    alpha_self: float = 2.0,
) -> float:
    """Unique Maxwell bias mu_M in (mu_P, mu_bridge) at kappa = 0 [Theorem 6(a)]."""
    if alpha_self <= gamma:
        return math.inf
    mp = mu_peierls(beta, gamma, 0.0, alpha_self)
    mb = mu_bridge(beta, gamma, 0.0, alpha_self)
    return float(
        brentq(lambda m: maxwell_delta(m, beta, gamma, alpha_self), mp, mb, xtol=1e-15, rtol=1e-14)
    )


def maxwell_coex_rhs(
    mu: float,
    beta: float = 1.0,
    gamma: float = 1.0,
    alpha_self: float = 2.0,
) -> float:
    """Return (gamma_tilde / 4) * (3*Y + u) in Theorem 6(c) (beta = 1 units)."""
    g_t = gamma / (beta * beta)
    w_y = beta * y_star(mu, alpha_self, beta=beta)
    w_u = beta * chain_uniform_upper(mu, beta=beta, gamma=gamma, kappa=0.0, alpha_self=alpha_self)
    return 0.25 * g_t * (3.0 * w_y * w_y + w_u * w_u)
