"""Exact finite-graph Boltzmann evaluators for adaptive Ising networks.

Provides:
- Exact2NSolver: vectorized 2^N evaluation for arbitrary simple graphs (N <= 16).
- ForestSolver: exact O(M) evaluation for finite forests (Proposition 2).
- exact_path: allocation-light O(M) evaluation for paths P_N (M = N - 1).
- exact_cycle: exact O(N) prefix/suffix evaluation for simple cycles C_N (N >= 3).

All functions return (C, D0, D1) of shape (M,), where:
    C[e]  = <s_i s_j>_W
    D0[e] = 0.5 * (<h_{i\\j}^2>_W + <h_{j\\i}^2>_W)
    D1[e] = 0.5 * (<h_i^2>_W + <h_j^2>_W)
evaluated under the exact full-graph zero-field Gibbs measure at inverse
temperature beta > 0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
import numpy as np

Edge = tuple[int, int]


def validate_simple_graph(n_vertices: int, edges: Sequence[Edge]) -> tuple[tuple[int, int], ...]:
    """Validate and canonicalize an undirected simple graph."""
    if n_vertices < 1:
        raise ValueError(f"n_vertices must be >= 1, got {n_vertices}")
    seen: set[tuple[int, int]] = set()
    canon: list[tuple[int, int]] = []
    for raw_i, raw_j in edges:
        i, j = int(raw_i), int(raw_j)
        if i == j:
            raise ValueError(f"Self-loop ({i}, {j}) is not allowed.")
        if not (0 <= i < n_vertices and 0 <= j < n_vertices):
            raise ValueError(f"Edge ({i}, {j}) out of bounds for N={n_vertices}.")
        e = (i, j) if i < j else (j, i)
        if e in seen:
            raise ValueError(f"Duplicate edge {e} is not allowed.")
        seen.add(e)
        canon.append(e)
    return tuple(canon)


def _validate_weights(W: np.ndarray, m_edges: int) -> np.ndarray:
    w = np.asarray(W, dtype=np.float64)
    if w.shape != (m_edges,):
        raise ValueError(f"Expected W shape ({m_edges},), got {w.shape}.")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("Weights W must be finite and nonnegative.")
    return w


def sech2(x: float | np.ndarray) -> float | np.ndarray:
    """Overflow-safe sech^2(x)."""
    arr = np.asarray(x, dtype=np.float64)
    ax = np.abs(arr)
    out = np.zeros_like(ax, dtype=np.float64)
    mask = ax < 350.0
    if np.any(mask):
        c = np.cosh(ax[mask])
        out[mask] = 1.0 / (c * c)
    return float(out) if np.ndim(x) == 0 else out


def growth_from_loads(
    W: np.ndarray,
    C: np.ndarray,
    D0: np.ndarray,
    D1: np.ndarray,
    gamma: float,
    kappa: float,
    alpha_self: float,
    mu: float,
) -> np.ndarray:
    """Relative growth rate g_e(W) = C_e - gamma * D_e^(kappa) - alpha_self * W_e^2 + mu."""
    D_kap = D0 + kappa * (D1 - D0)
    return C - gamma * D_kap - alpha_self * (W * W) + mu


def _is_forest(n_vertices: int, edges: Sequence[Edge]) -> bool:
    parent = list(range(n_vertices))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            return False
        parent[ri] = rj
    return True


class Exact2NSolver:
    """Vectorized exact 2^N Gibbs evaluator for an arbitrary simple graph (N <= 16)."""

    def __init__(self, n_vertices: int, edges: Sequence[Edge], max_n: int = 16) -> None:
        if n_vertices > max_n:
            raise ValueError(f"Exact2NSolver supports N <= {max_n}, got {n_vertices}.")
        self.N = int(n_vertices)
        self.edges = validate_simple_graph(self.N, edges)
        self.M = len(self.edges)
        if self.M > 0:
            self.u = np.array([e[0] for e in self.edges], dtype=np.intp)
            self.v = np.array([e[1] for e in self.edges], dtype=np.intp)
        else:
            self.u = np.empty(0, dtype=np.intp)
            self.v = np.empty(0, dtype=np.intp)

        idx = np.arange(1 << self.N, dtype=np.uint32)
        bits = (idx[:, None] >> np.arange(self.N, dtype=np.uint32)) & 1
        self.spins = bits.astype(np.float64) * 2.0 - 1.0  # (2^N, N)
        # Precompute whether full (2^N, M) cavity arrays stay compact (~32 MB).
        self._chunk_cavity = (self.M * (1 << self.N)) > 4_000_000
        if self.M > 0 and not self._chunk_cavity:
            self._spins_u = self.spins[:, self.u]
            self._spins_v = self.spins[:, self.v]
            self.X = self._spins_u * self._spins_v  # (2^N, M)
        elif self.M > 0:
            self._spins_u = np.empty((0, 0), dtype=np.float64)
            self._spins_v = np.empty((0, 0), dtype=np.float64)
            self.X = self.spins[:, self.u] * self.spins[:, self.v]
        else:
            self._spins_u = np.empty((1 << self.N, 0), dtype=np.float64)
            self._spins_v = np.empty((1 << self.N, 0), dtype=np.float64)
            self.X = np.empty((1 << self.N, 0), dtype=np.float64)

    def loads(self, W: np.ndarray, beta: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = _validate_weights(W, self.M)
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError(f"beta must be finite and > 0, got {beta}.")
        if self.M == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty

        log_w = beta * (self.X @ w)
        log_w -= np.max(log_w)
        unnorm = np.exp(log_w)
        prob = unnorm / np.sum(unnorm)

        C = prob @ self.X

        A = np.zeros((self.N, self.N), dtype=np.float64)
        A[self.u, self.v] = w
        A[self.v, self.u] = w
        H = self.spins @ A  # (2^N, N)

        Q = prob @ (H * H)
        D1 = 0.5 * (Q[self.u] + Q[self.v])

        if not self._chunk_cavity:
            h_u_cav = H[:, self.u] - w[None, :] * self._spins_v
            h_v_cav = H[:, self.v] - w[None, :] * self._spins_u
            E_u = prob @ (h_u_cav * h_u_cav)
            E_v = prob @ (h_v_cav * h_v_cav)
            D0 = 0.5 * (E_u + E_v)
        else:
            D0 = np.empty(self.M, dtype=np.float64)
            for e in range(self.M):
                ui, vi, we = self.u[e], self.v[e], w[e]
                hu = H[:, ui] - we * self.spins[:, vi]
                hv = H[:, vi] - we * self.spins[:, ui]
                D0[e] = 0.5 * float(prob @ (hu * hu + hv * hv))

        return C, D0, D1

    def g(
        self,
        W: np.ndarray,
        beta: float = 1.0,
        gamma: float = 1.0,
        kappa: float = 0.8,
        alpha_self: float = 1.2,
        mu: float = 0.1,
    ) -> np.ndarray:
        w = np.asarray(W, dtype=np.float64)
        C, D0, D1 = self.loads(w, beta=beta)
        return growth_from_loads(w, C, D0, D1, gamma, kappa, alpha_self, mu)


class ForestSolver:
    """Exact O(M) Gibbs evaluator on any finite forest (Proposition 2)."""

    def __init__(self, n_vertices: int, edges: Sequence[Edge]) -> None:
        self.N = int(n_vertices)
        self.edges = validate_simple_graph(self.N, edges)
        if not _is_forest(self.N, self.edges):
            raise ValueError("Graph contains a cycle; ForestSolver requires a forest.")
        self.M = len(self.edges)
        if self.M > 0:
            self.u = np.array([e[0] for e in self.edges], dtype=np.intp)
            self.v = np.array([e[1] for e in self.edges], dtype=np.intp)
        else:
            self.u = np.empty(0, dtype=np.intp)
            self.v = np.empty(0, dtype=np.intp)

    def loads(self, W: np.ndarray, beta: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = _validate_weights(W, self.M)
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError(f"beta must be finite and > 0, got {beta}.")
        if self.M == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty

        th = np.tanh(beta * w)
        s2 = sech2(beta * w)
        p = w * th
        v = (w * w) * s2

        A = np.zeros(self.N, dtype=np.float64)
        V = np.zeros(self.N, dtype=np.float64)
        np.add.at(A, self.u, p)
        np.add.at(A, self.v, p)
        np.add.at(V, self.u, v)
        np.add.at(V, self.v, v)

        S_u = np.maximum(A[self.u] - p, 0.0)
        S_v = np.maximum(A[self.v] - p, 0.0)
        R_u = np.maximum(V[self.u] - v, 0.0)
        R_v = np.maximum(V[self.v] - v, 0.0)

        Q = A * A + V
        D1 = 0.5 * (Q[self.u] + Q[self.v])
        D0 = 0.5 * (S_u * S_u + R_u + S_v * S_v + R_v)
        return th, D0, D1

    def g(
        self,
        W: np.ndarray,
        beta: float = 1.0,
        gamma: float = 1.0,
        kappa: float = 0.8,
        alpha_self: float = 1.2,
        mu: float = 0.1,
    ) -> np.ndarray:
        w = _validate_weights(W, self.M)
        C, D0, D1 = self.loads(w, beta=beta)
        return growth_from_loads(w, C, D0, D1, gamma, kappa, alpha_self, mu)


def exact_path_loads(W: np.ndarray, beta: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(M) loads on the path P_N with M = N - 1 ordered edges."""
    w = np.asarray(W, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError(f"Expected 1D edge-weight array, got shape {w.shape}.")
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0, got {beta}.")
    m = w.shape[0]
    if m == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty

    C = np.tanh(beta * w)
    w2 = w * w
    p = w * C

    w2_l = np.zeros(m, dtype=np.float64)
    w2_r = np.zeros(m, dtype=np.float64)
    p_l = np.zeros(m, dtype=np.float64)
    p_r = np.zeros(m, dtype=np.float64)
    if m > 1:
        w2_l[1:] = w2[:-1]
        w2_r[:-1] = w2[1:]
        p_l[1:] = p[:-1]
        p_r[:-1] = p[1:]

    D0 = 0.5 * (w2_l + w2_r)
    Delta = w2 + p * (p_l + p_r)
    return C, D0, D0 + Delta


def exact_path_g(
    W: np.ndarray,
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.8,
    alpha_self: float = 1.2,
    mu: float = 0.1,
) -> np.ndarray:
    """Fast O(M) relative growth rate on P_N (no input validation loop overhead)."""
    w = np.asarray(W, dtype=np.float64)
    m = w.shape[0]
    if m == 0:
        return np.empty(0, dtype=np.float64)
    C = np.tanh(beta * w)
    w2 = w * w
    if m == 1:
        return C - (gamma * kappa + alpha_self) * w2 + mu

    p = w * C
    D0 = np.empty(m, dtype=np.float64)
    p_sum = np.empty(m, dtype=np.float64)
    D0[0] = 0.5 * w2[1]
    D0[-1] = 0.5 * w2[-2]
    p_sum[0] = p[1]
    p_sum[-1] = p[-2]
    if m > 2:
        D0[1:-1] = 0.5 * (w2[:-2] + w2[2:])
        p_sum[1:-1] = p[:-2] + p[2:]

    Delta = w2 + p * p_sum
    return C - gamma * (D0 + kappa * Delta) - alpha_self * w2 + mu


def exact_cycle_loads(W: np.ndarray, beta: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(N) division-free prefix/suffix loads on a simple cycle C_N (N >= 3).

    Edge i connects vertex i to (i + 1) mod N.
    """
    w = np.asarray(W, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] < 3:
        raise ValueError(f"exact_cycle_loads requires 1D array of length >= 3, got shape {w.shape}.")
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0, got {beta}.")
    n = w.shape[0]
    t = np.tanh(beta * w)

    # Exact prefix and suffix products: no division, safe with zero/tiny weights.
    prefix = np.empty(n, dtype=np.float64)
    prefix[0] = 1.0
    prefix[1:] = np.cumprod(t[:-1])

    suffix = np.empty(n, dtype=np.float64)
    suffix[-1] = 1.0
    suffix[:-1] = np.cumprod(t[:0:-1])[::-1]

    P = prefix[-1] * t[-1]
    denom = 1.0 + P  # >= 1.0 for nonnegative W

    P_excl1 = prefix * suffix
    C = (t + P_excl1) / denom

    P_excl2 = np.empty(n, dtype=np.float64)
    P_excl2[:-1] = prefix[:-1] * suffix[1:]
    P_excl2[-1] = float(np.prod(t[1:-1]))

    t_next = np.roll(t, -1)
    XX_next = (t * t_next + P_excl2) / denom  # <X_i X_{i+1}>
    XX_prev = np.roll(XX_next, 1)             # <X_{i-1} X_i>

    w2 = w * w
    w_prev = np.roll(w, 1)
    w_next = np.roll(w, -1)
    D0 = 0.5 * (w_prev * w_prev + w_next * w_next)
    Delta = w2 + w * (w_prev * XX_prev + w_next * XX_next)
    return C, D0, D0 + Delta


def exact_cycle_g(
    W: np.ndarray,
    beta: float = 1.0,
    gamma: float = 1.0,
    kappa: float = 0.8,
    alpha_self: float = 1.2,
    mu: float = 0.1,
) -> np.ndarray:
    """Exact O(N) relative growth rate on a simple cycle C_N (N >= 3)."""
    w = np.asarray(W, dtype=np.float64)
    C, D0, D1 = exact_cycle_loads(w, beta=beta)
    return growth_from_loads(w, C, D0, D1, gamma, kappa, alpha_self, mu)


def path_lyapunov(
    W: np.ndarray,
    beta: float = 1.0,
    gamma: float = 1.0,
    alpha_self: float = 1.2,
    mu: float = 0.1,
) -> float:
    """Exact path-forest Lyapunov functional L_path(W^2) at kappa = 0."""
    from scipy.integrate import quad

    w = np.asarray(W, dtype=np.float64)
    m = w.shape[0]
    if m == 0:
        return 0.0
    z = w * w
    # -2 * int_0^{W_e} u tanh(beta u) du
    tanh_int = 0.0
    for we in w:
        val, _ = quad(lambda u: u * np.tanh(beta * u), 0.0, float(we), epsabs=1e-13, epsrel=1e-13)
        tanh_int += val
    pair = float(np.sum(z[:-1] * z[1:])) if m > 1 else 0.0
    return float(-2.0 * tanh_int - mu * np.sum(z) + 0.5 * alpha_self * np.sum(z * z) + 0.5 * gamma * pair)
