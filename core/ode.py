"""Unclamped log-space RK45 ODE integrator and combinatorial matching utilities."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from .ising import Edge


def _safe_exp_weights(u: np.ndarray) -> np.ndarray:
    """Evaluate W = exp(u) cleanly without modifying u or raising warnings.

    Log-weights u remain completely unclamped so extreme separations
    (e.g. sigma = 250 in Theorem B) preserve exact greedy ordering.
    """
    return np.where(u > -700.0, np.exp(np.clip(u, -700.0, 50.0)), 0.0)


@dataclass
class ODEResult:
    W: np.ndarray
    u: np.ndarray
    g: np.ndarray
    tau: float
    converged: bool
    status: str  # "converged", "max_tau", "blowup", "failed"
    t_hist: np.ndarray | None = None
    W_hist: np.ndarray | None = None


def integrate_log_ode(
    g_fn: Callable[[np.ndarray], np.ndarray],
    u0: np.ndarray,
    tau_max: float = 2000.0,
    chunk_tau: float | Sequence[float] = 400.0,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    theta_active: float = 1e-5,
    g_tol: float = 1e-6,
    g_inact_tol: float = 1e-6,
    w_blowup: float = 25.0,
    max_step: float = 25.0,
    record_dt: float | None = None,
) -> ODEResult:
    """Integrate du_e/dtau = g_e(exp(u)) in unclamped log-space using RK45.

    Convergence requires:
      - |g_e(W)| < g_tol for all active edges (W_e > theta_active), AND
      - g_f(W) <= g_inact_tol for all inactive edges (W_f <= theta_active).
    """
    if not math.isfinite(tau_max) or tau_max < 0.0:
        raise ValueError("Require finite tau_max >= 0.")
    if isinstance(chunk_tau, (int, float, np.integer, np.floating)) and not isinstance(chunk_tau, bool):
        c_val = float(chunk_tau)
        if not math.isfinite(c_val) or c_val <= 0.0:
            raise ValueError("chunk_tau must be finite and > 0.")
        chunk_seq: tuple[float, ...] = (c_val,)
    else:
        chunk_seq = tuple(float(c) for c in chunk_tau)
        if not chunk_seq or any((not math.isfinite(c)) or c <= 0.0 for c in chunk_seq):
            raise ValueError("chunk_tau sequence must be non-empty with all entries finite and > 0.")
    if record_dt is not None and record_dt <= 0.0:
        raise ValueError("record_dt must be > 0 when provided.")
    u = np.array(u0, dtype=np.float64, copy=True)
    m = u.shape[0]
    if m == 0:
        empty = np.empty(0, dtype=np.float64)
        return ODEResult(empty, empty, empty, 0.0, True, "converged")
    if not np.all(np.isfinite(u)):
        raise ValueError("Initial log-weights u0 must be finite.")

    log_blowup = math.log(w_blowup)
    if float(np.max(u)) >= log_blowup:
        W = _safe_exp_weights(u)
        return ODEResult(W, u, g_fn(W), 0.0, False, "blowup")

    def rhs(_t: float, state: np.ndarray) -> np.ndarray:
        return g_fn(_safe_exp_weights(state))

    def blowup_event(_t: float, state: np.ndarray) -> float:
        return log_blowup - float(np.max(state))

    blowup_event.terminal = True  # type: ignore[attr-defined]
    blowup_event.direction = -1.0  # type: ignore[attr-defined]

    def is_converged(W: np.ndarray, g_val: np.ndarray) -> bool:
        act = W > theta_active
        ok_act = (not np.any(act)) or (float(np.max(np.abs(g_val[act]))) < g_tol)
        ok_inact = (np.all(act)) or (float(np.max(g_val[~act])) <= g_inact_tol)
        return ok_act and ok_inact

    t_curr = 0.0
    t_hist_list: list[np.ndarray] = []
    W_hist_list: list[np.ndarray] = []

    if record_dt is not None:
        t_hist_list.append(np.array([0.0], dtype=np.float64))
        W_hist_list.append(_safe_exp_weights(u)[None, :])

    chunk_idx = 0
    while t_curr < tau_max - 1e-12:
        this_chunk = chunk_seq[min(chunk_idx, len(chunk_seq) - 1)]
        chunk_idx += 1
        t_next = min(tau_max, t_curr + this_chunk)
        t_eval = None
        if record_dt is not None:
            n_steps = max(1, int(math.floor((t_next - t_curr) / record_dt)))
            pts = np.linspace(t_curr, t_next, n_steps + 1)[1:]
            t_eval = pts if pts.size > 0 else None

        sol = solve_ivp(
            rhs,
            (t_curr, t_next),
            u,
            method="RK45",
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
            max_step=min(max_step, t_next - t_curr),
            events=blowup_event,
        )
        if not sol.success:
            W_now = _safe_exp_weights(u)
            return ODEResult(W_now, u, g_fn(W_now), t_curr, False, "failed")

        if record_dt is not None and sol.t.size > 0:
            t_hist_list.append(sol.t.copy())
            W_hist_list.append(_safe_exp_weights(sol.y.T))

        if sol.t_events[0].size > 0:
            t_curr = float(sol.t_events[0][0])
            u = sol.y_events[0][0].copy()
            W_now = _safe_exp_weights(u)
            if record_dt is not None and (
                not t_hist_list or t_curr > float(t_hist_list[-1][-1]) + 1e-12
            ):
                t_hist_list.append(np.array([t_curr], dtype=np.float64))
                W_hist_list.append(W_now[None, :])
            return ODEResult(
                W_now,
                u,
                g_fn(W_now),
                t_curr,
                False,
                "blowup",
                np.concatenate(t_hist_list) if t_hist_list else None,
                np.vstack(W_hist_list) if W_hist_list else None,
            )

        t_curr = float(sol.t[-1])
        u = sol.y[:, -1].copy()
        W_now = _safe_exp_weights(u)
        g_now = g_fn(W_now)
        if is_converged(W_now, g_now):
            return ODEResult(
                W_now,
                u,
                g_now,
                t_curr,
                True,
                "converged",
                np.concatenate(t_hist_list) if t_hist_list else None,
                np.vstack(W_hist_list) if W_hist_list else None,
            )

    W_end = _safe_exp_weights(u)
    g_end = g_fn(W_end)
    conv = is_converged(W_end, g_end)
    return ODEResult(
        W_end,
        u,
        g_end,
        t_curr,
        conv,
        "converged" if conv else "max_tau",
        np.concatenate(t_hist_list) if t_hist_list else None,
        np.vstack(W_hist_list) if W_hist_list else None,
    )


def greedy_matching(n_vertices: int, edges: Sequence[Edge], x_order: np.ndarray) -> np.ndarray:
    """Return boolean mask of the greedy matching picked in ascending order of x_order."""
    x = np.asarray(x_order, dtype=np.float64)
    m = len(edges)
    if x.shape != (m,):
        raise ValueError(f"Expected x_order shape ({m},), got {x.shape}.")
    order = np.argsort(x, kind="mergesort")
    used = np.zeros(n_vertices, dtype=bool)
    mask = np.zeros(m, dtype=bool)
    for idx in order:
        i, j = edges[int(idx)]
        if not used[i] and not used[j]:
            mask[idx] = True
            used[i] = True
            used[j] = True
    return mask


def is_matching(n_vertices: int, edges: Sequence[Edge], active_mask: np.ndarray) -> bool:
    """True iff every vertex has degree <= 1 in the active subgraph."""
    if len(active_mask) != len(edges):
        raise ValueError(f"Expected active_mask length {len(edges)}, got {len(active_mask)}.")
    deg = np.zeros(n_vertices, dtype=np.int64)
    for e_idx, (i, j) in enumerate(edges):
        if active_mask[e_idx]:
            deg[i] += 1
            deg[j] += 1
            if deg[i] > 1 or deg[j] > 1:
                return False
    return True


def is_maximal_matching(n_vertices: int, edges: Sequence[Edge], active_mask: np.ndarray) -> bool:
    """True iff active_mask is a maximal matching of (0..N-1, edges)."""
    if len(active_mask) != len(edges):
        raise ValueError(f"Expected active_mask length {len(edges)}, got {len(active_mask)}.")
    deg = np.zeros(n_vertices, dtype=np.int64)
    for e_idx, (i, j) in enumerate(edges):
        if active_mask[e_idx]:
            deg[i] += 1
            deg[j] += 1
            if deg[i] > 1 or deg[j] > 1:
                return False
    for e_idx, (i, j) in enumerate(edges):
        if not active_mask[e_idx] and deg[i] == 0 and deg[j] == 0:
            return False
    return True


def path_edges(n_vertices: int) -> list[Edge]:
    """Ordered edge list [(0,1), (1,2), ..., (N-2, N-1)] for path P_N."""
    return [(i, i + 1) for i in range(n_vertices - 1)]


def cycle_edges(n_vertices: int) -> list[Edge]:
    """Ordered edge list for simple cycle C_N (N >= 3)."""
    if n_vertices < 3:
        raise ValueError(f"Cycle requires N >= 3, got {n_vertices}.")
    return [(i, (i + 1) % n_vertices) for i in range(n_vertices)]


def path_cluster_stats(active_mask: np.ndarray) -> dict[str, float | int]:
    """Compute exact cluster and defect statistics on path P_N (M = N - 1).

    Returns:
      - p_cut: fraction of inactive edges (0 for M == 0).
      - u_frac: fraction of degree-0 (isolated/unmatched) vertices.
      - n_isolated: number of degree-0 vertices.
      - S_max: largest connected-component size (in vertices).
      - S_max_frac: S_max / N.
      - mean_L_active: mean vertex size over active components (L >= 2; 0.0 if none).
      - mean_L_all: mean vertex size over all components (including isolated size 1).
    """
    act = np.asarray(active_mask, dtype=bool)
    if act.ndim != 1:
        raise ValueError(f"Expected 1D active_mask, got shape {act.shape}.")
    m = act.shape[0]
    n = m + 1
    if m == 0:
        return {
            "p_cut": 0.0,
            "u_frac": 1.0,
            "n_isolated": 1,
            "S_max": 1,
            "S_max_frac": 1.0,
            "mean_L_active": 0.0,
            "mean_L_all": 1.0,
        }

    # Find consecutive True runs using sentinel padding.
    padded = np.empty(m + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = act.astype(np.int8, copy=False)
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.nonzero(diffs == 1)[0]
    ends = np.nonzero(diffs == -1)[0]

    run_edge_counts = ends - starts
    active_sizes = run_edge_counts + 1  # vertex count of each active cluster (all >= 2)
    n_active_verts = int(np.sum(active_sizes)) if active_sizes.size > 0 else 0
    n_isolated = n - n_active_verts
    n_comps = int(active_sizes.size) + n_isolated

    s_max = int(np.max(active_sizes)) if active_sizes.size > 0 else 1
    mean_l_active = float(np.mean(active_sizes)) if active_sizes.size > 0 else 0.0
    mean_l_all = float(n / n_comps)

    return {
        "p_cut": float(np.mean(~act)),
        "u_frac": float(n_isolated / n),
        "n_isolated": n_isolated,
        "S_max": s_max,
        "S_max_frac": float(s_max / n),
        "mean_L_active": mean_l_active,
        "mean_L_all": mean_l_all,
    }
