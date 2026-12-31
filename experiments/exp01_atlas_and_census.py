"""Exp 01: Exhaustive connected graph atlas (OEIS A001349) and N <= 6 census.

- Generates all non-isomorphic simple connected graphs for 2 <= N <= N_max via
  1-WL refinement with individualization-refinement backtracking.
- Optionally audits duplicates via networkx.is_isomorphic.
- Verifies Theorems 2-4 (maximal stable below mu_mm, nonmaximal unstable for
  mu >= 0, two-stage thresholds, eternal cavity trap) via Exact2NSolver.
- Runs the multistart ODE census on all 142 connected graphs for 2 <= N <= 6
  in both trap (kappa=0.20, alpha_self=0) and rescued (kappa=0.80, alpha_self=1.2).
"""

from __future__ import annotations

import math
import time
from typing import Any
import numpy as np

from core import ising, ode, theory

OEIS_A001349 = {2: 1, 3: 2, 4: 6, 5: 21, 6: 112, 7: 853}


def _wl_refine(adj: list[int], colors: list[int]) -> list[int]:
    n = len(adj)
    prev_classes = -1
    while True:
        sigs = [
            (colors[v], tuple(sorted(colors[u] for u in range(n) if (adj[v] >> u) & 1)))
            for v in range(n)
        ]
        mapping = {s: i for i, s in enumerate(sorted(set(sigs)))}
        new_colors = [mapping[s] for s in sigs]
        n_classes = len(mapping)
        if n_classes == prev_classes or n_classes == n:
            return new_colors
        colors = new_colors
        prev_classes = n_classes


def _canonical_bitmask(n: int, edges: tuple[tuple[int, int], ...]) -> int:
    adj = [0] * n
    for i, j in edges:
        adj[i] |= 1 << j
        adj[j] |= 1 << i

    best: int | None = None

    def dfs(colors: list[int]) -> None:
        nonlocal best
        ref = _wl_refine(adj, colors)
        classes: dict[int, list[int]] = {}
        for v, c in enumerate(ref):
            classes.setdefault(c, []).append(v)

        if len(classes) == n:
            perm = [0] * n
            for v, c in enumerate(ref):
                perm[c] = v
            mask = 0
            bit = 0
            for i in range(n):
                vi = perm[i]
                ai = adj[vi]
                for j in range(i + 1, n):
                    if (ai >> perm[j]) & 1:
                        mask |= 1 << bit
                    bit += 1
            if best is None or mask < best:
                best = mask
            return

        # Smallest non-singleton color class (tie-break by smallest color ID).
        target_c = min((c for c, vs in classes.items() if len(vs) > 1), key=lambda c: (len(classes[c]), c))
        for v in classes[target_c]:
            nxt = [
                target_c if w == v else (cw + 1 if cw >= target_c else cw)
                for w, cw in enumerate(ref)
            ]
            dfs(nxt)

    dfs([0] * n)
    assert best is not None
    return best


def generate_connected_atlas(n_max: int) -> dict[int, list[tuple[tuple[int, int], ...]]]:
    atlas: dict[int, list[tuple[tuple[int, int], ...]]] = {1: [()]}
    for n in range(2, n_max + 1):
        seen: set[int] = set()
        reps: list[tuple[tuple[int, int], ...]] = []
        new_v = n - 1
        for prev_edges in atlas[n - 1]:
            for attach_mask in range(1, 1 << (n - 1)):
                cand = list(prev_edges)
                for u in range(n - 1):
                    if (attach_mask >> u) & 1:
                        cand.append((u, new_v))
                cand_t = tuple(cand)
                key = _canonical_bitmask(n, cand_t)
                if key not in seen:
                    seen.add(key)
                    reps.append(cand_t)
        atlas[n] = reps
    return atlas


def _audit_with_networkx(atlas: dict[int, list[tuple[tuple[int, int], ...]]]) -> tuple[bool, int, float]:
    try:
        import networkx as nx
    except ImportError:
        return False, 0, 0.0

    t0 = time.perf_counter()
    n_pairs = 0
    for n, graphs in atlas.items():
        if n < 2:
            continue
        buckets: dict[tuple[Any, ...], list[Any]] = {}
        for edges in graphs:
            G = nx.Graph()
            G.add_nodes_from(range(n))
            G.add_edges_from(edges)
            if not nx.is_connected(G):
                raise RuntimeError(f"Disconnected graph found in atlas at N={n}.")
            degs = tuple(sorted(d for _, d in G.degree()))
            tris = tuple(sorted(nx.triangles(G).values()))
            buckets.setdefault((n, len(edges), degs, tris), []).append(G)
        for bucket in buckets.values():
            for i in range(len(bucket)):
                for j in range(i + 1, len(bucket)):
                    n_pairs += 1
                    if nx.is_isomorphic(bucket[i], bucket[j]):
                        raise RuntimeError(f"Duplicate isomorphic graph found at N={n}.")
    return True, n_pairs, time.perf_counter() - t0


def _enumerate_matchings(
    n_vertices: int,
    edges: tuple[tuple[int, int], ...],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    m = len(edges)
    used = [False] * n_vertices
    cur = np.zeros(m, dtype=bool)
    maximal: list[np.ndarray] = []
    nonmaximal: list[np.ndarray] = []

    def backtrack(idx: int) -> None:
        if idx == m:
            is_max = True
            for e_idx, (i, j) in enumerate(edges):
                if not cur[e_idx] and not used[i] and not used[j]:
                    is_max = False
                    break
            if is_max:
                maximal.append(cur.copy())
            else:
                nonmaximal.append(cur.copy())
            return
        i, j = edges[idx]
        if not used[i] and not used[j]:
            used[i] = used[j] = True
            cur[idx] = True
            backtrack(idx + 1)
            cur[idx] = False
            used[i] = used[j] = False
        backtrack(idx + 1)

    backtrack(0)
    return maximal, nonmaximal


def _sample_initial_u(rng: np.random.Generator, m: int, n_starts: int) -> list[np.ndarray]:
    """Equal thirds: Uniform[0.05,1.2], Log-unif[0.01,1.5], Near-homog 0.5*U[0.85,1.15]."""
    per = n_starts // 3
    rem = n_starts - 3 * per
    counts = [per + (1 if k < rem else 0) for k in range(3)]
    out: list[np.ndarray] = []
    for _ in range(counts[0]):
        out.append(np.log(rng.uniform(0.05, 1.2, size=m)))
    for _ in range(counts[1]):
        out.append(rng.uniform(math.log(0.01), math.log(1.5), size=m))
    for _ in range(counts[2]):
        out.append(np.log(0.5 * rng.uniform(0.85, 1.15, size=m)))
    return out


def _active_mean_cluster_size(n_vertices: int, edges: tuple[tuple[int, int], ...], act: np.ndarray) -> float:
    parent = list(range(n_vertices))
    deg = [0] * n_vertices

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e_idx, (i, j) in enumerate(edges):
        if act[e_idx]:
            deg[i] += 1
            deg[j] += 1
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

    comp_sizes: dict[int, int] = {}
    for v in range(n_vertices):
        if deg[v] > 0:
            r = find(v)
            comp_sizes[r] = comp_sizes.get(r, 0) + 1
    return float(np.mean(list(comp_sizes.values()))) if comp_sizes else 0.0


def run(quick: bool = False, seed: int = 202601) -> dict[str, Any]:
    t_start = time.perf_counter()
    n_max = 6 if quick else 7
    n_starts = 6 if quick else 36
    tau_max = 1200.0 if quick else 1500.0

    atlas = generate_connected_atlas(n_max)
    counts = {n: len(atlas[n]) for n in range(2, n_max + 1)}
    for n, cnt in counts.items():
        if cnt != OEIS_A001349[n]:
            raise RuntimeError(f"Atlas count mismatch at N={n}: got {cnt}, expected {OEIS_A001349[n]}.")
    nx_done, nx_pairs, nx_sec = _audit_with_networkx(atlas)

    # KKT-Hurwitz audit (Theorems 2-4)
    beta, gamma = 1.0, 1.0
    resc_kap, resc_alp = 0.8, 1.2
    trap_kap, trap_alp = 0.5, 0.0  # exact boundary A_mm = 0 of eternal cavity trap
    m_mm = theory.mu_mm(beta, gamma, resc_kap, resc_alp)
    m_br = theory.mu_bridge(beta, gamma, resc_kap, resc_alp)
    resc_mus = [0.5 * m_mm, 0.5 * (m_mm + m_br), 1.25 * m_br]
    c_resc = resc_kap * gamma + resc_alp
    c_trap = trap_kap * gamma + trap_alp
    ys_resc = [theory.y_star(mu, c_resc, beta) for mu in resc_mus]
    ys_trap = theory.y_star(1.0, c_trap, beta)

    resc_checks = 0
    resc_mismatches = 0
    trap_checks = 0
    trap_mismatches = 0
    total_mm = 0
    has_pm = 0

    for n in range(2, n_max + 1):
        for edges in atlas[n]:
            solver = ising.Exact2NSolver(n, edges)
            max_ms, nonmax_ms = _enumerate_matchings(n, edges)
            total_mm += len(max_ms)
            if n % 2 == 0 and any(int(np.sum(mask)) == n // 2 for mask in max_ms):
                has_pm += 1

            for mask in max_ms:
                is_pm = (n % 2 == 0) and (int(np.sum(mask)) == n // 2)
                is_edge_sat = int(np.sum(mask)) == len(edges)
                for j, (mu, ys) in enumerate(zip(resc_mus, ys_resc)):
                    W = np.where(mask, ys, 0.0)
                    g = solver.g(W, beta, gamma, resc_kap, resc_alp, mu)
                    act_ok = float(np.max(np.abs(g[mask]))) < 1e-12
                    inact_all_neg = (len(g) == int(np.sum(mask))) or (float(np.max(g[~mask])) < -1e-12)
                    expected_stable = (j == 0) or (j == 1 and is_pm) or (j == 2 and is_edge_sat)
                    resc_checks += 1
                    if not act_ok or (inact_all_neg != expected_stable):
                        resc_mismatches += 1

                # Eternal trap check at (kap=0.5, alp=0, mu=1.0)
                Wt = np.where(mask, ys_trap, 0.0)
                gt = solver.g(Wt, beta, gamma, trap_kap, trap_alp, 1.0)
                act_ok = float(np.max(np.abs(gt[mask]))) < 1e-12
                inact_all_neg = (len(gt) == int(np.sum(mask))) or (float(np.max(gt[~mask])) < -1e-12)
                trap_checks += 1
                if not act_ok or not inact_all_neg:
                    trap_mismatches += 1

            # Nonmaximal matchings: all 3 biases for N <= 6, mu1 for N == 7
            mus_nm = list(zip(resc_mus, ys_resc)) if n <= 6 else [(resc_mus[0], ys_resc[0])]
            for mask in nonmax_ms:
                for mu, ys in mus_nm:
                    W = np.where(mask, ys, 0.0)
                    g = solver.g(W, beta, gamma, resc_kap, resc_alp, mu)
                    act_ok = (not np.any(mask)) or (float(np.max(np.abs(g[mask]))) < 1e-12)
                    has_pos = float(np.max(g[~mask])) > mu - 1e-12
                    resc_checks += 1
                    if not act_ok or not has_pos:
                        resc_mismatches += 1

    print(
        f"    [exp01] Atlas+nx+KKT done in {time.perf_counter() - t_start:.1f}s "
        f"(total={sum(counts.values())}, rescued={resc_checks}, trap={trap_checks})",
        flush=True,
    )
    # Multistart ODE census on 2 <= N <= 6 (142 connected graphs)
    rng = np.random.default_rng(seed)
    census: dict[str, Any] = {}
    for label, kap, alp in [("trap", 0.20, 0.0), ("rescued", 0.80, 1.2)]:
        per_graph_mm: list[float] = []
        per_graph_conv: list[float] = []
        pure_mm = 0
        has_nonmm = 0
        nonmm_cluster_sizes: list[float] = []

        done_g = 0
        for n in range(2, 7):
            for edges in atlas[n]:
                done_g += 1
                if done_g % 30 == 0 or done_g == 142:
                    print(
                        f"    [exp01 census:{label}] {done_g}/142 graphs ({time.perf_counter() - t_start:.1f}s)...",
                        flush=True,
                    )
                solver = ising.Exact2NSolver(n, edges)
                u0_list = _sample_initial_u(rng, len(edges), n_starts)
                n_conv = 0
                n_mm = 0
                for u0 in u0_list:
                    res = ode.integrate_log_ode(
                        lambda W, _s=solver, _k=kap, _a=alp: _s.g(W, 1.0, 1.0, _k, _a, 0.10),
                        u0,
                        tau_max=tau_max,
                        chunk_tau=(60.0, 120.0, 240.0, 400.0),
                        rtol=1e-7,
                        atol=1e-9,
                        theta_active=1e-5,
                        g_tol=1e-6,
                        g_inact_tol=1e-6,
                    )
                    if res.converged:
                        n_conv += 1
                        act = res.W > 1e-5
                        if ode.is_maximal_matching(n, edges, act):
                            n_mm += 1
                        else:
                            nonmm_cluster_sizes.append(_active_mean_cluster_size(n, edges, act))
                conv_f = n_conv / n_starts
                mm_f = (n_mm / n_conv) if n_conv > 0 else 0.0
                per_graph_conv.append(conv_f)
                per_graph_mm.append(mm_f)
                if n_conv > 0 and n_mm == n_conv:
                    pure_mm += 1
                if n_mm < n_conv:
                    has_nonmm += 1

        census[label] = {
            "kappa": kap,
            "alpha_self": alp,
            "n_graphs": len(per_graph_mm),
            "n_starts_per_graph": n_starts,
            "min_conv_frac": float(min(per_graph_conv)),
            "mean_mm_frac": float(np.mean(per_graph_mm)),
            "pure_mm_graphs": pure_mm,
            "has_nonmm_graphs": has_nonmm,
            "mean_nonmm_cluster_L": float(np.mean(nonmm_cluster_sizes)) if nonmm_cluster_sizes else 0.0,
        }

    elapsed = time.perf_counter() - t_start
    return {
        "n_max": n_max,
        "counts": counts,
        "total_graphs": sum(counts.values()),
        "total_mm": total_mm,
        "has_pm": has_pm,
        "nx_audit_done": nx_done,
        "nx_pairs": nx_pairs,
        "nx_seconds": nx_sec,
        "rescued_checks": resc_checks,
        "rescued_mismatches": resc_mismatches,
        "eternal_trap_checks": trap_checks,
        "eternal_trap_mismatches": trap_mismatches,
        "census": census,
        "elapsed_seconds": elapsed,
    }
