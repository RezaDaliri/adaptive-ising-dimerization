"""Exp 04: Direct verification of Theorem B (greedy/RSA selection) and length scaling (Fig. 4).

Protocol strictly matches Theorem B:
  x_e ~ i.i.d. Uniform(0, 1),  W_e(0) = exp(-sigma * x_e)  (NO shift, NO u-clamping).

Sub-experiments:
  (a) Exact greedy matching agreement vs sigma on P_30 (trap & rescued), K_4 (trap), and C_6 (rescued).
  (b) Flory RSA defect crossover u_N(sigma) on P_200, P_500, P_1000 in trap (targeting >=95% conv);
      also logs provisional u_all (W > 1e-3) over all runs to audit survivorship bias.
  (c) Fixed-disorder length scaling on P_{10,20,50,100,200} at sigma = 1.0 (trap vs rescued).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any
import numpy as np

from core import ising, ode, theory


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
    return mean, sem


def _greedy_scan(
    label: str,
    n_verts: int,
    edges: list[tuple[int, int]],
    g_builder,
    sigmas: list[float],
    n_draws: int,
    mu: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    for sig in sigmas:
        tau_max = max(2000.0, 1.5 * sig / mu + 800.0)
        n_conv = 0
        n_mm = 0
        n_greedy = 0
        u_vals: list[float] = []
        for _ in range(n_draws):
            x = rng.uniform(0.0, 1.0, size=len(edges))
            g_mask = ode.greedy_matching(n_verts, edges, x)
            res = ode.integrate_log_ode(
                g_builder,
                -sig * x,
                tau_max=tau_max,
                chunk_tau=(150.0, 300.0, 600.0),
                rtol=1e-8,
                atol=1e-10,
                theta_active=1e-5,
                g_tol=1e-6,
                g_inact_tol=1e-6,
            )
            if res.converged:
                n_conv += 1
                act = res.W > 1e-4
                if ode.is_maximal_matching(n_verts, edges, act):
                    n_mm += 1
                    deg = np.zeros(n_verts, dtype=np.int64)
                    for e_idx, (i, j) in enumerate(edges):
                        if act[e_idx]:
                            deg[i] += 1
                            deg[j] += 1
                    u_vals.append(float(np.mean(deg == 0)))
                if np.array_equal(act, g_mask):
                    n_greedy += 1
        um, us = _mean_sem(u_vals)
        out.append(
            {
                "sigma": sig,
                "tau_max": tau_max,
                "n_draws": n_draws,
                "conv_frac": n_conv / n_draws,
                "mm_frac": (n_mm / n_conv) if n_conv > 0 else float("nan"),
                "greedy_frac": (n_greedy / n_conv) if n_conv > 0 else float("nan"),
                "u_mean": um,
                "u_sem": us,
            }
        )
        print(
            f"    [exp04 greedy:{label}] sigma={sig}: match={out[-1]['greedy_frac']:.3f}, conv={out[-1]['conv_frac']:.3f}",
            flush=True,
        )
    return {"label": label, "N": n_verts, "rows": out}


def run(output_dir: Path, quick: bool = False, seed: int = 202604) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    beta, gamma, mu = 1.0, 1.0, 0.10

    # (a) Direct Theorem B greedy-matching verification
    n_draws = 15 if quick else 100
    sig_trap = [1.0, 5.0, 20.0, 50.0] if quick else [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    sig_resc = [5.0, 50.0, 150.0] if quick else [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0]

    p30_edges = ode.path_edges(30)
    k4_edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    c6_edges = ode.cycle_edges(6)
    s_k4 = ising.Exact2NSolver(4, k4_edges)

    g_path_trap = lambda W: ising.exact_path_g(W, beta, gamma, 0.20, 0.0, mu)
    g_p30_resc = lambda W: ising.exact_path_g(W, beta, gamma, 0.80, 1.2, mu)
    g_k4_trap = lambda W: s_k4.g(W, beta, gamma, 0.20, 0.0, mu)
    g_c6_resc = lambda W: ising.exact_cycle_g(W, beta, gamma, 0.80, 1.2, mu)

    greedy_results = {
        "P30_trap": _greedy_scan("P30_trap", 30, p30_edges, g_path_trap, sig_trap, n_draws, mu, rng),
        "P30_rescued": _greedy_scan("P30_rescued", 30, p30_edges, g_p30_resc, sig_resc, n_draws, mu, rng),
        "K4_trap": _greedy_scan("K4_trap", 4, k4_edges, g_k4_trap, [1.0, 10.0, 50.0] if quick else [1.0, 5.0, 10.0, 25.0, 50.0], n_draws, mu, rng),
        "C6_rescued": _greedy_scan("C6_rescued", 6, c6_edges, g_c6_resc, [1.0, 50.0, 200.0] if quick else [1.0, 10.0, 50.0, 150.0, 250.0], n_draws, mu, rng),
    }

    # (b) Flory RSA defect crossover u_N(sigma) with NO shift, NO u-clamping
    if quick:
        rsa_sizes = [100]
        rsa_sigmas = [0.05, 1.0, 10.0]
        n_rsa = 10
    else:
        rsa_sizes = [200, 500, 1000]
        rsa_sigmas = [0.01, 0.1, 0.3, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0]
        n_rsa = 60

    rsa_results: dict[str, Any] = {}
    rsa_u_mat = np.full((len(rsa_sizes), len(rsa_sigmas)), np.nan)
    rsa_u_sem_mat = np.full((len(rsa_sizes), len(rsa_sigmas)), np.nan)
    rsa_conv_mat = np.full((len(rsa_sizes), len(rsa_sigmas)), np.nan)
    rsa_u_all_mat = np.full((len(rsa_sizes), len(rsa_sigmas)), np.nan)

    for i_n, n_verts in enumerate(rsa_sizes):
        edges = ode.path_edges(n_verts)
        m_edges = n_verts - 1
        rows: list[dict[str, float]] = []
        for j_s, sig in enumerate(rsa_sigmas):
            tau_max = max(3500.0, 1.5 * sig / mu + 1500.0)
            n_conv = 0
            n_mm = 0
            u_conv: list[float] = []
            u_all: list[float] = []
            for _ in range(n_rsa):
                x = rng.uniform(0.0, 1.0, size=m_edges)
                res = ode.integrate_log_ode(
                    g_path_trap,
                    -sig * x,
                    tau_max=tau_max,
                    chunk_tau=(150.0, 300.0, 600.0),
                    rtol=1e-7,
                    atol=1e-9,
                    theta_active=1e-5,
                    g_tol=1e-6,
                    g_inact_tol=1e-6,
                )
                st_all = ode.path_cluster_stats(res.W > 1e-3)
                u_all.append(float(st_all["u_frac"]))
                if res.converged:
                    n_conv += 1
                    act = res.W > 1e-4
                    if ode.is_maximal_matching(n_verts, edges, act):
                        n_mm += 1
                        st = ode.path_cluster_stats(act)
                        u_conv.append(float(st["u_frac"]))
            um, us = _mean_sem(u_conv)
            ua, _ = _mean_sem(u_all)
            cf = n_conv / n_rsa
            rsa_u_mat[i_n, j_s] = um
            rsa_u_sem_mat[i_n, j_s] = us
            rsa_conv_mat[i_n, j_s] = cf
            rsa_u_all_mat[i_n, j_s] = ua
            rows.append(
                {
                    "sigma": sig,
                    "conv_frac": cf,
                    "mm_frac": (n_mm / n_conv) if n_conv > 0 else float("nan"),
                    "u_mean": um,
                    "u_sem": us,
                    "u_all_provisional": ua,
                }
            )
            print(
                f"    [exp04 RSA] P_{n_verts} sigma={sig}: u={um:.4f} (all={ua:.4f}), conv={cf:.3f}",
                flush=True,
            )
        rsa_results[f"P_{n_verts}"] = rows

    # (c) Fixed moderate disorder (sigma = 1.0) length scaling: trap vs rescued
    scale_sizes = [10, 20, 50] if quick else [10, 20, 50, 100, 200]
    n_scale = 15 if quick else 60
    scale_results: dict[str, Any] = {}
    for label, g_fn in [("trap", g_path_trap), ("rescued", g_p30_resc)]:
        rows_s: list[dict[str, float]] = []
        for n_verts in scale_sizes:
            edges = ode.path_edges(n_verts)
            n_conv = 0
            n_mm = 0
            u_vals_s: list[float] = []
            for _ in range(n_scale):
                x = rng.uniform(0.0, 1.0, size=n_verts - 1)
                res = ode.integrate_log_ode(
                    g_fn,
                    -1.0 * x,
                    tau_max=4000.0,
                    chunk_tau=(150.0, 300.0, 600.0),
                    rtol=1e-7,
                    atol=1e-9,
                    theta_active=1e-5,
                    g_tol=1e-6,
                    g_inact_tol=1e-6,
                )
                if res.converged:
                    n_conv += 1
                    act = res.W > 1e-4
                    if ode.is_maximal_matching(n_verts, edges, act):
                        n_mm += 1
                        u_vals_s.append(float(ode.path_cluster_stats(act)["u_frac"]))
            um, us = _mean_sem(u_vals_s)
            rows_s.append(
                {
                    "N": n_verts,
                    "conv_frac": n_conv / n_scale,
                    "mm_frac": (n_mm / n_conv) if n_conv > 0 else float("nan"),
                    "u_mean": um,
                    "u_sem": us,
                }
            )
        scale_results[label] = rows_s

    np.savez(
        output_dir / "data_exp04.npz",
        p30_trap_sigmas=np.array([r["sigma"] for r in greedy_results["P30_trap"]["rows"]]),
        p30_trap_greedy=np.array([r["greedy_frac"] for r in greedy_results["P30_trap"]["rows"]]),
        p30_resc_sigmas=np.array([r["sigma"] for r in greedy_results["P30_rescued"]["rows"]]),
        p30_resc_greedy=np.array([r["greedy_frac"] for r in greedy_results["P30_rescued"]["rows"]]),
        k4_trap_sigmas=np.array([r["sigma"] for r in greedy_results["K4_trap"]["rows"]]),
        k4_trap_greedy=np.array([r["greedy_frac"] for r in greedy_results["K4_trap"]["rows"]]),
        c6_resc_sigmas=np.array([r["sigma"] for r in greedy_results["C6_rescued"]["rows"]]),
        c6_resc_greedy=np.array([r["greedy_frac"] for r in greedy_results["C6_rescued"]["rows"]]),
        rsa_sizes=np.array(rsa_sizes, dtype=np.int64),
        rsa_sigmas=np.array(rsa_sigmas, dtype=np.float64),
        rsa_u=rsa_u_mat,
        rsa_u_sem=rsa_u_sem_mat,
        rsa_conv=rsa_conv_mat,
        rsa_u_all=rsa_u_all_mat,
        scale_sizes=np.array(scale_sizes, dtype=np.int64),
        scale_trap_mm=np.array([r["mm_frac"] for r in scale_results["trap"]]),
        scale_resc_mm=np.array([r["mm_frac"] for r in scale_results["rescued"]]),
        u_flory=theory.U_FLORY,
        u_padovan=theory.U_PADOVAN,
    )

    return {
        "lambda0_trap_mu010": theory.invasion_gap_lambda0(0.10, beta, gamma, 0.20, 0.0),
        "lambda0_resc_mu010": theory.invasion_gap_lambda0(0.10, beta, gamma, 0.80, 1.2),
        "greedy": greedy_results,
        "rsa": rsa_results,
        "length_scaling_sigma1": scale_results,
        "u_flory": theory.U_FLORY,
        "u_padovan": theory.U_PADOVAN,
        "elapsed_seconds": time.perf_counter() - t0,
    }
