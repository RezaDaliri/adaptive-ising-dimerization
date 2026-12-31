"""Exp 03: Bistability hysteresis on C_500 and ensemble-resolved FSS on P_N (Fig. 3).

1. Quasi-static mu hysteresis on exact C_500 (no boundary effects):
   - Upward ramp from perfect matching (explicit seed eps_seed to leave {W=0}).
   - Downward ramp from uniform chain (both alternating and random tiny kicks).
   Logs exact switch brackets into summary.json / run.log.
2. Ensemble-resolved finite-size scaling on P_500, P_2000, P_8000 across
   mu in {0.15, 0.20, 0.25, 0.35, 0.45}: records per-ensemble (Uniform,
   Log-unif, Near-homog) p_cut, zero-cut count, mean_L_active, S_max_frac,
   u_frac, mm_frac, pm_frac, and conv_frac for EVERY (N, mu), plus saves
   the (n_sizes, n_mus, 3) arrays into data_exp03.npz.
3. Cross-threshold support agreement ({1e-3, 1e-4, 1e-5}) at mu = 0.10, tau_max = 10000.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any
import numpy as np

from core import ising, ode, theory

ENSEMBLE_NAMES = ("Uniform", "Log-unif", "Near-homog")


def _sample_three_ensembles(rng: np.random.Generator, m: int, n_total: int) -> tuple[list[np.ndarray], list[str]]:
    per = n_total // 3
    rem = n_total - 3 * per
    counts = [per + (1 if k < rem else 0) for k in range(3)]
    u_list: list[np.ndarray] = []
    labels: list[str] = []
    for _ in range(counts[0]):
        u_list.append(np.log(rng.uniform(0.05, 1.2, size=m)))
        labels.append("Uniform")
    for _ in range(counts[1]):
        u_list.append(rng.uniform(math.log(0.01), math.log(1.5), size=m))
        labels.append("Log-unif")
    for _ in range(counts[2]):
        u_list.append(np.log(0.5 * rng.uniform(0.85, 1.15, size=m)))
        labels.append("Near-homog")
    return u_list, labels


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
    return mean, sem


def _find_switch_up(mu_up: np.ndarray, p_cut: np.ndarray) -> dict[str, float | None]:
    idx = np.nonzero(p_cut < 0.01)[0]
    if idx.size == 0:
        return {"last_pm_mu": float(mu_up[-1]), "first_unif_mu": None}
    i = int(idx[0])
    return {
        "last_pm_mu": float(mu_up[i - 1]) if i > 0 else None,
        "first_unif_mu": float(mu_up[i]),
    }


def _find_switch_down(mu_down: np.ndarray, amp: np.ndarray, p_cut: np.ndarray) -> dict[str, float | None]:
    idx = np.nonzero(amp >= 0.05)[0]
    if idx.size == 0:
        return {"last_unif_mu": float(mu_down[-1]), "first_dimer_mu": None, "first_dimer_pcut": None}
    i = int(idx[0])
    return {
        "last_unif_mu": float(mu_down[i - 1]) if i > 0 else None,
        "first_dimer_mu": float(mu_down[i]),
        "first_dimer_pcut": float(p_cut[i]),
    }


def _hysteresis_c500(n_cycle: int, n_mu: int, hold_tau: float, eps_seed: float, seed: int) -> dict[str, np.ndarray]:
    beta, gamma, kappa, alpha_self = 1.0, 1.0, 0.8, 1.2
    c, _, _ = theory.params_effective(gamma, kappa, alpha_self)
    mu_grid = np.linspace(0.05, 0.80, n_mu)
    rng = np.random.default_rng(seed)

    def run_sweep(mus: np.ndarray, W_init: np.ndarray, mode: str) -> dict[str, np.ndarray]:
        W_curr = W_init.copy()
        alt = np.where(np.arange(n_cycle) % 2 == 0, 1.0, -1.0)
        mean_w = np.empty(mus.size)
        dimer_amp = np.empty(mus.size)
        p_cut = np.empty(mus.size)
        c_bar = np.empty(mus.size)
        for i, mu in enumerate(mus):
            if mode == "up_pm":
                W_kick = np.where(W_curr > 1e-4, W_curr, eps_seed)
            elif mode == "down_alt":
                W_kick = np.maximum(W_curr + eps_seed * alt, 1e-8)
            else:
                W_kick = np.maximum(W_curr + eps_seed * rng.standard_normal(n_cycle), 1e-8)
            res = ode.integrate_log_ode(
                lambda W, _mu=float(mu): ising.exact_cycle_g(W, beta, gamma, kappa, alpha_self, _mu),
                np.log(W_kick),
                tau_max=hold_tau,
                chunk_tau=250.0,
                rtol=1e-7,
                atol=1e-9,
                theta_active=1e-5,
                g_tol=1e-6,
                g_inact_tol=1e-6,
            )
            W_curr = res.W
            mean_w[i] = float(np.mean(W_curr))
            dimer_amp[i] = float(np.mean(np.abs(W_curr - np.roll(W_curr, -1))))
            p_cut[i] = float(np.mean(W_curr <= 1e-4))
            C_val, _, _ = ising.exact_cycle_loads(W_curr, beta=beta)
            c_bar[i] = float(np.mean(C_val))
        return {"mean_W": mean_w, "dimer_amp": dimer_amp, "p_cut": p_cut, "C_bar": c_bar}

    ys0 = theory.y_star(float(mu_grid[0]), c, beta)
    W_pm = np.where(np.arange(n_cycle) % 2 == 0, ys0, 0.0)
    up = run_sweep(mu_grid, W_pm, "up_pm")

    mu_down = mu_grid[::-1]
    w_unif0 = theory.chain_uniform_upper(float(mu_down[0]), beta, gamma, kappa, alpha_self)
    W_unif = np.full(n_cycle, w_unif0, dtype=np.float64)
    dn_alt = run_sweep(mu_down, W_unif, "down_alt")
    dn_rnd = run_sweep(mu_down, W_unif, "down_rnd")

    return {
        "mu_up": mu_grid,
        "up_dimer_amp": up["dimer_amp"],
        "up_p_cut": up["p_cut"],
        "up_mean_W": up["mean_W"],
        "up_C_bar": up["C_bar"],
        "mu_down": mu_down,
        "dn_alt_dimer_amp": dn_alt["dimer_amp"],
        "dn_alt_p_cut": dn_alt["p_cut"],
        "dn_alt_mean_W": dn_alt["mean_W"],
        "dn_alt_C_bar": dn_alt["C_bar"],
        "dn_rnd_dimer_amp": dn_rnd["dimer_amp"],
        "dn_rnd_p_cut": dn_rnd["p_cut"],
        "dn_rnd_mean_W": dn_rnd["mean_W"],
        "dn_rnd_C_bar": dn_rnd["C_bar"],
    }


def run(output_dir: Path, quick: bool = False, seed: int = 202603) -> dict[str, Any]:
    t0 = time.perf_counter()
    beta, gamma, kappa, alpha_self = 1.0, 1.0, 0.8, 1.2
    rng = np.random.default_rng(seed)

    # (a) Hysteresis on C_500 (C_120 in quick mode)
    n_cyc = 120 if quick else 500
    n_mu = 25 if quick else 61
    hold_tau = 600.0 if quick else 1500.0
    eps_seed = 1e-4
    hyst = _hysteresis_c500(n_cyc, n_mu, hold_tau, eps_seed, seed)
    hyst_switches = {
        "up_from_pm": _find_switch_up(hyst["mu_up"], hyst["up_p_cut"]),
        "down_alt": _find_switch_down(hyst["mu_down"], hyst["dn_alt_dimer_amp"], hyst["dn_alt_p_cut"]),
        "down_rnd": _find_switch_down(hyst["mu_down"], hyst["dn_rnd_dimer_amp"], hyst["dn_rnd_p_cut"]),
    }
    print(
        f"    [exp03] C_{n_cyc} hysteresis done ({time.perf_counter() - t0:.1f}s) | {hyst_switches}",
        flush=True,
    )

    # (b) Ensemble-resolved finite-size scaling on P_N
    if quick:
        fss_plan = [(100, 6), (300, 6)]
        mu_vals = [0.15, 0.20, 0.25, 0.35]
        tau_max_fss = 1500.0
    else:
        fss_plan = [(500, 60), (2000, 24), (8000, 12)]
        mu_vals = [0.15, 0.20, 0.25, 0.35, 0.45]
        tau_max_fss = 5000.0

    n_sz, n_m = len(fss_plan), len(mu_vals)
    by_ens_conv = np.full((n_sz, n_m, 3), np.nan)
    by_ens_pcut = np.full((n_sz, n_m, 3), np.nan)
    by_ens_pcut_sem = np.full((n_sz, n_m, 3), np.nan)
    by_ens_mean_L = np.full((n_sz, n_m, 3), np.nan)
    by_ens_smax_f = np.full((n_sz, n_m, 3), np.nan)
    by_ens_mm = np.full((n_sz, n_m, 3), np.nan)
    by_ens_pm = np.full((n_sz, n_m, 3), np.nan)

    fss_results: dict[str, Any] = {}
    for i_n, (n_verts, n_starts) in enumerate(fss_plan):
        edges = ode.path_edges(n_verts)
        m_edges = n_verts - 1
        key_n = f"P_{n_verts}"
        fss_results[key_n] = {}

        for j_m, mu in enumerate(mu_vals):
            u0_list, labels = _sample_three_ensembles(rng, m_edges, n_starts)
            p_cuts: list[float] = []
            mean_ls: list[float] = []
            smax_fs: list[float] = []
            u_fracs: list[float] = []
            c_bars: list[float] = []
            n_conv = 0
            n_mm = 0
            n_pm = 0

            ens_rows: dict[str, list[dict[str, float]]] = {lab: [] for lab in ENSEMBLE_NAMES}
            ens_totals: dict[str, int] = {lab: sum(1 for lb in labels if lb == lab) for lab in ENSEMBLE_NAMES}

            for u0, lab in zip(u0_list, labels):
                res = ode.integrate_log_ode(
                    lambda W, _mu=float(mu): ising.exact_path_g(W, beta, gamma, kappa, alpha_self, _mu),
                    u0,
                    tau_max=tau_max_fss,
                    chunk_tau=(150.0, 300.0, 600.0),
                    rtol=1e-7,
                    atol=1e-9,
                    theta_active=1e-4,
                    g_tol=1e-6,
                    g_inact_tol=1e-6,
                )
                if res.converged:
                    n_conv += 1
                    act = res.W > 1e-4
                    st = ode.path_cluster_stats(act)
                    is_mm = ode.is_maximal_matching(n_verts, edges, act)
                    is_pm = is_mm and (int(st["n_isolated"]) == 0)
                    if is_mm:
                        n_mm += 1
                    if is_pm:
                        n_pm += 1
                    p_cuts.append(float(st["p_cut"]))
                    mean_ls.append(float(st["mean_L_active"]))
                    smax_fs.append(float(st["S_max_frac"]))
                    u_fracs.append(float(st["u_frac"]))
                    c_bars.append(float(np.mean(np.tanh(beta * res.W))))
                    ens_rows[lab].append(
                        {
                            "is_mm": 1.0 if is_mm else 0.0,
                            "is_pm": 1.0 if is_pm else 0.0,
                            "p_cut": float(st["p_cut"]),
                            "mean_L_active": float(st["mean_L_active"]),
                            "S_max_frac": float(st["S_max_frac"]),
                            "u_frac": float(st["u_frac"]),
                        }
                    )

            by_ens: dict[str, Any] = {}
            for k_e, lab in enumerate(ENSEMBLE_NAMES):
                rows = ens_rows[lab]
                nt = ens_totals[lab]
                nc = len(rows)
                cf = (nc / nt) if nt > 0 else float("nan")
                by_ens_conv[i_n, j_m, k_e] = cf
                if nc > 0:
                    ep_m, ep_s = _mean_sem([r["p_cut"] for r in rows])
                    el_m, _ = _mean_sem([r["mean_L_active"] for r in rows])
                    es_m, _ = _mean_sem([r["S_max_frac"] for r in rows])
                    eu_m, _ = _mean_sem([r["u_frac"] for r in rows])
                    mm_f = float(np.mean([r["is_mm"] for r in rows]))
                    pm_f = float(np.mean([r["is_pm"] for r in rows]))
                    n_zero_cut = sum(1 for r in rows if r["p_cut"] == 0.0)
                    by_ens_pcut[i_n, j_m, k_e] = ep_m
                    by_ens_pcut_sem[i_n, j_m, k_e] = ep_s
                    by_ens_mean_L[i_n, j_m, k_e] = el_m
                    by_ens_smax_f[i_n, j_m, k_e] = es_m
                    by_ens_mm[i_n, j_m, k_e] = mm_f
                    by_ens_pm[i_n, j_m, k_e] = pm_f
                    by_ens[lab] = {
                        "n_total": nt,
                        "n_conv": nc,
                        "conv_frac": cf,
                        "zero_cut_count": n_zero_cut,
                        "mm_frac": mm_f,
                        "pm_frac": pm_f,
                        "p_cut_mean": ep_m,
                        "p_cut_sem": ep_s,
                        "mean_L_active_mean": el_m,
                        "S_max_frac_mean": es_m,
                        "u_frac_mean": eu_m,
                    }
                else:
                    by_ens[lab] = {"n_total": nt, "n_conv": 0, "conv_frac": 0.0}

            pc_m, pc_s = _mean_sem(p_cuts)
            ml_m, ml_s = _mean_sem(mean_ls)
            sm_m, sm_s = _mean_sem(smax_fs)
            uf_m, uf_s = _mean_sem(u_fracs)
            cb_m, cb_s = _mean_sem(c_bars)
            fss_results[key_n][f"{mu:.2f}"] = {
                "n_starts": n_starts,
                "conv_frac": n_conv / n_starts,
                "mm_frac": (n_mm / n_conv) if n_conv > 0 else float("nan"),
                "pm_frac": (n_pm / n_conv) if n_conv > 0 else float("nan"),
                "p_cut_mean": pc_m,
                "p_cut_sem": pc_s,
                "mean_L_active_mean": ml_m,
                "mean_L_active_sem": ml_s,
                "S_max_frac_mean": sm_m,
                "S_max_frac_sem": sm_s,
                "u_frac_mean": uf_m,
                "u_frac_sem": uf_s,
                "C_bar_mean": cb_m,
                "C_bar_sem": cb_s,
                "by_ensemble": by_ens,
            }
            print(
                f"    [exp03 FSS] P_{n_verts} mu={mu:.2f}: conv={n_conv}/{n_starts} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    # (c) Support-threshold sensitivity audit at mu = 0.10, kappa = 0.80, tau_max = 10000
    n_sens = 100 if quick else 500
    n_sens_starts = 6 if quick else 30
    tau_sens = 3000.0 if quick else 10000.0
    sens_results: dict[str, Any] = {}
    for alp in [0.4, 0.6, 0.9, 1.2]:
        u0_list, _ = _sample_three_ensembles(rng, n_sens - 1, n_sens_starts)
        n_conv = 0
        n_agree = 0
        n_mid_band = 0
        for u0 in u0_list:
            res = ode.integrate_log_ode(
                lambda W, _a=alp: ising.exact_path_g(W, beta, gamma, 0.80, _a, 0.10),
                u0,
                tau_max=tau_sens,
                chunk_tau=(200.0, 400.0, 800.0),
                rtol=1e-7,
                atol=1e-9,
                theta_active=1e-5,
                g_tol=1e-6,
                g_inact_tol=1e-6,
            )
            if res.converged:
                n_conv += 1
            m3 = res.W > 1e-3
            m4 = res.W > 1e-4
            m5 = res.W > 1e-5
            if np.array_equal(m3, m4) and np.array_equal(m4, m5):
                n_agree += 1
            else:
                n_mid_band += int(np.sum((res.W > 1e-5) & (res.W <= 1e-3)))
        sens_results[f"alp_{alp:.1f}"] = {
            "N": n_sens,
            "n_starts": n_sens_starts,
            "tau_max": tau_sens,
            "conv_frac": n_conv / n_sens_starts,
            "agree_1e3_1e4_1e5": n_agree / n_sens_starts,
            "total_edges_in_1e5_1e3_band": n_mid_band,
        }
        print(
            f"    [exp03 sens] alp={alp:.1f}: conv={n_conv}/{n_sens_starts}, "
            f"agree={n_agree}/{n_sens_starts} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    np.savez(
        output_dir / "data_exp03.npz",
        n_cycle=n_cyc,
        eps_seed=eps_seed,
        hold_tau=hold_tau,
        mu_mm=theory.mu_mm(beta, gamma, kappa, alpha_self),
        mu_bridge=theory.mu_bridge(beta, gamma, kappa, alpha_self),
        mu_peierls=theory.mu_peierls(beta, gamma, kappa, alpha_self),
        mu_vals=np.array(mu_vals, dtype=np.float64),
        fss_sizes=np.array([p[0] for p in fss_plan], dtype=np.int64),
        ensemble_names=np.array(ENSEMBLE_NAMES),
        by_ens_conv=by_ens_conv,
        by_ens_pcut=by_ens_pcut,
        by_ens_pcut_sem=by_ens_pcut_sem,
        by_ens_mean_L=by_ens_mean_L,
        by_ens_smax_f=by_ens_smax_f,
        by_ens_mm=by_ens_mm,
        by_ens_pm=by_ens_pm,
        **hyst,
    )

    return {
        "n_cycle_hysteresis": n_cyc,
        "hold_tau": hold_tau,
        "eps_seed": eps_seed,
        "hysteresis_switches": hyst_switches,
        "fss": fss_results,
        "threshold_sensitivity_mu010": sens_results,
        "elapsed_seconds": time.perf_counter() - t0,
    }
