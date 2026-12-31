"""Supplementary diagnostics harmonized with core/:
1. Boundary-front tests on C_500, P_500, P_501 at mu = 0.20 (Near-homog).
2. Support-threshold sensitivity audit inside bistable window (P_500, mu = 0.25, 0.35).
3. Fixed-sigma length scaling for Fig. 4(c): exact greedy, edgewise overlap, MM share.

Saves outputs/data_exp05_front.npz and outputs/data_exp05_fig4c.npz (used by make_figures.py).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from core import ising, ode


def _weights_from_log(u: np.ndarray) -> np.ndarray:
    return ode._safe_exp_weights(u)


def _run_fig4c_test(outdir: Path, quick: bool = False) -> dict[str, Any]:
    print("\n=== [exp05.3] Fig. 4(c): exact greedy, edgewise overlap & MM share vs N ===")
    rng = np.random.default_rng(20261226)
    sizes = [10, 20, 30] if quick else [10, 20, 30, 50, 100, 200]
    n_draws = 15 if quick else 100
    configs = [
        ("trap", 0.20, 0.0, [1.0, 5.0]),
        ("selfsat", 0.80, 1.2, [1.0, 5.0]),
    ]
    save_dict: dict[str, np.ndarray] = {"sizes": np.array(sizes)}
    summary_rows: dict[str, list[dict[str, float]]] = {}

    for name, kappa, alpha_self, sigmas in configs:
        g_fn = lambda w, k=kappa, a=alpha_self: ising.exact_path_g(w, 1.0, 1.0, k, a, 0.10)
        for sig in sigmas:
            exact_arr, ov_arr, rec_arr, mm_arr, conv_arr, u_arr = [], [], [], [], [], []
            rows: list[dict[str, float]] = []
            for n_v in sizes:
                m = n_v - 1
                edges = ode.path_edges(n_v)
                n_conv = n_exact = n_mm = 0
                ov_sum = rec_sum = u_sum = 0.0
                for _ in range(n_draws):
                    x = rng.uniform(0.0, 1.0, size=m)
                    u0 = -sig * x
                    gm = ode.greedy_matching(n_v, edges, x)
                    res = ode.integrate_log_ode(
                        g_fn,
                        u0,
                        tau_max=5000.0,
                        chunk_tau=(250.0, 250.0, 500.0, 500.0, 3500.0),
                        theta_active=1e-5,
                        rtol=1e-8,
                        atol=1e-10,
                    )
                    if not res.converged:
                        continue
                    n_conv += 1
                    act = res.W > 1e-4
                    if ode.is_maximal_matching(n_v, edges, act):
                        n_mm += 1
                    if np.array_equal(act, gm):
                        n_exact += 1
                    ov_sum += float(np.mean(act == gm))
                    rec_sum += float(np.sum(act & gm) / np.sum(gm))
                    u_sum += float((n_v - 2 * np.sum(act)) / n_v)

                conv = n_conv / n_draws
                ex = n_exact / n_conv if n_conv else float("nan")
                ov = ov_sum / n_conv if n_conv else float("nan")
                rec = rec_sum / n_conv if n_conv else float("nan")
                mm = n_mm / n_conv if n_conv else float("nan")
                u_m = u_sum / n_conv if n_conv else float("nan")
                exact_arr.append(ex)
                ov_arr.append(ov)
                rec_arr.append(rec)
                mm_arr.append(mm)
                conv_arr.append(conv)
                u_arr.append(u_m)
                rows.append({"N": n_v, "conv": conv, "mm": mm, "exact": ex, "ov": ov, "rec": rec, "u": u_m})
                print(
                    f"  [{name:7s} sig={sig:3.1f} N={n_v:3d}] "
                    f"conv={conv:.3f} | MM={mm:.3f} | exact={ex:.3f} | "
                    f"ov={ov:.3f} | rec={rec:.3f} | u={u_m:.4f}"
                )
            tag = f"{name}_sig{int(round(sig))}"
            save_dict[f"{tag}_exact"] = np.array(exact_arr)
            save_dict[f"{tag}_ov"] = np.array(ov_arr)
            save_dict[f"{tag}_rec"] = np.array(rec_arr)
            save_dict[f"{tag}_mm"] = np.array(mm_arr)
            save_dict[f"{tag}_conv"] = np.array(conv_arr)
            save_dict[f"{tag}_u"] = np.array(u_arr)
            summary_rows[tag] = rows

    np.savez(outdir / "data_exp05_fig4c.npz", **save_dict)
    return summary_rows


def _run_boundary_front_test(outdir: Path, quick: bool = False) -> dict[str, Any]:
    print("\n=== [exp05.1] Boundary-front test: Near-homog at mu=0.20 ===")
    rng = np.random.default_rng(4242)
    gamma, kappa, alpha_self, mu = 1.0, 0.8, 1.2, 0.20
    n_main = 100 if quick else 500
    n_seeds = 1 if quick else 3
    tau_max = 1500.0 if quick else 8000.0
    cases = [
        (f"C_{n_main}", "cycle", n_main),
        (f"P_{n_main}", "path", n_main),
        (f"P_{n_main + 1}", "path", n_main + 1),
    ]
    results: dict[str, list[dict[str, Any]]] = {}
    for label, kind, n_v in cases:
        m = n_v if kind == "cycle" else n_v - 1
        g_fn = (
            (lambda w: ising.exact_cycle_g(w, 1.0, gamma, kappa, alpha_self, mu))
            if kind == "cycle"
            else (lambda w: ising.exact_path_g(w, 1.0, gamma, kappa, alpha_self, mu))
        )
        rows = []
        for seed_i in range(n_seeds):
            w0 = 0.5 * rng.uniform(0.85, 1.15, size=m)
            res = ode.integrate_log_ode(
                g_fn,
                np.log(w0),
                tau_max=tau_max,
                chunk_tau=(500.0, 1000.0, 1500.0, 2000.0, max(1.0, tau_max - 5000.0)),
                theta_active=1e-4,
                rtol=1e-7,
                atol=1e-9,
            )
            w = res.W
            p_cut = float(np.mean(w <= 1e-4))
            d_amp = float(np.mean(np.abs(np.diff(w))))
            consec_cuts = int(np.sum((w[:-1] <= 1e-4) & (w[1:] <= 1e-4))) if m > 1 else 0
            print(
                f"  [{label} s={seed_i}] conv={res.converged} tau={res.tau:.0f} "
                f"p_cut={p_cut:.4f} amp={d_amp:.4f} consec_cuts={consec_cuts}"
            )
            rows.append(
                {
                    "seed": seed_i,
                    "converged": bool(res.converged),
                    "tau": float(res.tau),
                    "p_cut": p_cut,
                    "amp": d_amp,
                    "consec_cuts": consec_cuts,
                }
            )
        results[label] = rows

    # Track spatiotemporal front propagation on one open even path
    rng_f = np.random.default_rng(7)
    u = np.log(0.5 * rng_f.uniform(0.85, 1.15, size=n_main - 1))
    g_p = lambda w: ising.exact_path_g(w, 1.0, gamma, kappa, alpha_self, mu)
    taus = [0.0, 200.0, 500.0, 1000.0] if quick else [0.0, 200.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4000.0]
    snaps = [_weights_from_log(u).copy()]
    for t0, t1 in zip(taus[:-1], taus[1:]):
        sol = solve_ivp(
            lambda _t, y: g_p(_weights_from_log(y)),
            (t0, t1),
            u,
            method="RK45",
            rtol=1e-7,
            atol=1e-9,
            max_step=25.0,
        )
        u = sol.y[:, -1]
        snaps.append(_weights_from_log(u).copy())
    np.savez(outdir / "data_exp05_front.npz", taus=np.array(taus), w_snaps=np.array(snaps))
    return results


def _run_bistable_threshold_audit(quick: bool = False) -> dict[str, dict[str, Any]]:
    print("\n=== [exp05.2] Support-threshold audit inside bistable window ===")
    rng = np.random.default_rng(12345)
    n_v = 100 if quick else 500
    per_ens = 2 if quick else 5
    n_runs = 3 * per_ens
    tau_max = 2000.0 if quick else 8000.0
    out: dict[str, dict[str, Any]] = {}
    for mu in (0.25, 0.35):
        g_fn = lambda w, mu=mu: ising.exact_path_g(w, 1.0, 1.0, 0.8, 1.2, mu)
        mid_total = agree_all = n_conv = 0
        for i in range(n_runs):
            if i < per_ens:
                w0 = rng.uniform(0.05, 1.2, size=n_v - 1)
            elif i < 2 * per_ens:
                w0 = np.exp(rng.uniform(np.log(0.01), np.log(1.5), size=n_v - 1))
            else:
                w0 = 0.5 * rng.uniform(0.85, 1.15, size=n_v - 1)
            res = ode.integrate_log_ode(
              g_fn,
              np.log(w0),
              tau_max=tau_max,
              chunk_tau=(250.0, 250.0, 500.0, 500.0, max(1.0, tau_max - 1500.0)),
              theta_active=1e-4,
              rtol=1e-7,
              atol=1e-9,
                      )
            if not res.converged:
                continue
            n_conv += 1
            w = res.W
            c3, c4, c5 = (w <= 1e-3), (w <= 1e-4), (w <= 1e-5)
            if np.array_equal(c3, c4) and np.array_equal(c4, c5):
                agree_all += 1
            mid_total += int(np.sum((w > 1e-5) & (w <= 1e-3)))
        out[f"{mu:.2f}"] = {
            "n_runs": n_runs,
            "n_conv": n_conv,
            "agree_all": agree_all,
            "mid_band_edges": mid_total,
        }
        print(f"  [mu={mu:.2f}] conv={n_conv}/{n_runs} | agree={agree_all}/{n_conv} | mid_band={mid_total}")
    return out


def _inspect_summary_json(outdir: Path) -> None:
    p = outdir / "summary.json"
    if not p.exists():
        return
    s = json.loads(p.read_text(encoding="utf-8"))
    if "exp03" in s and "threshold_sensitivity_mu010" in s["exp03"]:
        print(f"  [summary.json] exp03.threshold_sensitivity_mu010 keys: {list(s['exp03']['threshold_sensitivity_mu010'].keys())}")


def run(outdir: Path, quick: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    _inspect_summary_json(outdir)
    front = _run_boundary_front_test(outdir, quick=quick)
    audit = _run_bistable_threshold_audit(quick=quick)
    fig4c = _run_fig4c_test(outdir, quick=quick)
    return {
        "boundary_front": front,
        "bistable_threshold_audit": audit,
        "fig4c": fig4c,
        "elapsed_seconds": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    run(Path(__file__).resolve().parent.parent / "outputs", quick=False)
