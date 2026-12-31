"""Unified CLI runner for adaptive-ising-dimerization tests, experiments, and figures.
  python3 run.py --***
  ***:
  --test           : Run all pytest unit tests (tests/test_theory.py)
  --exp 1 (atlas      ): Connected graph atlas (2<=N<=7), KKT check, and N<=6 census
  --exp 2 (bistability): Exact thresholds, period-2 branch, Theorem 5, kappa-crossing, thermal table
  --exp 3 (hysteresis ): C_500 hysteresis, P_{500..8000} ensemble FSS, mu=0.10 threshold audit
  --exp 4 (greedy     ): Greedy matching selection (Theorem 8), Flory RSA limit, fixed-sigma scaling
  --exp 5 (diagnostics): Boundary fronts (mu=0.20), bistable threshold audit, Fig. 4(c) scaling
  --exp 6 (supplements): Exact verification of M1-M10 (shielding, two-leaf, triangle, SFT, Maxwell)
  --figures        : Regenerate Figures 1-4 in <outdir>/figures/
  --all            : Run pytest + all experiments (exp01..exp06)
"""

from __future__ import annotations

import argparse
import inspect
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy

import make_figures
from experiments import (
    exp01_atlas_and_census,
    exp02_bistability_theory,
    exp03_hysteresis_and_fss,
    exp04_greedy_and_rsa,
    exp05_diagnostics,
    exp06_supplements_verify,
)

EXP_CATALOG: dict[int, tuple[str, str]] = {
    1: ("atlas", "Connected graph atlas (2<=N<=7), KKT check, and N<=6 census"),
    2: ("bistability", "Exact thresholds, period-2 branch, Theorem 5, kappa-crossing, thermal table"),
    3: ("hysteresis", "C_500 hysteresis, P_{500..8000} ensemble FSS, mu=0.10 threshold audit"),
    4: ("greedy", "Greedy matching selection (Theorem 8), Flory RSA limit, fixed-sigma scaling"),
    5: ("diagnostics", "Boundary fronts (mu=0.20), bistable threshold audit, Fig. 4(c) scaling"),
    6: ("supplements", "Exact verification of M1-M10 (shielding, two-leaf, triangle, SFT, Maxwell)"),
}

EXP_ALIASES: dict[str, int] = {
    **{str(k): k for k in EXP_CATALOG},
    **{f"exp{k}": k for k in EXP_CATALOG},
    **{f"exp0{k}": k for k in EXP_CATALOG},
    **{slug: k for k, (slug, _) in EXP_CATALOG.items()},
    "triangle": 6,
    "maxwell": 6,
    "sft": 6,
    "m1_m10": 6,
    "rsa": 4,
    "fss": 3,
}


def _log(msg: str, log_path: Path) -> None:
    print(msg, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def _parse_exp_tokens(tokens: list[str]) -> list[int]:
    out: set[int] = set()
    for raw in tokens:
        tok = raw.strip().lower()
        if tok == "all":
            return sorted(EXP_CATALOG.keys())
        if tok not in EXP_ALIASES:
            valid = ", ".join(f"{k}/{slug}" for k, (slug, _) in EXP_CATALOG.items())
            raise argparse.ArgumentTypeError(f"Unknown experiment '{raw}'. Valid options: {valid}, all.")
        out.add(EXP_ALIASES[tok])
    return sorted(out)


def _run_tests(log_path: Path) -> int:
    repo_root = Path(__file__).resolve().parent
    _log("[tests] Running pytest -v...", log_path)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.stdout.strip():
        for line in proc.stdout.rstrip().splitlines():
            _log(f"  {line}", log_path)
    if proc.stderr.strip():
        for line in proc.stderr.rstrip().splitlines():
            _log(f"  [stderr] {line}", log_path)
    _log(f"[tests] exit_code={proc.returncode}", log_path)
    return proc.returncode


def _print_catalog() -> None:
    print("Available targets:")
    print("  --test           : Run all pytest unit tests (tests/test_theory.py)")
    for k, (slug, desc) in EXP_CATALOG.items():
        print(f"  --exp {k} ({slug:11s}): {desc}")
    print("  --figures        : Regenerate Figures 1-4 in <outdir>/figures/")
    print("  --all            : Run pytest + all experiments (exp01..exp06)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified runner for adaptive-ising-dimerization tests, experiments, and figures.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--list", action="store_true", help="List available tests/experiments and exit.")
    parser.add_argument("--all", action="store_true", help="Run pytest and all experiments (exp01..exp06).")
    parser.add_argument(
        "--exp",
        type=str,
        nargs="+",
        metavar="TARGET",
        help="Experiments to run by ID or name (e.g. --exp 6, --exp 3 4, --exp supplements).",
    )
    parser.add_argument("--test", action="store_true", help="Run pytest unit tests (-v).")
    parser.add_argument("--skip-tests", action="store_true", help="Skip pytest when running --all.")
    parser.add_argument("--figures", action="store_true", help="Generate Figures 1-4 via make_figures.py.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke-test sizes.")
    parser.add_argument("--fresh-log", action="store_true", help="Truncate <outdir>/run.log before starting.")
    parser.add_argument("--outdir", type=str, default="outputs", help="Output directory (default: outputs).")
    args = parser.parse_args()

    if args.list:
        _print_catalog()
        return

    try:
        parsed_exps = _parse_exp_tokens(args.exp) if args.exp else []
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    default_all = (not args.exp) and (not args.test) and (not args.figures)
    do_all = args.all or default_all
    run_tests_flag = (args.test or do_all) and (not args.skip_tests)
    selected = sorted(EXP_CATALOG.keys()) if do_all else parsed_exps

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / "run.log"
    summary_path = outdir / "summary.json"
    if args.fresh_log and log_path.exists():
        log_path.unlink()

    summary: dict[str, Any] = {}
    if summary_path.exists() and summary_path.stat().st_size > 0:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    t_all = time.perf_counter()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _log(
        f"=== RUN start [{stamp}] | tests={run_tests_flag} | quick={args.quick} | "
        f"exps={selected} | figures={args.figures} | "
        f"Python {platform.python_version()} | NumPy {np.__version__} | SciPy {scipy.__version__} ===",
        log_path,
    )
    summary["last_run_meta"] = {
        "timestamp_utc": stamp,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "quick": args.quick,
        "tests_requested": run_tests_flag,
        "experiments_requested": selected,
        "figures_requested": args.figures,
    }

    if not run_tests_flag and not selected and not args.figures:
        _log("[warn] Nothing selected to run.", log_path)
        return

    if run_tests_flag:
        rc = _run_tests(log_path)
        summary["last_run_meta"]["pytest_exit_code"] = rc
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if rc != 0:
            _log(f"=== ABORTED: tests failed with exit_code={rc} ===", log_path)
            sys.exit(rc)

    if 1 in selected:
        _log("[exp01] Atlas KKT (2<=N<=7) & N<=6 census...", log_path)
        res = exp01_atlas_and_census.run(quick=args.quick)
        res["quick"] = args.quick
        summary["exp01"] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _log(
            f"  counts={res['counts']} total={res['total_graphs']} sum_MM={res['total_mm']} pm={res['has_pm']} | "
            f"rescued={res['rescued_checks']} (mism={res['rescued_mismatches']}) | "
            f"eternal={res['eternal_trap_checks']} (mism={res['eternal_trap_mismatches']}) | "
            f"nx={res['nx_audit_done']} pairs={res['nx_pairs']} ({res['nx_seconds']:.2f}s) | "
            f"elapsed={res['elapsed_seconds']:.2f}s",
            log_path,
        )
        for lab, cdata in res["census"].items():
            _log(
                f"  census[{lab}]: kap={cdata['kappa']:.2f} alp={cdata['alpha_self']:.2f} "
                f"conv_min={cdata['min_conv_frac']:.3f} mean_MM={cdata['mean_mm_frac']:.3f} "
                f"pure_MM={cdata['pure_mm_graphs']}/{cdata['n_graphs']} "
                f"has_nonMM={cdata['has_nonmm_graphs']} nonMM_<L>={cdata['mean_nonmm_cluster_L']:.2f}",
                log_path,
            )

    if 2 in selected:
        _log("[exp02] Exact thresholds, period-2, Theorem 5, kappa-crossing, thermal table...", log_path)
        res = exp02_bistability_theory.run(outdir, quick=args.quick)
        res["quick"] = args.quick
        summary["exp02"] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _log(
            f"  mu_mm={res['mu_mm']:.6f} mu_P={res['mu_peierls']:.6f} mu_br={res['mu_bridge']:.6f} "
            f"w_P={res['w_P']:.6f} C_PF={res['C_PF']:.6f} (rel_err={res['C_PF_rel_err']:.2e}) | "
            f"kap_cross(c=2)={res['kappa_cross_c2']:.6f} mu_P(k=0)={res['mu_P_kap0_c2']:.6f} "
            f"mu_P(k=1)={res['mu_P_kap1_c2']:.6f} neg_mu_P(c=10)={res['neg_mu_P_c10']:.6f}",
            log_path,
        )
        _log(
            f"  det_err={res['max_det_identity_err']:.2e} | Thm5_min_gap={res['thm_A_min_gap_grid']:.6f} "
            f"any_fold={res['any_fold']} any_stable_p2={res['any_stable_p2']} | elapsed={res['elapsed_seconds']:.2f}s",
            log_path,
        )
        for trow in res["thermal"]:
            _log(
                f"  thermal[T={trow['T']:4.1f}]: mu_mm={trow['mu_mm']:.6f} "
                f"mu_P={trow['mu_peierls']:.6f} mu_br={trow['mu_bridge']:.6f}",
                log_path,
            )

    if 3 in selected:
        _log("[exp03] C_500 hysteresis, P_N ensemble FSS, mu=0.10 threshold audit...", log_path)
        res = exp03_hysteresis_and_fss.run(outdir, quick=args.quick)
        res["quick"] = args.quick
        summary["exp03"] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _log(f"  hysteresis switches (C_{res['n_cycle_hysteresis']}): {res['hysteresis_switches']}", log_path)
        for n_key, mu_dict in res["fss"].items():
            for mu_key, row in mu_dict.items():
                _log(
                    f"  FSS {n_key} mu={mu_key}: conv={row['conv_frac']:.3f} MM={row['mm_frac']:.3f} "
                    f"PM={row['pm_frac']:.3f} p_cut={row['p_cut_mean']:.4f}+/-{row['p_cut_sem']:.4f} "
                    f"<L>={row['mean_L_active_mean']:.2f} Smax/N={row['S_max_frac_mean']:.4f} "
                    f"u={row['u_frac_mean']:.4f}",
                    log_path,
                )
                for ens_name, er in row["by_ensemble"].items():
                    if er["n_conv"] > 0:
                        _log(
                            f"    [{ens_name:10s}] conv={er['n_conv']}/{er['n_total']} zero_cut={er['zero_cut_count']} "
                            f"MM={er['mm_frac']:.3f} PM={er['pm_frac']:.3f} "
                            f"p_cut={er['p_cut_mean']:.4f}+/-{er['p_cut_sem']:.4f} "
                            f"<L>={er['mean_L_active_mean']:.2f} Smax/N={er['S_max_frac_mean']:.4f} "
                            f"u={er['u_frac_mean']:.4f}",
                            log_path,
                        )
                    else:
                        _log(f"    [{ens_name:10s}] conv=0/{er['n_total']}", log_path)
        for ak, sr in res["threshold_sensitivity_mu010"].items():
            _log(
                f"  sens mu=0.10 {ak} (N={sr['N']}, tau_max={sr['tau_max']:.0f}): "
                f"conv={sr['conv_frac']:.3f} agree={sr['agree_1e3_1e4_1e5']:.3f} "
                f"mid_band_edges={sr['total_edges_in_1e5_1e3_band']}",
                log_path,
            )
        _log(f"  elapsed={res['elapsed_seconds']:.2f}s", log_path)

    if 4 in selected:
        _log("[exp04] Theorem 8 greedy selection, Flory RSA crossover, fixed-sigma scaling...", log_path)
        res = exp04_greedy_and_rsa.run(outdir, quick=args.quick)
        res["quick"] = args.quick
        summary["exp04"] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _log(
            f"  lambda0_trap(mu=0.10)={res['lambda0_trap_mu010']:.6f} "
            f"lambda0_selfsat(mu=0.10)={res['lambda0_resc_mu010']:.6f} | "
            f"u_Flory={res['u_flory']:.6f} u_Padovan={res['u_padovan']:.6f}",
            log_path,
        )
        for gk, gdata in res["greedy"].items():
            for r in gdata["rows"]:
                _log(
                    f"  greedy[{gk:11s}] sigma={r['sigma']:5.1f}: conv={r['conv_frac']:.3f} "
                    f"mm={r['mm_frac']:.3f} exact={r['greedy_frac']:.3f} "
                    f"u={r['u_mean']:.4f}+/-{r['u_sem']:.4f}",
                    log_path,
                )
        for rk, rows in res["rsa"].items():
            for r in rows:
                _log(
                    f"  RSA[{rk:6s}] sigma={r['sigma']:5.2f}: conv={r['conv_frac']:.3f} "
                    f"mm={r['mm_frac']:.3f} u_conv={r['u_mean']:.4f}+/-{r['u_sem']:.4f} "
                    f"u_all={r['u_all_provisional']:.4f}",
                    log_path,
                )
        for sk, rows in res["length_scaling_sigma1"].items():
            for r in rows:
                _log(
                    f"  scale_sig1[{sk:7s}] N={r['N']:3d}: conv={r['conv_frac']:.3f} "
                    f"mm={r['mm_frac']:.3f} u={r['u_mean']:.4f}+/-{r['u_sem']:.4f}",
                    log_path,
                )
        _log(f"  elapsed={res['elapsed_seconds']:.2f}s", log_path)

    if 5 in selected:
        _log("[exp05] Boundary fronts (mu=0.20), bistable threshold audit, Fig. 4(c) scaling...", log_path)
        res = exp05_diagnostics.run(outdir, quick=args.quick)
        res["quick"] = args.quick
        summary["exp05"] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        bf = res["boundary_front"]
        for label, rows in bf.items():
            if label in ("front_track", "front_speed_est"):
                continue
            for r in rows:
                _log(
                    f"  front_test[{label:5s} s={r['seed']}]: conv={r['converged']} tau={r['tau']:.0f} "
                    f"p_cut={r['p_cut']:.4f} amp={r['amp']:.4f} consec_cuts={r['consec_cuts']}",
                    log_path,
                )
        _log(f"  front_speed_est(P_500, mu=0.20)={bf.get('front_speed_est', float('nan')):.5f} bonds/tau", log_path)
        for ft in bf.get("front_track", []):
            _log(
                f"    tau={ft['tau']:6.0f} | left={ft['left_front']:3d} right={ft['right_front']:3d} "
                f"max_alt={ft['max_alt']:.4f} p_cut={ft['p_cut']:.4f}",
                log_path,
            )
        for mu_k, ar in res["bistable_threshold_audit"].items():
            _log(
                f"  bistable_audit[mu={mu_k}]: conv={ar['n_conv']}/{ar['n_runs']} "
                f"agree={ar['agree_all']}/{ar['n_conv']} mid_band_edges={ar['mid_band_edges']}",
                log_path,
            )
        for tag, rows in res["fig4c"].items():
            for r in rows:
                _log(
                    f"  fig4c[{tag:13s} N={r['N']:3d}]: conv={r['conv']:.3f} mm={r['mm']:.3f} "
                    f"exact={r['exact']:.3f} ov={r['ov']:.3f} rec={r['rec']:.3f} u={r['u']:.4f}",
                    log_path,
                )
        _log(f"  elapsed={res['elapsed_seconds']:.2f}s", log_path)

    if 6 in selected:
        _log("[exp06] Exact verification of M1-M10 (shielding, two-leaf, triangle, SFT, k=0 Maxwell)...", log_path)
        res = exp06_supplements_verify.run(outdir, quick=args.quick)
        res["quick"] = args.quick
        summary["exp06"] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        m1 = res["m1_shielding"]
        _log(
            f"  M1(Lemma 2): mu_mm_res={m1['mu_mm_neutral_g_res']:.2e} "
            f"neutral_drift/(beta*Wf)={m1['neutral_drift_over_beta_Wf']:.6f} "
            f"wf_grew={m1['neutral_wf_grew']} c3_shield_err={m1['c3_shielding_err']:.2e}",
            log_path,
        )
        for k2l, v2l in res["m2_two_leaf"].items():
            _log(
                f"  M2[{k2l:20s}]: w_leaf={v2l['w_leaf']:.6f} diff={v2l['leaf_diff']:.2e} "
                f"K_i={v2l['K_i']:.6f} lam={v2l['lambda_ana']:.6f} (lb={v2l['lower_bound']:.6f}) "
                f"fd_resid={v2l['eigvec_resid']:.2e}",
                log_path,
            )
        m3 = res["m3_triangle"]
        _log(
            f"  M3(Theorem 3): x_tri={m3['canonical_x_tri']:.6f} mu_tri={m3['canonical_mu_tri']:.6f} "
            f"basin_ok={m3['basin_witness_converged']} | bdy(a+3k=1): mu_tri={m3['bdy_a3k1_mu_tri']:.6f} "
            f"lam_f={m3['bdy_a3k1_lam_f']:.6f} | outside(a+3k=1.1,mu=30): lam_f={m3['outside_a3k11_lam_f']:.6f}",
            log_path,
        )
        for mk, mc in m3["mu_checks"].items():
            _log(
                f"    M3[C3+K1 mu={mk}]: x={mc['x']:.6f} sym={mc['lambda_sym']:.6f} "
                f"asym={mc['lambda_asym']:.6f} lam_f={mc['lambda_f_free']:.6f} "
                f"fd_err={mc['max_eig_fd_err']:.2e} stable={mc['hurwitz_stable']}",
                log_path,
            )
        _log(
            f"    M3_thermal: lowT(beta=10)_mu_tri={m3['low_T_beta10_mu_tri']:.6f} "
            f"highT(gt=100) x_tri={m3['high_T_gt100_x_tri']:.6f} x_inv={m3['high_T_gt100_x_inv']:.6f} "
            f"lam_f(xt)={m3['high_T_gt100_lam_f_at_xt']:.4f} lam_f(inv+)={m3['high_T_gt100_lam_f_past_inv']:.4f} | "
            f"x_inf={m3['x_inf_020_025']:.6f} T1000_T2={m3['T1000_ratio_T2']:.6f} T1000_T23={m3['T1000_ratio_T23']:.6f} | "
            f"grid(min_xt={m3['grid_min_x_tri']:.4f}, min_mt={m3['grid_min_mu_tri']:.4f}, max_mu<=0.6={m3['grid_max_mu_le_06']:.4f})",
            log_path,
        )
        m4 = res["m4_subshift"]
        _log(
            f"  M4(Prop 4): M5_min={m4['M5_min']} h_top={m4['h_top']:.6f} "
            f"u_Parry={m4['u_parry']:.6f} u_Padovan={m4['u_padovan']:.6f} u_Flory={m4['u_flory']:.6f} "
            f"gap={m4['parry_minus_flory']:.6f} beatty_err={m4['beatty_max_err']:.2e}",
            log_path,
        )
        m67 = res["m6_m7_k0_mono"]
        _log(
            f"  M6-M7(Prop 5): h3_fd_err={m67['h3_fd_err_at_1']:.2e} max_dz1={m67['max_dz1_dz2']:.6f} "
            f"max_dmu2={m67['max_dmu2_dz2']:.6f} min(d2-d1)={m67['min_d2_minus_d1']:.6f} "
            f"deriv_err={m67['max_deriv_match_err']:.2e} mu_P(a=100)={m67['mu_P_alpha100']:.6f}",
            log_path,
        )
        m8 = res["m8_m10_maxwell"]
        _log(
            f"  M8-M10(Thm 6): mu_P={m8['mu_P_1102']:.6f} mu_M={m8['mu_M_1102']:.8f} "
            f"mu_br={m8['mu_bridge_1102']:.6f} delta(mu_M)={m8['delta_at_mu_M']:.2e} "
            f"dDelta_err={m8['dDelta_dmu_err']:.2e} min_E={m8['min_E_on_Q_mu035']:.2e} "
            f"coex_max={m8['mu_coex_upper_1102']:.6f} mu_M(a=100)={m8['mu_M_alpha100_neg']:.6f}",
            log_path,
        )
        for muk, sr in m8["halfchain_sims"].items():
            _log(
                f"    halfchain[{muk}]: conv={sr['converged']} tau={sr['tau']:.0f} u={sr['u_root']:.6f} "
                f"V_head={[round(v, 5) for v in sr['V_head']]} tail_dev={sr['tail_max_dev_from_u']:.2e} "
                f"cuts={sr['n_cuts']} alt_ok={sr['alt_ok']} max_eig_Jw={sr['max_eig_Jw']:.2e}",
                log_path,
            )
        _log(
            f"    coex(mu=0.45): lam_interface={m8['coex_mu045_lam_interface']:.6f} "
            f"bound={m8['coex_mu045_bound']:.6f} max_typeI_g={m8.get('coex_mu045_max_typeI', float('nan')):.6f} | "
            f"elapsed={res['elapsed_seconds']:.2f}s",
            log_path,
        )

    if args.figures:
        _log("[figures] Generating Figures 1-4...", log_path)
        if "outdir" in inspect.signature(make_figures.main).parameters:
            make_figures.main(outdir=outdir)
        else:
            make_figures.main()
        _log(f"  saved Figures 1-4 in {outdir / 'figures'}", log_path)

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _log(f"=== RUN done in {time.perf_counter() - t_all:.2f}s ===", log_path)


if __name__ == "__main__":
    main()
