"""Exp 02: Exact thresholds, period-2 separatrix, Theorem A, and kappa-crossing (Fig. 2)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any
import numpy as np

from core import ising, ode, theory


def run(output_dir: Path, quick: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    beta, gamma, kappa, alpha_self = 1.0, 1.0, 0.8, 1.2
    c, _, _ = theory.params_effective(gamma, kappa, alpha_self)

    m_mm = theory.mu_mm(beta, gamma, kappa, alpha_self)
    m_br = theory.mu_bridge(beta, gamma, kappa, alpha_self)
    m_p = theory.mu_peierls(beta, gamma, kappa, alpha_self)
    w_p = theory.w_peierls_dimless(beta, gamma, kappa, alpha_self)
    c_pf = theory.chain_pitchfork_coeff(beta, gamma, kappa, alpha_self)

    # Fig. 2(a): Leading inactive growth rate on C_6 and C_4 + K_1
    mu_sweep = np.linspace(0.0, 0.90, 91 if quick else 181)
    c6_s = ising.Exact2NSolver(6, ode.cycle_edges(6))
    c4k1_edges = ode.cycle_edges(4)  # vertex 4 is isolated K_1
    c4k1_s = ising.Exact2NSolver(5, c4k1_edges)

    c6_nonmax_mask = np.array([True, False, False, False, False, False])
    c6_nonpm_mask = np.array([True, False, False, True, False, False])
    c6_pm_mask = np.array([True, False, True, False, True, False])
    c4k1_mm_mask = np.array([True, False, True, False])

    c6_nonmax_g = np.empty_like(mu_sweep)
    c6_nonpm_g = np.empty_like(mu_sweep)
    c6_pm_g = np.empty_like(mu_sweep)
    c4k1_mm_g = np.empty_like(mu_sweep)
    for idx, mu in enumerate(mu_sweep):
        ys = theory.y_star(float(mu), c, beta)
        c6_nonmax_g[idx] = float(np.max(c6_s.g(np.where(c6_nonmax_mask, ys, 0.0), beta, gamma, kappa, alpha_self, float(mu))[~c6_nonmax_mask]))
        c6_nonpm_g[idx] = float(np.max(c6_s.g(np.where(c6_nonpm_mask, ys, 0.0), beta, gamma, kappa, alpha_self, float(mu))[~c6_nonpm_mask]))
        c6_pm_g[idx] = float(np.max(c6_s.g(np.where(c6_pm_mask, ys, 0.0), beta, gamma, kappa, alpha_self, float(mu))[~c6_pm_mask]))
        c4k1_mm_g[idx] = float(np.max(c4k1_s.g(np.where(c4k1_mm_mask, ys, 0.0), beta, gamma, kappa, alpha_self, float(mu))[~c4k1_mm_mask]))

    # Fig. 2(b): Global period-2 continuation curve and determinant identity
    p2_pts = theory.period2_curve(120 if quick else 300, beta, gamma, kappa, alpha_self, eps_end=5e-4)
    p2_w2 = np.array([pt.w2 for pt in p2_pts])
    p2_w1 = np.array([pt.w1 for pt in p2_pts])
    p2_mu2 = np.array([pt.mu2 for pt in p2_pts])
    p2_det = np.array([pt.det_J2_0 for pt in p2_pts])
    p2_det_rhs = np.array([pt.det_rhs for pt in p2_pts])
    p2_lam_plus = np.array([pt.lambda_plus_0 for pt in p2_pts])
    max_det_err = float(np.max(np.abs(p2_det - p2_det_rhs)))

    # Fig. 2(c): Fixed c = 2.0, gamma = 1.0 sweep across kappa in [0, 1]
    kap_grid = np.linspace(0.0, 1.0, 101)
    mu_p_kap = np.array([theory.mu_peierls(1.0, 1.0, float(k), 2.0 - float(k)) for k in kap_grid])
    mu_mm_const = np.full_like(kap_grid, m_mm)
    mu_br_const = np.full_like(kap_grid, m_br)
    mu_p0 = theory.mu_peierls(1.0, 1.0, 0.0, 2.0)
    kappa_cross = (m_mm - mu_p0) / (2.0 * gamma * (w_p * math.tanh(w_p)) ** 2)

    # Check Theorem A + period-2 properties across (A_br, kappa) grid
    thm_a_min_gap = math.inf
    any_fold = False
    any_stable_p2 = False
    for A_br in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
        for kap in [0.0, 0.5, 0.8, 1.0]:
            alp = A_br + (1.0 - kap)
            mp = theory.mu_peierls(1.0, 1.0, kap, alp)
            mb = theory.mu_bridge(1.0, 1.0, kap, alp)
            thm_a_min_gap = min(thm_a_min_gap, mb - mp)
            pts = theory.period2_curve(80, 1.0, 1.0, kap, alp, eps_end=1e-3)
            if any(pt.mu2_prime >= 0.0 for pt in pts):
                any_fold = True
            if any(pt.lambda_plus_0 <= 0.0 for pt in pts):
                any_stable_p2 = True

    # Thermal melting table (fixed gamma=1, kappa=0.8, alpha_self=1.2)
    t_vals = [0.2, 0.5, 1.0, 2.0, 4.0]
    thermal = [
        {
            "T": T,
            "mu_mm": theory.mu_mm(1.0 / T, 1.0, 0.8, 1.2),
            "mu_bridge": theory.mu_bridge(1.0 / T, 1.0, 0.8, 1.2),
            "mu_peierls": theory.mu_peierls(1.0 / T, 1.0, 0.8, 1.2),
        }
        for T in t_vals
    ]

    # C_PF finite-difference check at canonical parameters
    pt_near = theory.period2_point(w_p - 1e-3, beta, gamma, kappa, alpha_self)
    eps_near = 0.5 * (pt_near.w1 - pt_near.w2)
    c_pf_fd = (pt_near.mu2 - m_p) / (eps_near * eps_near)
    c_pf_rel_err = abs(c_pf_fd - c_pf) / abs(c_pf)

    np.savez(
        output_dir / "data_exp02.npz",
        mu_sweep=mu_sweep,
        c6_nonmax_g=c6_nonmax_g,
        c6_nonpm_g=c6_nonpm_g,
        c6_pm_g=c6_pm_g,
        c4k1_mm_g=c4k1_mm_g,
        p2_w2=p2_w2,
        p2_w1=p2_w1,
        p2_mu2=p2_mu2,
        p2_det=p2_det,
        p2_lam_plus=p2_lam_plus,
        kap_grid=kap_grid,
        mu_p_kap=mu_p_kap,
        mu_mm_const=mu_mm_const,
        mu_br_const=mu_br_const,
        mu_mm=m_mm,
        mu_bridge=m_br,
        mu_peierls=m_p,
        kappa_cross=kappa_cross,
    )

    return {
        "mu_mm": m_mm,
        "mu_bridge": m_br,
        "mu_peierls": m_p,
        "w_P": w_p,
        "mu_P_kap0_c2": mu_p0,
        "mu_P_kap1_c2": theory.mu_peierls(1.0, 1.0, 1.0, 1.0),
        "kappa_cross_c2": kappa_cross,
        "C_PF": c_pf,
        "C_PF_rel_err": c_pf_rel_err,
        "max_det_identity_err": max_det_err,
        "thm_A_min_gap_grid": thm_a_min_gap,
        "any_fold": any_fold,
        "any_stable_p2": any_stable_p2,
        "neg_mu_P_c10": theory.mu_peierls(1.0, 1.0, 0.0, 10.0),
        "thermal": thermal,
        "elapsed_seconds": time.perf_counter() - t0,
    }
