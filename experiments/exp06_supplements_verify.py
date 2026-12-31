"""Exact numerical verification of supplementary results M1-M10:

- M1 (Lemma 2): Vertex shielding and neutral-boundary nonlinear growth on K_2 + K_1 and C_3 + K_1.
- M2 (Proposition 6): Exact two-leaf instability vs finite-difference Jacobian on
  K_{1,3}, K_{1,3} with inactive chord {l_1, l_2}, K_{1,3} inside host K_4, and K_{1,4} at c=gamma/2.
- M3 (Theorem 3): Dimer-triangle wedge W_tri, unique threshold (x_tri, mu_tri),
  Exact2NSolver checks on C_3 + K_1 at mu in {0.5, 1.0, 1.5}, positive-measure
  basin witness, boundary a + 3*kappa = 1, invasion contrast a + 3*kappa = 1.1,
  low-T (mu_tri < 0, stable at mu=0), high-T (gamma_tilde=100, T^2 & T^{2/3} scaling).
- M4 (Proposition 4): SFT M_Sigma^5 > 0, exact open-path counts a_2..a_20, Parry
  density pi_{00} = u_Padovan, and {10, 100} Beatty defect-density realization.
- M6-M7 (Lemma 5, Proposition 5): Complete monotonicity of h' and global kappa=0
  period-2 monotonicity (including mu_P < 0).
- M8-M10 (Lemma 6, Theorem 6): Exact Maxwell point mu_M (12 digits) at (1,1,0,2),
  dDelta/dmu = u - Y/2, E >= 0 on Q, open half-chain simulation below & above mu_M,
  and two-phase coexistence spectrum check at mu = 0.45.

Saves outputs/data_exp06.npz and returns JSON-serializable summary dict.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq, root

from core import ising, ode, theory


def _fd_jacobian(
    solver: ising.Exact2NSolver,
    W: np.ndarray,
    beta: float,
    gamma: float,
    kappa: float,
    alpha_self: float,
    mu: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Finite-difference Jacobian of F(W) = W * g(W) respecting W >= 0."""
    m = len(W)
    J = np.zeros((m, m), dtype=np.float64)
    f0 = W * solver.g(W, beta=beta, gamma=gamma, kappa=kappa, alpha_self=alpha_self, mu=mu)
    for j in range(m):
        Wp = W.copy()
        Wp[j] += eps
        fp = Wp * solver.g(Wp, beta=beta, gamma=gamma, kappa=kappa, alpha_self=alpha_self, mu=mu)
        if W[j] > eps:
            Wm = W.copy()
            Wm[j] -= eps
            fm = Wm * solver.g(Wm, beta=beta, gamma=gamma, kappa=kappa, alpha_self=alpha_self, mu=mu)
            J[:, j] = (fp - fm) / (2.0 * eps)
        else:
            J[:, j] = (fp - f0) / eps
    return J


def _verify_m1_shielding() -> dict[str, Any]:
    """Verify Lemma 2 (vertex shielding and neutral-boundary +beta*W_f^2 growth)."""
    beta, gamma = 1.2, 1.0
    # K_2 (active edge 0=(0,1)) + free vertex 2 via inactive edge 1=(1,2) at mu = mu_mm
    s_k2 = ising.Exact2NSolver(3, [(0, 1), (1, 2)])
    kap_s, alp_s = 0.8, 1.2
    m_mm = theory.mu_mm(beta, gamma, kap_s, alp_s)
    ys = theory.y_star(m_mm, gamma * kap_s + alp_s, beta)
    W_eq = np.array([ys, 0.0])
    g_eq = s_k2.g(W_eq, beta=beta, gamma=gamma, kappa=kap_s, alpha_self=alp_s, mu=m_mm)
    assert float(np.max(np.abs(g_eq))) < 1e-13

    # Integrate on the neutral boundary starting with tiny W_f
    res = ode.integrate_log_ode(
        lambda W: s_k2.g(W, beta=beta, gamma=gamma, kappa=kap_s, alpha_self=alp_s, mu=m_mm),
        np.array([math.log(ys), math.log(1e-4)]),
        tau_max=100.0,
        chunk_tau=(20.0, 40.0, 40.0),
        rtol=1e-11,
        atol=1e-13,
    )
    wf_test = 1e-5
    g_test = s_k2.g(np.array([ys, wf_test]), beta=beta, gamma=gamma, kappa=kap_s, alpha_self=alp_s, mu=m_mm)
    ratio = float(g_test[1] / (beta * wf_test))
    assert abs(ratio - 1.0) < 1e-2 and res.W[1] > 1e-4

    # Verify Eq. (eq:shielding) on C_3 + K_1 at a generic triangle equilibrium
    s_c3 = ising.Exact2NSolver(4, [(0, 1), (1, 2), (0, 2), (2, 3)])
    kap_t, alp_t = 0.20, 0.25
    x = theory.x_tri_star(1.5, beta=beta, gamma=gamma, kappa=kap_t, alpha_self=alp_t)
    w_tri = x / beta
    Q_u = 2.0 * w_tri * w_tri * (1.0 + theory.triangle_C(x))
    mu_c3 = theory.triangle_mu(x, kap_t, alp_t / gamma, gamma / (beta * beta))
    g_c3 = s_c3.g(np.array([w_tri, w_tri, w_tri, 0.0]), beta=beta, gamma=gamma, kappa=kap_t, alpha_self=alp_t, mu=mu_c3)
    lam_formula = mu_c3 - 0.5 * gamma * Q_u
    err = float(abs(g_c3[3] - lam_formula))
    assert err < 1e-13

    return {
        "mu_mm_neutral_g_res": float(np.max(np.abs(g_eq))),
        "neutral_drift_over_beta_Wf": ratio,
        "neutral_wf_grew": bool(res.W[1] > 1e-4),
        "c3_shielding_err": err,
    }


def _verify_m2_two_leaf() -> dict[str, Any]:
    """Verify Proposition 6 (exact two-leaf instability in the active subgraph)."""
    cases = [
        # (label, N, edges, active_mask, hub, e_leaf, f_leaf, beta, gamma, kappa, alpha_self, mu)
        ("K13_trap", 4, [(0, 1), (0, 2), (0, 3)], [True, True, True], 0, 1, 2, 1.1, 1.0, 0.20, 0.0, 0.10),
        (
            "K13_inactive_chord",
            4,
            [(0, 1), (0, 2), (0, 3), (2, 3)],
            [True, True, True, False],
            0, 1, 2, 1.0, 1.0, 0.20, 0.25, 0.50,
        ),
        (
            "K13_in_K4_host",
            4,
            [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
            [True, True, True, False, False, False],
            0, 1, 2, 1.0, 1.0, 0.20, 0.25, 0.30,
        ),
        (
            "K14_boundary_c05",
            5,
            [(0, 1), (0, 2), (0, 3), (0, 4)],
            [True, True, True, True],
            0, 2, 3, 1.0, 1.0, 0.50, 0.0, 0.30,
        ),
    ]
    out: dict[str, Any] = {}
    for label, n_v, edges, act_list, hub, e_leaf, f_leaf, beta, gamma, kappa, alpha_self, mu in cases:
        solver = ising.Exact2NSolver(n_v, edges)
        act = np.array(act_list, dtype=bool)
        idx_act = np.nonzero(act)[0]

        # Solve strictly in log-space so weights stay positive during Newton steps
        def res_log(u_a: np.ndarray) -> np.ndarray:
            W_tmp = np.zeros(len(edges), dtype=np.float64)
            W_tmp[idx_act] = np.exp(np.clip(u_a, -50.0, 20.0))
            return solver.g(W_tmp, beta=beta, gamma=gamma, kappa=kappa, alpha_self=alpha_self, mu=mu)[idx_act]

        sol = root(res_log, np.zeros(len(idx_act), dtype=np.float64), tol=1e-13)
        assert sol.success, f"Root failed for {label}: {sol.message}"
        W = np.zeros(len(edges), dtype=np.float64)
        W[idx_act] = np.exp(sol.x)
        assert float(np.max(np.abs(solver.g(W, beta, gamma, kappa, alpha_self, mu)[idx_act]))) < 1e-12

        w_leaf = float(W[e_leaf])
        leaf_diff = abs(float(W[e_leaf] - W[f_leaf]))

        # Compute K_i directly from exact Boltzmann spin probabilities
        log_w = beta * (solver.X @ W)
        log_w -= np.max(log_w)
        prob = np.exp(log_w)
        prob /= np.sum(prob)
        l1 = edges[e_leaf][1] if edges[e_leaf][0] == hub else edges[e_leaf][0]
        l2 = edges[f_leaf][1] if edges[f_leaf][0] == hub else edges[f_leaf][0]
        K_i = 0.0
        for e_idx, (u, v) in enumerate(edges):
            if not act[e_idx] or u in (l1, l2) or v in (l1, l2):
                continue
            if u == hub or v == hub:
                other = v if u == hub else u
                G_im = float(prob @ (solver.spins[:, hub] * solver.spins[:, other]))
                K_i += float(W[e_idx]) * G_im

        c_phys = gamma * kappa + alpha_self
        p_prime = math.tanh(beta * w_leaf) + beta * w_leaf * float(ising.sech2(beta * w_leaf))
        lam_ana = w_leaf * (
            beta * float(ising.sech2(beta * w_leaf))
            + (gamma - 2.0 * c_phys) * w_leaf
            + gamma * (1.0 - kappa) * K_i * p_prime
        )
        lb = w_leaf * beta * float(ising.sech2(beta * w_leaf))

        J = _fd_jacobian(solver, W, beta, gamma, kappa, alpha_self, mu)
        z = np.zeros(len(edges), dtype=np.float64)
        z[e_leaf] = 1.0
        z[f_leaf] = -1.0
        resid = float(np.linalg.norm(J @ z - lam_ana * z))
        assert leaf_diff < 1e-11 and resid < 1e-6 and K_i > 0.0 and lam_ana >= lb - 1e-12
        out[label] = {
            "w_leaf": w_leaf,
            "leaf_diff": leaf_diff,
            "K_i": K_i,
            "lambda_ana": lam_ana,
            "lower_bound": lb,
            "eigvec_resid": resid,
        }
    return out


def _verify_m3_triangle() -> dict[str, Any]:
    """Verify Theorem 3 (dimer-triangle wedge, mu_tri, C_3+K_1, thermal scaling)."""
    beta, gamma, kappa, alpha_self = 1.0, 1.0, 0.20, 0.25
    assert theory.in_triangle_wedge(kappa, alpha_self / gamma)
    xt = theory.x_tri_threshold(beta, gamma, kappa, alpha_self)
    mt = theory.mu_tri(beta, gamma, kappa, alpha_self)

    s_c3k1 = ising.Exact2NSolver(4, [(0, 1), (1, 2), (0, 2), (2, 3)])
    mu_checks: dict[str, Any] = {}
    for mu in (0.50, 1.00, 1.50):
        x_val = float(
            brentq(
                lambda x: theory.triangle_mu(x, kappa, alpha_self / gamma, gamma / (beta * beta)) - mu,
                0.6,
                5.0,
                xtol=1e-15,
                rtol=1e-14,
            )
        )
        w = x_val / beta
        W = np.array([w, w, w, 0.0])
        g = s_c3k1.g(W, beta=beta, gamma=gamma, kappa=kappa, alpha_self=alpha_self, mu=mu)
        J = _fd_jacobian(s_c3k1, W, beta, gamma, kappa, alpha_self, mu)
        eigs_num = np.sort(np.linalg.eigvals(J).real)
        ana = theory.triangle_eigs(x_val, beta, gamma, kappa, alpha_self)
        eigs_ana = np.sort([ana["lambda_sym"], ana["lambda_asym"], ana["lambda_asym"], ana["lambda_f_free"]])
        max_eig_err = float(np.max(np.abs(eigs_num - eigs_ana)))
        assert float(np.max(np.abs(g[:3]))) < 1e-13 and max_eig_err < 1e-6
        mu_checks[f"{mu:.2f}"] = {
            "x": x_val,
            "g_res": float(np.max(np.abs(g[:3]))),
            "lambda_sym": ana["lambda_sym"],
            "lambda_asym": ana["lambda_asym"],
            "lambda_f_free": ana["lambda_f_free"],
            "max_eig_fd_err": max_eig_err,
            "hurwitz_stable": bool(np.all(eigs_ana < 0.0)),
        }

    # Positive-measure basin witness inside R_{>0}^4 near C_3 + K_1 at mu = 1.0
    x1 = theory.x_tri_star(1.0, beta, gamma, kappa, alpha_self)
    w1 = x1 / beta
    W_pert = np.array([w1 * 1.03, w1 * 0.97, w1 * 1.01, 0.05])
    res_basin = ode.integrate_log_ode(
        lambda W: s_c3k1.g(W, beta, gamma, kappa, alpha_self, 1.0),
        np.log(W_pert),
        tau_max=3000.0,
        rtol=1e-10,
        atol=1e-12,
        g_tol=1e-8,
        g_inact_tol=1e-6,
    )
    assert res_basin.converged and np.allclose(res_basin.W, [w1, w1, w1, 0.0], atol=1e-5)

    # Boundary a + 3*kappa = 1: (kappa=0.30, alpha_self=0.10)
    assert theory.in_triangle_wedge(0.30, 0.10)
    mt_bdy = theory.mu_tri(1.0, 1.0, 0.30, 0.10)
    x_bdy = theory.x_tri_star(mt_bdy + 0.2, 1.0, 1.0, 0.30, 0.10)
    eigs_bdy = theory.triangle_eigs(x_bdy, 1.0, 1.0, 0.30, 0.10)
    assert eigs_bdy["lambda_f_free"] < -0.5 * eigs_bdy["C_tri"]

    # Contrast outside wedge: (kappa=0.30, alpha_self=0.20), a + 3*kappa = 1.1 > 1
    assert not theory.in_triangle_wedge(0.30, 0.20)
    x_out = theory.x_tri_star(30.0, 1.0, 1.0, 0.30, 0.20)
    eigs_out = theory.triangle_eigs(x_out, 1.0, 1.0, 0.30, 0.20)
    assert eigs_out["lambda_asym"] < 0.0 and eigs_out["lambda_f_free"] > 0.0

    # High-T gamma_tilde = 100 on boundary (kappa=0.30, a=0.10)
    beta_ht = 0.1
    xt_ht = theory.x_tri_threshold(beta_ht, 1.0, 0.30, 0.10)
    x_inv_ht = theory.x_tri_invasion(beta_ht, 1.0, 0.30, 0.10)
    lam_f_at_xt = theory.triangle_eigs(xt_ht, beta_ht, 1.0, 0.30, 0.10)["lambda_f_free"]
    lam_f_past_inv = theory.triangle_eigs(x_inv_ht + 0.1, beta_ht, 1.0, 0.30, 0.10)["lambda_f_free"]
    assert lam_f_at_xt > 0.0 and lam_f_past_inv < 0.0

    # Low-T (beta = 10): mu_tri < 0 and C_3 + K_1 stable at mu = 0
    mt_lt = theory.mu_tri(10.0, 1.0, 0.20, 0.25)
    x_lt0 = theory.x_tri_star(0.0, 10.0, 1.0, 0.20, 0.25)
    eigs_lt0 = theory.triangle_eigs(x_lt0, 10.0, 1.0, 0.20, 0.25)
    assert mt_lt < 0.0 and eigs_lt0["lambda_asym"] < 0.0 and eigs_lt0["lambda_f_free"] < 0.0

    # Thermal scaling T -> inf: c < gamma/2 (T^2) and c = gamma/2 (T^{2/3})
    x_inf = theory.triangle_x_inf(0.20, 0.25)
    T_big = 1000.0
    mt_T_sub = theory.mu_tri(1.0 / T_big, 1.0, 0.20, 0.25)
    pred_sub = (T_big**2) * x_inf * x_inf * (1.0 + 0.20 + 0.25 + 0.40 * theory.triangle_C(x_inf))
    mt_T_eq = theory.mu_tri(1.0 / T_big, 1.0, 0.20, 0.30)
    pred_eq = 1.5 * ((2.0 * 0.20) ** (-2.0 / 3.0)) * (T_big ** (2.0 / 3.0))
    assert abs(mt_T_sub - pred_sub) / pred_sub < 1e-3
    assert abs(mt_T_eq - pred_eq) / pred_eq < 0.04

    # Grid audit over W_tri at gamma_tilde = 1
    rng = np.random.default_rng(314)
    min_x_tri = math.inf
    min_mu_tri = math.inf
    max_mu_small = -math.inf
    for _ in range(60):
        kap = float(rng.uniform(0.005, 1.0 / 3.0 - 0.005))
        lo = 0.5 * (1.0 - 3.0 * kap)
        hi = min(0.5 * (1.0 - 2.0 * kap), 1.0 - 3.0 * kap)
        a_r = float(rng.uniform(lo + 1e-4 * (hi - lo), hi))
        x_t = theory.x_tri_threshold(1.0, 1.0, kap, a_r)
        m_t = theory.mu_tri(1.0, 1.0, kap, a_r)
        min_x_tri = min(min_x_tri, x_t)
        min_mu_tri = min(min_mu_tri, m_t)
        for xv in np.linspace(0.01, 0.6, 15):
            max_mu_small = max(max_mu_small, theory.triangle_mu(float(xv), kap, a_r, 1.0))
    assert min_x_tri > 0.75 and min_mu_tri > 0.016 and max_mu_small < 0.0

    return {
        "canonical_x_tri": xt,
        "canonical_mu_tri": mt,
        "mu_checks": mu_checks,
        "basin_witness_converged": bool(res_basin.converged),
        "bdy_a3k1_mu_tri": mt_bdy,
        "bdy_a3k1_lam_f": eigs_bdy["lambda_f_free"],
        "outside_a3k11_lam_f": eigs_out["lambda_f_free"],
        "high_T_gt100_x_tri": xt_ht,
        "high_T_gt100_x_inv": x_inv_ht,
        "high_T_gt100_lam_f_at_xt": lam_f_at_xt,
        "high_T_gt100_lam_f_past_inv": lam_f_past_inv,
        "low_T_beta10_mu_tri": mt_lt,
        "x_inf_020_025": x_inf,
        "T1000_ratio_T2": mt_T_sub / pred_sub,
        "T1000_ratio_T23": mt_T_eq / pred_eq,
        "grid_min_x_tri": min_x_tri,
        "grid_min_mu_tri": min_mu_tri,
        "grid_max_mu_le_06": max_mu_small,
    }


def _verify_m4_subshift() -> dict[str, Any]:
    """Verify Proposition 4 (SFT, Parry measure, Padovan count, [0, 1/3] Beatty code)."""
    M = theory.SFT_MATRIX
    M5 = np.linalg.matrix_power(M, 5)
    assert np.all(M5 > 0)
    pads = theory.padovan_counts(20)
    for n in range(2, 21):
        Mn = np.linalg.matrix_power(M, n - 1)
        count = int(Mn[np.ix_([0, 1], [0, 2])].sum())
        assert count == pads[n], (n, count, pads[n])
    assert abs(theory.U_PARRY - theory.U_PADOVAN) < 1e-15

    beatty_err = 0.0
    K_blocks = 2000
    for r_target in (0.0, 0.05, 0.12, 1.0 / 6.0, 0.25, 1.0 / 3.0):
        p = 2.0 * r_target / (1.0 - r_target)
        seq = "".join(
            "100" if (math.floor((m + 1) * p) - math.floor(m * p) == 1) else "10"
            for m in range(-K_blocks, K_blocks)
        )
        assert "11" not in seq and "000" not in seq
        n00 = sum(1 for i in range(len(seq) - 1) if seq[i : i + 2] == "00")
        dens = n00 / len(seq)
        beatty_err = max(beatty_err, abs(dens - r_target))
    assert beatty_err < 1e-3

    return {
        "M5_min": int(np.min(M5)),
        "h_top": theory.H_TOP_SUBSHIFT,
        "u_parry": theory.U_PARRY,
        "u_padovan": theory.U_PADOVAN,
        "u_flory": theory.U_FLORY,
        "parry_minus_flory": theory.U_PARRY - theory.U_FLORY,
        "beatty_max_err": beatty_err,
    }


def _verify_m6_m7_k0_mono() -> dict[str, Any]:
    """Verify Lemma 5 (complete monotonicity of h') and Proposition 5 (kappa = 0)."""
    zs = np.logspace(-6, 1.8, 1000)
    w = np.sqrt(zs)
    t = np.tanh(w)
    s2 = ising.sech2(w)
    h1 = 0.5 * s2 / w
    h2 = -0.25 * s2 * (1.0 + 2.0 * w * t) / (w**3)
    h3_exact = 0.125 * s2 * (3.0 * (1.0 + 2.0 * w * t) - 2.0 * zs * (1.0 - 3.0 * t * t)) / (w**5)

    eps = 1e-6
    h2_fn = lambda z: -0.25 * float(ising.sech2(math.sqrt(z))) * (1.0 + 2.0 * math.sqrt(z) * math.tanh(math.sqrt(z))) / (z**1.5)
    h3_fd = (h2_fn(1.0 + eps) - h2_fn(1.0 - eps)) / (2.0 * eps)
    t1, s21 = math.tanh(1.0), float(ising.sech2(1.0))
    h3_at_1 = 0.125 * s21 * (3.0 * (1.0 + 2.0 * t1) - 2.0 * (1.0 - 3.0 * t1 * t1))
    assert abs(h3_fd - h3_at_1) < 1e-8
    assert np.all(h1 > 0.0) and np.all(h2 < 0.0) and np.all(h3_exact > 0.0)

    max_dz1 = -math.inf
    max_dmu2 = -math.inf
    min_d2md1 = math.inf
    max_deriv_err = 0.0
    for beta, gamma, alpha_self in [(1.0, 1.0, 2.0), (1.0, 1.0, 1.1), (0.7, 1.5, 3.0), (1.0, 1.0, 100.0)]:
        wp = theory.w_peierls_dimless(beta, gamma, 0.0, alpha_self)
        zp = wp * wp
        for frac in np.linspace(1e-3, 1.0 - 1e-3, 25):
            z2 = frac * zp
            z1, dz1, dmu2, d2md1 = theory.k0_period2_dz_derivs(z2, beta, gamma, alpha_self)
            pt = theory.period2_point(math.sqrt(z2), beta, gamma, 0.0, alpha_self)
            max_dz1 = max(max_dz1, dz1)
            max_dmu2 = max(max_dmu2, dmu2)
            min_d2md1 = min(min_d2md1, d2md1)
            max_deriv_err = max(max_deriv_err, abs(dmu2 - pt.mu2_prime / (2.0 * math.sqrt(z2))))
            w_u = beta * theory.chain_uniform_upper(pt.mu2, beta, gamma, 0.0, alpha_self)
            w_y = beta * theory.y_star(pt.mu2, alpha_self, beta)
            u, Y = w_u * w_u, w_y * w_y
            assert 0.0 < z2 < u < z1 < Y
            assert pt.det_J2_0 < 0.0 and pt.lambda_plus_0 > 0.0
    assert max_dz1 < -1.0 and max_dmu2 < 0.0 and min_d2md1 > 0.0 and max_deriv_err < 1e-11

    return {
        "h3_fd_err_at_1": float(abs(h3_fd - h3_at_1)),
        "max_dz1_dz2": max_dz1,
        "max_dmu2_dz2": max_dmu2,
        "min_d2_minus_d1": min_d2md1,
        "max_deriv_match_err": max_deriv_err,
        "mu_P_alpha100": theory.mu_peierls(1.0, 1.0, 0.0, 100.0),
    }


def _halfchain_trunc_g(W: np.ndarray, gamma: float, alpha_self: float, mu: float, u_root: float) -> np.ndarray:
    """Exact kappa=0, beta=1 growth rate on odd-N truncation with z_0=0, z_{N+1}=u_root."""
    z = W * W
    n = len(z)
    z_l = np.empty(n, dtype=np.float64)
    z_r = np.empty(n, dtype=np.float64)
    z_l[0] = 0.0
    z_l[1:] = z[:-1]
    z_r[:-1] = z[1:]
    z_r[-1] = u_root
    return np.tanh(W) + mu - alpha_self * z - 0.5 * gamma * (z_l + z_r)


def _verify_m8_m10_maxwell(outdir: Path, quick: bool = False) -> dict[str, Any]:
    """Verify Lemma 6 and Theorem 6 (Maxwell point, half-chain pinned profile, coexistence)."""
    beta, gamma, alpha_self = 1.0, 1.0, 2.0
    mp = theory.mu_peierls(beta, gamma, 0.0, alpha_self)
    mb = theory.mu_bridge(beta, gamma, 0.0, alpha_self)
    mu_M = theory.mu_maxwell(beta, gamma, alpha_self)
    assert mp < mu_M < mb
    assert theory.maxwell_delta(mp, beta, gamma, alpha_self) < 0.0
    assert theory.maxwell_delta(mb, beta, gamma, alpha_self) > 0.0
    delta_at_M = theory.maxwell_delta(mu_M, beta, gamma, alpha_self)
    assert abs(delta_at_M) < 1e-13

    eps = 1e-6
    mu_t = 0.35
    d_fd = (
        theory.maxwell_delta(mu_t + eps, beta, gamma, alpha_self)
        - theory.maxwell_delta(mu_t - eps, beta, gamma, alpha_self)
    ) / (2.0 * eps)
    w_u = theory.chain_uniform_upper(mu_t, beta, gamma, 0.0, alpha_self)
    w_y = theory.y_star(mu_t, alpha_self, beta)
    d_ana = w_u * w_u - 0.5 * w_y * w_y
    assert abs(d_fd - d_ana) < 1e-9

    qs = np.linspace(w_u * w_u, w_y * w_y, 35)
    bs = np.linspace(0.0, w_u * w_u, 35)
    min_E = min(theory.k0_pair_energy(float(q), float(b), mu_t, beta, gamma, alpha_self) for q in qs for b in bs)
    assert min_E >= -1e-14

    mu_coex_max = float(
        brentq(lambda m: theory.maxwell_coex_rhs(m, beta, gamma, alpha_self) - m, mu_M, mb, xtol=1e-14, rtol=1e-14)
    )
    assert mu_coex_max > 0.45

    mu_M_neg = theory.mu_maxwell(1.0, 1.0, 100.0)
    assert mu_M_neg < 0.0 and theory.maxwell_delta(0.0, 1.0, 1.0, 100.0) > 0.0

    N_chain = 61 if quick else 199
    sim_out: dict[str, Any] = {}
    V_profiles: dict[str, np.ndarray] = {}
    for mu_sim in (0.20, 0.35, 0.45):
        u_root = theory.chain_uniform_upper(mu_sim, beta, gamma, 0.0, alpha_self) ** 2
        res = ode.integrate_log_ode(
            lambda W, m=mu_sim, ur=u_root: _halfchain_trunc_g(W, gamma, alpha_self, m, ur),
            np.full(N_chain, 0.5 * math.log(u_root)),
            tau_max=1200.0 if quick else 3000.0,
            chunk_tau=(300.0, 500.0, 700.0, 1500.0),
            rtol=1e-9,
            atol=1e-11,
            theta_active=1e-5,
        )
        z_end = res.W * res.W
        V_profiles[f"z_mu{int(round(mu_sim * 100)):03d}"] = z_end
        max_lam = float("nan")
        alt_ok = False
        if mu_sim > mu_M and res.converged:
            # Avoid float64 tail-noise false failures where |V_n - u| < 1e-10
            head_strict = bool(z_end[0] > u_root + 1e-4 and z_end[1] < u_root - 1e-4)
            order_ok = bool(np.all(z_end[0::2] > u_root - 1e-10) and np.all(z_end[1::2] < u_root + 1e-10))
            alt_ok = head_strict and order_ok
            act = z_end > 1e-10
            idx_a = np.nonzero(act)[0]
            h_p = 0.5 * ising.sech2(np.sqrt(z_end[idx_a])) / np.sqrt(z_end[idx_a])
            H = np.diag(alpha_self - h_p)
            for a_i in range(len(idx_a) - 1):
                if idx_a[a_i + 1] == idx_a[a_i] + 1:
                    H[a_i, a_i + 1] = H[a_i + 1, a_i] = 0.5 * gamma
            dw = np.sqrt(z_end[idx_a])
            Jw = -2.0 * (dw[:, None] * H * dw[None, :])
            max_lam = float(np.max(np.linalg.eigvalsh(Jw)))
            assert alt_ok and max_lam <= 1e-8
        n_cuts = int(np.sum(res.W <= 1e-4))
        tail_dev = float(np.max(np.abs(z_end[-10:] - u_root)))
        sim_out[f"mu_{mu_sim:.2f}"] = {
            "converged": bool(res.converged),
            "tau": float(res.tau),
            "u_root": u_root,
            "V_head": [float(v) for v in z_end[:6]],
            "tail_max_dev_from_u": tail_dev,
            "n_cuts": n_cuts,
            "alt_ok": alt_ok,
            "max_eig_Jw": max_lam,
        }

    # Verify two-phase coexistence at mu = 0.45: (Y, 0, Y, 0, Y, 0) + V^{N_chain}
    mu_c = 0.45
    y_c = theory.y_star(mu_c, alpha_self, beta)
    u_c = theory.chain_uniform_upper(mu_c, beta, gamma, 0.0, alpha_self) ** 2
    V_c = np.sqrt(V_profiles["z_mu045"])
    W_coex = np.concatenate([np.array([y_c, 0.0, y_c, 0.0, y_c, 0.0]), V_c])
    g_coex = _halfchain_trunc_g(W_coex, gamma, alpha_self, mu_c, u_c)
    lam_interface = float(g_coex[5])
    coex_bound = float(mu_c - theory.maxwell_coex_rhs(mu_c, beta, gamma, alpha_self))
    assert lam_interface < coex_bound < 0.0
    assert float(np.max(np.abs(g_coex[W_coex > 1e-5]))) < 1e-5

    np.savez(outdir / "data_exp06.npz", **V_profiles)
    return {
        "mu_P_1102": mp,
        "mu_M_1102": mu_M,
        "mu_bridge_1102": mb,
        "delta_at_mu_M": delta_at_M,
        "dDelta_dmu_err": float(abs(d_fd - d_ana)),
        "min_E_on_Q_mu035": min_E,
        "mu_coex_upper_1102": mu_coex_max,
        "mu_M_alpha100_neg": mu_M_neg,
        "halfchain_sims": sim_out,
        "coex_mu045_lam_interface": lam_interface,
        "coex_mu045_bound": coex_bound,
    }


def run(outdir: Path, quick: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    m1 = _verify_m1_shielding()
    m2 = _verify_m2_two_leaf()
    m3 = _verify_m3_triangle()
    m4 = _verify_m4_subshift()
    m67 = _verify_m6_m7_k0_mono()
    m810 = _verify_m8_m10_maxwell(outdir, quick=quick)
    return {
        "m1_shielding": m1,
        "m2_two_leaf": m2,
        "m3_triangle": m3,
        "m4_subshift": m4,
        "m6_m7_k0_mono": m67,
        "m8_m10_maxwell": m810,
        "elapsed_seconds": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    import json
    res = run(Path(__file__).resolve().parent.parent / "outputs", quick=False)
    print(json.dumps(res, indent=2))
