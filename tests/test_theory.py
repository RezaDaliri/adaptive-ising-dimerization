"""Fast unit tests verifying core solvers, Theorem A, Theorem B, and edge cases."""

from __future__ import annotations

import math
import numpy as np
import pytest

from core import ising, ode, theory


def _enumerate_maximal_matchings(n_vertices: int, edges: list[tuple[int, int]]) -> list[np.ndarray]:
    m = len(edges)
    out: list[np.ndarray] = []
    used = [False] * n_vertices
    cur = np.zeros(m, dtype=bool)

    def backtrack(idx: int) -> None:
        if idx == m:
            if ode.is_maximal_matching(n_vertices, edges, cur):
                out.append(cur.copy())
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
    return out


def test_validation_rejects_non_simple_graphs() -> None:
    with pytest.raises(ValueError):
        ising.Exact2NSolver(3, [(0, 0)])
    with pytest.raises(ValueError):
        ising.Exact2NSolver(3, [(0, 1), (1, 0)])
    with pytest.raises(ValueError):
        ising.ForestSolver(3, [(0, 1), (1, 2), (2, 0)])


def test_exact_2N_matches_forest_and_path() -> None:
    rng = np.random.default_rng(42)
    # Path P_7 with random weights, zero edges, and non-unit beta
    edges = ode.path_edges(7)
    s2n = ising.Exact2NSolver(7, edges)
    sf = ising.ForestSolver(7, edges)
    for beta in [0.4, 1.0, 2.3]:
        W = rng.uniform(0.0, 1.5, size=len(edges))
        W[2] = 0.0
        W[5] = 0.0
        c1, d01, d11 = s2n.loads(W, beta=beta)
        c2, d02, d12 = sf.loads(W, beta=beta)
        c3, d03, d13 = ising.exact_path_loads(W, beta=beta)
        np.testing.assert_allclose(c1, c2, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(d01, d02, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(d11, d12, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(c1, c3, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(d01, d03, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(d11, d13, atol=1e-14, rtol=1e-14)

        g1 = s2n.g(W, beta=beta, gamma=1.3, kappa=0.65, alpha_self=0.7, mu=0.2)
        gp = ising.exact_path_g(W, beta=beta, gamma=1.3, kappa=0.65, alpha_self=0.7, mu=0.2)
        np.testing.assert_allclose(g1, gp, atol=1e-14, rtol=1e-14)

    # Disconnected branching forest with an isolated vertex (N = 7, M = 5)
    f_edges = [(0, 1), (1, 2), (1, 3), (4, 5)]
    W_f = rng.uniform(0.05, 1.8, size=len(f_edges))
    s2n_f = ising.Exact2NSolver(7, f_edges)
    sf_f = ising.ForestSolver(7, f_edges)
    for arr1, arr2 in zip(s2n_f.loads(W_f, beta=1.2), sf_f.loads(W_f, beta=1.2)):
        np.testing.assert_allclose(arr1, arr2, atol=1e-14, rtol=1e-14)


def test_exact_cycle_matches_2N_and_path_limit() -> None:
    rng = np.random.default_rng(7)
    for n in [3, 4, 5, 6, 7]:
        edges = ode.cycle_edges(n)
        s2n = ising.Exact2NSolver(n, edges)
        for beta in [0.5, 1.0, 1.8]:
            W = rng.uniform(0.05, 1.4, size=n)
            for arr1, arr2 in zip(s2n.loads(W, beta=beta), ising.exact_cycle_loads(W, beta=beta)):
                np.testing.assert_allclose(arr1, arr2, atol=1e-14, rtol=1e-14)
        # Zeroing one edge reduces C_n to P_n
        W_cut = rng.uniform(0.1, 1.2, size=n)
        W_cut[-1] = 0.0
        cc, d0c, d1c = ising.exact_cycle_loads(W_cut, beta=1.1)
        cp, d0p, d1p = ising.exact_path_loads(W_cut[:-1], beta=1.1)
        np.testing.assert_allclose(cc[:-1], cp, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(d0c[:-1], d0p, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(d1c[:-1], d1p, atol=1e-14, rtol=1e-14)
        # Tiny weights and zero weights must stay finite without NaN
        W_tiny = np.array([1e-15, 0.5, 0.0] + [1e-16] * (n - 3))
        for arr in ising.exact_cycle_loads(W_tiny, beta=1.0):
            assert np.all(np.isfinite(arr))


def test_charge_gap_and_edge_cases() -> None:
    # K_4 (loopy) obeys Delta_e >= W_e^2 and C_e >= 0
    k4_edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    s = ising.Exact2NSolver(4, k4_edges)
    rng = np.random.default_rng(99)
    for _ in range(10):
        W = rng.uniform(0.0, 2.0, size=6)
        C, D0, D1 = s.loads(W, beta=1.2)
        assert np.all(C >= -1e-15)
        assert np.all(D1 - D0 >= W * W - 1e-14)
    # Single edge P_2 == K_2
    C, D0, D1 = ising.exact_path_loads(np.array([0.8]), beta=1.3)
    np.testing.assert_allclose(C, [math.tanh(1.3 * 0.8)], atol=1e-15)
    np.testing.assert_allclose(D0, [0.0], atol=1e-15)
    np.testing.assert_allclose(D1, [0.64], atol=1e-15)
    # Empty edge set
    s0 = ising.Exact2NSolver(2, [])
    assert s0.g(np.empty(0)).size == 0
    assert ising.exact_path_g(np.empty(0)).size == 0


def test_thresholds_melting_and_chain_theory() -> None:
    # Canonical rescued parameters
    m_mm = theory.mu_mm(1.0, 1.0, 0.8, 1.2)
    m_br = theory.mu_bridge(1.0, 1.0, 0.8, 1.2)
    m_p = theory.mu_peierls(1.0, 1.0, 0.8, 1.2)
    assert math.isclose(m_mm, 0.1784, abs_tol=1e-4)
    assert math.isclose(m_br, 0.6764, abs_tol=1e-4)
    assert math.isclose(m_p, 0.1786, abs_tol=1e-4)

    # Crossing of mu_P(kappa) with mu_mm at fixed c = 2, gamma = 1
    assert theory.mu_peierls(1.0, 1.0, 0.0, 2.0) < m_mm < theory.mu_peierls(1.0, 1.0, 0.8, 1.2)

    # Eternal cavity trap
    assert math.isinf(theory.mu_mm(1.0, 1.0, 0.5, 0.0))
    assert math.isinf(theory.mu_bridge(1.0, 1.0, 0.5, 0.0))
    assert math.isinf(theory.mu_peierls(1.0, 1.0, 0.5, 0.0))

    # Thermal rescaling limits T -> 0+ and T -> inf (A_mm = 1.5, A_br = 1.0)
    assert math.isclose(theory.mu_mm(10.0, 1.0, 0.8, 1.2), 1.0 / 3.0, rel_tol=1e-3)
    assert math.isclose(theory.mu_bridge(10.0, 1.0, 0.8, 1.2), 1.0, rel_tol=1e-3)
    assert math.isclose(theory.mu_mm(0.05, 1.0, 0.8, 1.2), 1.0 / (2.0 * 1.5**2 * 400.0), rel_tol=1e-3)

    # Negative-mu upper branch root
    y_sn, mu_sn = theory.dimer_saddle_node(2.0, 1.0)
    assert mu_sn < 0.0
    ym = theory.y_star(0.5 * mu_sn, 2.0, 1.0)
    assert ym > y_sn
    assert abs(theory.dimer_f(ym, 0.5 * mu_sn, 2.0, 1.0)) < 1e-14


def test_sonnet_lemma_and_theorem_A_bistability() -> None:
    ws = np.logspace(-6, 1.5, 2000)
    ts = np.tanh(ws)
    assert np.all(np.tanh(math.sqrt(2.0) * ws) >= ws * (1.0 - ts**4) - 1e-15)

    for gamma in [0.5, 1.0, 3.0]:
        for kappa in [0.0, 0.3, 0.8, 1.0]:
            for A_br in [0.01, 0.1, 0.5, 1.0, 5.0]:
                alpha_self = A_br + gamma * (1.0 - kappa)
                for beta in [0.5, 1.0, 2.0]:
                    mp = theory.mu_peierls(beta, gamma, kappa, alpha_self)
                    mb = theory.mu_bridge(beta, gamma, kappa, alpha_self)
                    assert mp < mb, (beta, gamma, kappa, alpha_self, mp, mb)


def test_period2_determinant_identity_and_pitchfork() -> None:
    for A_br in [0.1, 0.5, 1.0, 2.0]:
        for kappa in [0.0, 0.5, 0.8, 1.0]:
            alpha_self = A_br + (1.0 - kappa)
            pts = theory.period2_curve(25, 1.0, 1.0, kappa, alpha_self)
            for pt in pts:
                assert abs(pt.det_J2_0 - pt.det_rhs) < 1e-12
                g1 = math.tanh(pt.w1) + pt.mu2 - (1.0 + A_br) * pt.w1**2 - pt.w2**2 - 2.0 * kappa * pt.w1 * math.tanh(pt.w1) * pt.w2 * math.tanh(pt.w2)
                g2 = math.tanh(pt.w2) + pt.mu2 - (1.0 + A_br) * pt.w2**2 - pt.w1**2 - 2.0 * kappa * pt.w1 * math.tanh(pt.w1) * pt.w2 * math.tanh(pt.w2)
                assert abs(g1) < 1e-13 and abs(g2) < 1e-13

            # Check analytical C_PF against numerical expansion near w_P
            w_p = theory.w_peierls_dimless(1.0, 1.0, kappa, alpha_self)
            m_p = theory.mu_peierls(1.0, 1.0, kappa, alpha_self)
            pt_near = theory.period2_point(w_p - 1e-3, 1.0, 1.0, kappa, alpha_self)
            eps = 0.5 * (pt_near.w1 - pt_near.w2)
            c_pf_num = (pt_near.mu2 - m_p) / (eps * eps)
            c_pf_ana = theory.chain_pitchfork_coeff(1.0, 1.0, kappa, alpha_self)
            assert abs(c_pf_num - c_pf_ana) / abs(c_pf_ana) < 1e-4


def test_padovan_recurrence_and_asymptotics() -> None:
    counts = theory.padovan_counts(10)
    for n in range(2, 11):
        mms = _enumerate_maximal_matchings(n, ode.path_edges(n))
        assert len(mms) == counts[n]
    p30 = theory.padovan_counts(30)[30]
    p30_asymp = theory.C_PADOVAN * theory.RHO_PADOVAN**30
    assert abs(p30 - p30_asymp) / p30 < 1e-5
    assert math.isclose(theory.U_PADOVAN, 0.177009, abs_tol=1e-6)
    assert math.isclose(theory.U_FLORY, math.exp(-2.0), rel_tol=1e-15)


def test_unclamped_log_ode_and_theorem_B_greedy() -> None:
    # Verify exact greedy selection on P_6 (trap & rescued) and cyclic K_4
    x_p6 = np.array([0.72, 0.11, 0.45, 0.88, 0.29])
    g_mask_p6 = ode.greedy_matching(6, ode.path_edges(6), x_p6)
    for kap, alp in [(0.20, 0.0), (0.80, 1.2)]:
        sigma = 250.0 if alp > 0 else 40.0
        u0 = -sigma * x_p6
        res = ode.integrate_log_ode(
            lambda W: ising.exact_path_g(W, 1.0, 1.0, kap, alp, 0.10),
            u0,
            tau_max=max(2000.0, 1.5 * sigma / 0.10 + 500.0),
            rtol=1e-8,
            atol=1e-10,
        )
        assert res.converged
        assert np.array_equal(res.W > 1e-4, g_mask_p6)
        # Ensure unclamped log-weights stay well below the old -80 / -100 floor
        if sigma > 200.0:
            assert float(np.min(res.u)) < -150.0

    # Direct check that u0 below the old 1e-100 (~exp(-230)) clamp is never altered
    res_deep = ode.integrate_log_ode(
        lambda W: ising.exact_path_g(W, 1.0, 1.0, 0.20, 0.0, 0.10),
        np.array([-400.0, -350.0]),
        tau_max=100.0,
        chunk_tau=100.0,
        rtol=1e-9,
        atol=1e-11,
    )
    np.testing.assert_allclose(res_deep.u, np.array([-390.0, -340.0]), atol=1e-6)

    # Cyclic K_4 greedy check
    k4_edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    s_k4 = ising.Exact2NSolver(4, k4_edges)
    x_k4 = np.array([0.65, 0.12, 0.48, 0.91, 0.27, 0.55])
    g_mask_k4 = ode.greedy_matching(4, k4_edges, x_k4)
    res_k4 = ode.integrate_log_ode(
        lambda W: s_k4.g(W, 1.0, 1.0, 0.20, 0.0, 0.10),
        -40.0 * x_k4,
        tau_max=1000.0,
    )
    assert res_k4.converged
    assert np.array_equal(res_k4.W > 1e-4, g_mask_k4)


def test_path_lyapunov_descent_and_cluster_stats() -> None:
    # Exact monotonic descent on P_6 at kappa = 0
    W0 = np.array([0.3, 0.8, 0.2, 1.1, 0.5])
    res = ode.integrate_log_ode(
        lambda W: ising.exact_path_g(W, 1.1, 1.0, 0.0, 0.4, 0.1),
        np.log(W0),
        tau_max=200.0,
        chunk_tau=20.0,
        record_dt=2.0,
        rtol=1e-10,
        atol=1e-12,
    )
    assert res.converged and res.W_hist is not None
    vals = [ising.path_lyapunov(row, 1.1, 1.0, 0.4, 0.1) for row in res.W_hist]
    assert np.all(np.diff(vals) <= 1e-11)
    assert ode.is_maximal_matching(6, ode.path_edges(6), res.W > 1e-4)

    # Cluster stats edge cases
    st0 = ode.path_cluster_stats(np.array([False, False, False]))
    assert st0["p_cut"] == 1.0 and st0["n_isolated"] == 4 and st0["S_max"] == 1 and st0["mean_L_active"] == 0.0
    st1 = ode.path_cluster_stats(np.array([True, False, True, False]))
    assert st1["S_max"] == 2 and st1["mean_L_active"] == 2.0 and st1["n_isolated"] == 1
    st2 = ode.path_cluster_stats(np.array([True, True, False, True]))
    assert st2["S_max"] == 3 and math.isclose(st2["mean_L_active"], 2.5) and st2["n_isolated"] == 0
    st3 = ode.path_cluster_stats(np.array([True, True, True]))
    assert st3["p_cut"] == 0.0 and st3["S_max_frac"] == 1.0 and st3["mean_L_all"] == 4.0


def test_chain_upper_branch_lambda0_and_c6_matchings() -> None:
    # Uniform chain upper branch across mu > 0, mu == 0, and mu < 0
    for mu in [0.5, 0.0]:
        w = theory.chain_uniform_upper(mu, 1.0, 1.0, 0.8, 1.2)
        assert w > 0.0 and abs(theory.chain_g(w, mu, 1.0, 1.0, 0.8, 1.2)) < 1e-13
    # At strong self-saturation (c=10, gamma=1, kappa=0), mu_P < 0 is reachable
    mp_neg = theory.mu_peierls(1.0, 1.0, 0.0, 10.0)
    assert mp_neg < 0.0
    w_neg = theory.chain_uniform_upper(mp_neg, 1.0, 1.0, 0.0, 10.0)
    assert abs(theory.chain_g(w_neg, mp_neg, 1.0, 1.0, 0.0, 10.0)) < 1e-13

    # invasion_gap_lambda0 sign flips across mu_mm
    m_mm = theory.mu_mm(1.0, 1.0, 0.8, 1.2)
    assert theory.invasion_gap_lambda0(0.5 * m_mm, 1.0, 1.0, 0.8, 1.2) > 0.0
    assert theory.invasion_gap_lambda0(1.5 * m_mm, 1.0, 1.0, 0.8, 1.2) < 0.0

    # Non-contiguous bool slice [True, True, False] on P_4:
    # component {0, 1, 2} (size 3) and isolated vertex {3} (n_isolated == 1)
    st = ode.path_cluster_stats(np.array([True, False, True, True, False, True])[::2])
    assert st["S_max"] == 3 and st["n_isolated"] == 1 and math.isclose(st["p_cut"], 1.0 / 3.0)
    with pytest.raises(ValueError):
        ode.is_matching(3, ode.path_edges(3), np.array([True]))
    with pytest.raises(ValueError):
        ode.is_maximal_matching(3, ode.path_edges(3), np.array([True]))

    # C_6 maximal-matching stability counts (Theorems 2-4)
    c6_mms = _enumerate_maximal_matchings(6, ode.cycle_edges(6))
    assert len(c6_mms) == 5
    m_br = theory.mu_bridge(1.0, 1.0, 0.8, 1.2)
    for mu, expected_stable in [(0.5 * m_mm, 5), (0.5 * (m_mm + m_br), 2), (1.25 * m_br, 0)]:
        ys = theory.y_star(mu, 2.0, 1.0)
        n_stable = 0
        for mask in c6_mms:
            W = np.where(mask, ys, 0.0)
            g = ising.exact_cycle_g(W, 1.0, 1.0, 0.8, 1.2, mu)
            assert np.max(np.abs(g[mask])) < 1e-13
            if np.all(g[~mask] < 0.0):
                n_stable += 1
        assert n_stable == expected_stable




def test_triangle_wedge_and_thermal_scaling() -> None:
    assert theory.in_triangle_wedge(0.20, 0.25)
    assert theory.in_triangle_wedge(0.30, 0.10)  # boundary a + 3*kappa = 1
    assert theory.in_triangle_wedge(0.25, 0.25)  # top corner
    assert not theory.in_triangle_wedge(0.20, 0.0)
    assert not theory.in_triangle_wedge(0.0, 0.5)
    assert not theory.in_triangle_wedge(0.30, 0.20)

    xt = theory.x_tri_threshold(1.0, 1.0, 0.20, 0.25)
    mt = theory.mu_tri(1.0, 1.0, 0.20, 0.25)
    assert math.isclose(xt, 0.993552, abs_tol=1e-5)
    assert math.isclose(mt, 0.869285, abs_tol=1e-5)

    # Check Exact2NSolver matches triangle_eigs at mu = 1.0 on C_3 + K_1
    x1 = theory.x_tri_star(1.0, 1.0, 1.0, 0.20, 0.25)
    s = ising.Exact2NSolver(4, [(0, 1), (1, 2), (0, 2), (2, 3)])
    g = s.g(np.array([x1, x1, x1, 0.0]), 1.0, 1.0, 0.20, 0.25, 1.0)
    ana = theory.triangle_eigs(x1, 1.0, 1.0, 0.20, 0.25)
    assert np.max(np.abs(g[:3])) < 1e-13
    assert abs(g[3] - ana["lambda_f_free"]) < 1e-13
    assert ana["lambda_asym"] < 0.0 and ana["lambda_sym"] < 0.0 and ana["lambda_f_free"] < 0.0

    # Low-T stability at mu = 0 and high-T invasion window on a + 3*kappa = 1
    assert theory.mu_tri(10.0, 1.0, 0.20, 0.25) < 0.0
    xt_ht = theory.x_tri_threshold(0.1, 1.0, 0.30, 0.10)
    x_inv = theory.x_tri_invasion(0.1, 1.0, 0.30, 0.10)
    assert theory.triangle_eigs(xt_ht, 0.1, 1.0, 0.30, 0.10)["lambda_f_free"] > 0.0
    assert theory.triangle_eigs(x_inv + 0.1, 0.1, 1.0, 0.30, 0.10)["lambda_f_free"] < 0.0


def test_subshift_parry_and_k0_maxwell() -> None:
    M = theory.SFT_MATRIX
    assert np.all(np.linalg.matrix_power(M, 5) > 0)
    pads = theory.padovan_counts(12)
    for n in range(2, 13):
        Mn = np.linalg.matrix_power(M, n - 1)
        assert int(Mn[np.ix_([0, 1], [0, 2])].sum()) == pads[n]
    assert abs(theory.U_PARRY - theory.U_PADOVAN) < 1e-15

    # Hermite-Hadamard monotonicity at kappa = 0
    wp = theory.w_peierls_dimless(1.0, 1.0, 0.0, 2.0)
    _, dz1, dmu2, d2md1 = theory.k0_period2_dz_derivs(0.5 * wp * wp, 1.0, 1.0, 2.0)
    assert dz1 < -1.0 and dmu2 < 0.0 and d2md1 > 0.0

    # Unique Maxwell point at (1, 1, 0, 2)
    mp = theory.mu_peierls(1.0, 1.0, 0.0, 2.0)
    mb = theory.mu_bridge(1.0, 1.0, 0.0, 2.0)
    mu_M = theory.mu_maxwell(1.0, 1.0, 2.0)
    assert mp < mu_M < mb
    assert abs(theory.maxwell_delta(mu_M, 1.0, 1.0, 2.0)) < 1e-13
    assert theory.maxwell_coex_rhs(0.45, 1.0, 1.0, 2.0) > 0.45
