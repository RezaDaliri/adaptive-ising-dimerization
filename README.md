# Dimerization in Adaptive Ising Networks: Exact Bistability and Dynamical Selection

Reference codebase, exact Boltzmann evaluators, analytical verification suites, and reproducible numerical experiments accompanying the manuscript:

> **Dimerization in Adaptive Ising Networks: Exact Bistability and Dynamical Selection**  
> Reza Daliri (Physics Department, Bu-Ali Sina University)
> RezaDaliri@proton.me

The repository implements the exact zero-field Gibbs-averaged adaptive Ising dynamics on arbitrary finite simple graphs, forests, paths, and cycles without mean-field or tree approximations, provides numerical verification suites for the analytical results (Theorems 2–8, Propositions 2–6, Lemmas 1–6, Corollary 1), and reproduces all data, tables, and Figures 1–4 of the paper.

---

## 1. Mathematical Model Summary

On a finite simple undirected graph $G=(V,E)$ with spins $s_i \in \{-1,+1\}$, edge alignments $X_e(\mathbf{s}) = s_i s_j$, and ferromagnetic couplings $W_e \geq 0$, the zero-field Hamiltonian is $H(\mathbf{s};W) = -\sum_{e\in E} W_e X_e(\mathbf{s})$ at inverse temperature $\beta = 1/T > 0$. In the formal adiabatic limit of fast Glauber spin kinetics and slow Hebbian–homeostatic link plasticity, couplings evolve deterministically under the Gibbs-averaged ODE:

$$\frac{dW_e}{d\tau} = W_e \Big[ C_e(W) - \gamma D_e^{(\kappa)}(W) - \alpha_{\mathrm{self}} W_e^2 + \mu \Big] = W_e g_e(W),$$

where:
- $C_e(W) = \langle X_e \rangle_W$ is the exact full-graph two-spin alignment;
- $D_{ij}^{(\kappa)}(W) = (1-\kappa) D_{ij}^{(0)}(W) + \kappa D_{ij}^{(1)}(W)$ interpolates via the self-field internalization $\kappa \in [0,1]$ between the cavity-field second moment average $D_{ij}^{(0)} = \frac{1}{2}(\langle h_{i\setminus j}^2\rangle_W + \langle h_{j\setminus i}^2\rangle_W)$ and the full-field second moment average $D_{ij}^{(1)} = \frac{1}{2}(\langle h_i^2\rangle_W + \langle h_j^2\rangle_W)$ (both evaluated under the exact full-graph Gibbs measure $\pi_W$);
- $\gamma > 0$ is the local competition strength, $\alpha_{\mathrm{self}} \geq 0$ is intrinsic self-saturation, and $\mu \in \mathbb{R}$ is the baseline bias;
- $c = \gamma\kappa + \alpha_{\mathrm{self}}$, $A_{\mathrm{mm}} = c - \gamma/2$, and $A_{\mathrm{br}} = c - \gamma$ govern the eternal cavity trap ($A_{\mathrm{mm}} \leq 0$), partial unfreezing ($A_{\mathrm{mm}} > 0 \geq A_{\mathrm{br}}$), and infinite-chain bistability ($A_{\mathrm{br}} > 0$).

---

## 2. Repository Structure

```text
adaptive-ising-dimerization/
├── core/
│   ├── __init__.py                  # Package exports (ising, theory, ode)
│   ├── ising.py                     # Exact zero-field Boltzmann evaluators & Lyapunov functional
│   ├── ode.py                       # Unclamped log-space RK45 integrator & matching/cluster tools
│   └── theory.py                    # Analytical thresholds, bifurcations, motifs & Maxwell closure
├── experiments/
│   ├── exp01_atlas_and_census.py    # 1-WL graph atlas (2<=N<=7), KKT audit & N<=6 ODE census
│   ├── exp02_bistability_theory.py  # Thresholds, period-2 branch, Thm. 5 grid & Fig. 2 data
│   ├── exp03_hysteresis_and_fss.py  # C_500 hysteresis, P_{500..8000} FSS (Table 1, Fig. 3) & audit
│   ├── exp04_greedy_and_rsa.py      # Thm. 8 greedy selection, Cor. 1 Flory RSA & sigma=1 scaling
│   ├── exp05_diagnostics.py         # mu=0.20 boundary fronts, bistable audit & Fig. 4(c) scaling
│   └── exp06_supplements_verify.py  # Numerical checks for Lemma 2, Thm. 3, Prop. 4–6 & Thm. 6
├── tests/
│   └── test_theory.py               # 13 pytest unit tests across solvers, theory & edge cases
├── make_figures.py                  # Generates Figures 1–4 (PDF) from outputs/data_exp0*.npz
├── run.py                           # Unified CLI runner for tests, experiments, figures & logs
└── outputs/                         # Generated summary.json, run.log, data_exp0*.npz & figures/
```

---

## 3. Module-by-Module Technical Reference

### `core/ising.py` — Exact Gibbs Evaluators
Provides four exact evaluators returning $(C, D^{(0)}, D^{(1)})$ and relative growth rates $g(W)$:
* **`Exact2NSolver(n_vertices, edges, max_n=16)`**: Vectorized log-sum-exp Boltzmann summation over all $2^N$ spin configurations for arbitrary simple graphs (automatically switching cavity evaluation to memory-bounded per-edge chunking when $M \cdot 2^N > 4\times 10^6$). Rejects self-loops and duplicate edges via `validate_simple_graph`.
* **`ForestSolver(n_vertices, edges)`**: Exact $O(M)$ reduction on any finite forest via root-spin bond independence (Proposition 2, Eq. 7); validates acyclicity via union-find (`_is_forest`).
* **`exact_path_loads(W, beta)` / `exact_path_g(...)`**: Allocation-light $O(M)$ evaluator specialized for ordered paths $P_N$ ($M = N-1$).
* **`exact_cycle_loads(W, beta)` / `exact_cycle_g(...)`**: Exact $O(N)$ evaluation on periodic cycles $C_N$ ($N \geq 3$) exploiting the two-element $\mathbb{F}_2$ cycle space $\{\emptyset, E\}$. Uses division-free prefix/suffix products of $\tanh(\beta W_e)$ so zero and tiny ($10^{-16}$) weights remain numerically finite without `NaN`.
* **`path_lyapunov(W, beta, gamma, alpha_self, mu)`**: Evaluates the exact path-forest Lyapunov functional $\mathcal{L}_{\mathrm{path}}(W^2)$ at $\kappa = 0$ (Theorem 7(a), Eq. 25) using adaptive quadrature (`scipy.integrate.quad`).

### `core/ode.py` — Unclamped Log-Space Integrator & Combinatorics
* **`integrate_log_ode(...)`**: Integrates $\frac{du_e}{d\tau} = g_e(e^u)$ in log-weights $u_e = \ln W_e$ using SciPy's `RK45` (`max_step = 25.0`), supporting fixed or escalating `chunk_tau` early-stopping intervals and a terminal blow-up event at `w_blowup = 25.0`.
  * **Unclamped log-space (`_safe_exp_weights`)**: Log-weights $u_e$ are **never clamped or shifted**; only when evaluating $g_e(W)$ are entries with $u_e \leq -700$ mapped to $W_e = 0.0$. This preserves exact exponential separation ordering even at $\sigma = 250$ ($W_e(0) \sim e^{-250}$).
  * **Convergence criterion**: Requires $|g_e(W)| < g_{\mathrm{tol}}$ ($10^{-6}$) on all active edges ($W_e > \theta_{\mathrm{active}}$) and $g_f(W) \leq g_{\mathrm{inact\_tol}}$ ($10^{-6}$) on all inactive edges ($W_f \leq \theta_{\mathrm{active}}$).
* **Combinatorial & cluster utilities**:
  * `greedy_matching`: Sequential greedy matching in ascending order of $x_e$ (stable `mergesort`).
  * `is_matching`, `is_maximal_matching`: Graph-degree and maximality checks.
  * `path_edges`, `cycle_edges`: Canonical edge constructors.
  * `path_cluster_stats`: Exact $O(M)$ sentinel-padded run-length extraction of `p_cut`, unmatched-vertex fraction `u_frac`, `n_isolated`, `S_max`, `S_max_frac`, `mean_L_active` ($L \geq 2$), and `mean_L_all`.

### `core/theory.py` — Exact Analytical Formulas
Implements high-precision root-finding (`scipy.optimize.brentq`) and closed-form expressions for:
* **Dimer & matching thresholds**: `dimer_f`, `dimer_saddle_node`, `y_star`, `phi_profile`, `mu_mm`, `mu_bridge`, `invasion_gap_lambda0`.
* **Triangle wedge $\mathcal{W}_{\mathrm{tri}}$ (Theorem 3)**: `in_triangle_wedge`, `triangle_C`, `triangle_one_minus_C`, `triangle_C_prime`, `triangle_R`, `triangle_mu`, `triangle_mu_prime`, `x_tri_threshold`, `mu_tri`, `x_tri_star`, `triangle_eigs`, `x_tri_invasion` ($\widetilde\gamma > 1$), and `triangle_x_inf` ($T\to\infty$).
* **Padovan, subshift & RSA constants (Propositions 3–4, Corollary 1)**: `RHO_PADOVAN` ($\approx 1.324718$), `C_PADOVAN`, `U_PADOVAN` ($\approx 0.177009$), `U_FLORY` ($e^{-2} \approx 0.135335$), `SFT_MATRIX` ($M_\Sigma$), `H_TOP_SUBSHIFT`, `PARRY_PI`, `U_PARRY`, and `padovan_counts`.
* **Infinite chain $P_\infty$ & $\kappa = 0$ closure (Theorems 4–6, Proposition 5)**: `w_peierls_dimless`, `mu_peierls`, `chain_g`, `chain_uniform_upper`, `chain_pitchfork_coeff` ($C_{\mathrm{PF}}$), `period2_point`, `period2_curve`, `k0_period2_dz_derivs`, `k0_pair_energy` ($E(q,b)$), `maxwell_delta`, `mu_maxwell` ($\mu_M$), and `maxwell_coex_rhs`.

---

## 4. Mapping Between Scripts, Experiments, and Paper Results

| Script / Target | Paper Reference | What It Computes / Verifies | Outputs |
| :--- | :--- | :--- | :--- |
| `tests/test_theory.py` (`--test`) | Props. 2–5, Lemmas 4–6, Thms. 2–8, Cor. 1 | **13 unit tests**: solver equivalence ($\leq 10^{-14}$), GKS gap on $K_4$, cycle-to-path limit, tiny weights ($10^{-16}$), thresholds, thermal limits, Lemma 4 & Thm. 5 grid, Eq. (22) & $C_{\mathrm{PF}}$, Padovan/SFT/Parry, unclamped greedy ($P_6, K_4$), Lyapunov descent on $P_6$, $\mathcal{W}_{\mathrm{tri}}$ & $\kappa=0$ Maxwell checks | stdout / `run.log` |
| `exp01` (`atlas`) | Sec. III.B, Thm. 2, App. E | Generates all nonisomorphic connected graphs ($2 \leq N \leq 7$; OEIS A001349, 995 graphs) via 1-WL individualization–refinement (+ optional `networkx` isomorphism audit over 278 candidate pairs); performs **92,833** exact $2^N$ checks at $(\beta,\gamma,\kappa,\alpha_{\mathrm{self}})=(1,1,0.8,1.2)$ and **17,702** at $(1,1,0.5,0,1.0)$ (`0` mismatches); runs 36-start ODE census on all 142 graphs ($2\leq N\leq 6$, $\mu=0.10$, $\tau_{\max}=1500$, $\theta_{\mathrm{active}}=10^{-5}$) | `summary.json` |
| `exp02` (`bistability`) | Sec. IV.A–B, Thms. 4–5, Fig. 2 | Thresholds ($\mu_{\mathrm{mm}}, \mu_{\mathrm{P}}, \mu_{\mathrm{bridge}}$), $C_6$ and $C_4+K_1$ growth curves, global period-2 continuation, determinant identity Eq. (22) ($9.02\times 10^{-17}$), $C_{\mathrm{PF}}$ check ($6.06\times 10^{-7}$), $\kappa$-crossing ($\kappa_\times = 0.795069$), $(A_{\mathrm{br}},\kappa)$ grid audit & thermal melting table | `data_exp02.npz` |
| `exp03` (`hysteresis`) | Sec. IV.C, Table 1, Fig. 3, App. E | $C_{500}$ quasi-static hysteresis ($\Delta\mu=0.0125$, $\Delta\tau=1500$, $\epsilon_{\mathrm{seed}}=10^{-4}$, downward perturbed weights floored at $10^{-8}$, $\theta_{\mathrm{active}}=10^{-5}$); ensemble-resolved FSS (`Uniform`, `Log-unif`, `Near-homog`) on $P_{500}, P_{2000}, P_{8000}$ ($\tau_{\max}=5000$, $\theta_{\mathrm{active}}=10^{-4}$); $\mu=0.10$ cross-threshold sensitivity ($10^{-3},10^{-4},10^{-5}$) on $P_{500}$ ($n=30$, $\tau_{\max}=10{,}000$, $\theta_{\mathrm{active}}=10^{-5}$) | `data_exp03.npz` |
| `exp04` (`greedy`) | Sec. V.B, Thm. 8, Cor. 1, Fig. 4(a,b) | Unclamped $W_e(0)=e^{-\sigma x_e}$ ($x_e\sim U(0,1)$) greedy selection ($n=100$) on $P_{30}, K_4, C_6$ up to $\sigma=250$ ($\tau_{\max}=\max(2000, 1.5\sigma/\mu+800)$, $\theta_{\mathrm{active}}=10^{-5}$); Flory RSA crossover ($n=60$) on $P_{200}, P_{500}, P_{1000}$ ($\tau_{\max}=\max(3500, 1.5\sigma/\mu+1500)$) with provisional $u_{\mathrm{all}}$ ($W>10^{-3}$) survivorship audit; $\sigma=1.0$ length scaling ($P_{10}\text{--}P_{200}$, $n=60$, $\tau_{\max}=4000$) | `data_exp04.npz` |
| `exp05` (`diagnostics`) | Sec. IV.C, Sec. V.B, Fig. 4(c), App. E | $\mu=0.20$ `Near-homog` boundary-front tests on $C_{500}, P_{500}, P_{501}$ ($n=3$, $\tau_{\max}=8000$, $\theta_{\mathrm{active}}=10^{-4}$) & front snapshot trajectory on $P_{500}$; bistable threshold audit on $P_{500}$ ($\mu\in\{0.25, 0.35\}$, $n=15$, $\tau_{\max}=8000$, $\theta_{\mathrm{active}}=10^{-4}$); Fig. 4(c) fixed-$\sigma\in\{1,5\}$ length scaling across $P_{10}\text{--}P_{200}$ ($n=100$, $\tau_{\max}=5000$, $\theta_{\mathrm{active}}=10^{-5}$) | `data_exp05_front.npz`, `data_exp05_fig4c.npz` |
| `exp06` (`supplements`) | Lem. 2, Thm. 3, Props. 4–6, Thm. 6 | Finite-difference Jacobian & ODE checks for Lemma 2 (`K_2+K_1`, `C_3+K_1`), Prop. 6 (`K_{1,3}`, chord, `K_4`-host, `K_{1,4}`), Thm. 3 ($\mathcal{W}_{\mathrm{tri}}$, basin witness, boundary $a+3\kappa=1$, $T^2$ & $T^{2/3}$ scalings), Prop. 4 (SFT, Beatty code), Lem. 5 / Prop. 5, and Thm. 6 ($\mu_M$, $N_{\mathrm{trunc}}=199$ half-chain & two-phase coexistence) | `data_exp06.npz` |

---

## 5. Installation & Requirements

Required packages:
- **Python** $\geq 3.11$ (tested on **3.13.5**)
- **NumPy** (tested on **2.2.4**)
- **SciPy** (tested on **1.15.3**)
- **pytest** (unit tests)
- **Matplotlib** (figure generation in `make_figures.py`)

Optional:
- **NetworkX** (used in `exp01` to independently cross-check the 1-WL connected graph atlas via `nx.is_isomorphic`; skipped cleanly if not installed)

```bash
pip install numpy scipy pytest matplotlib networkx
```

---

## 6. Usage & Reproduction Commands

All workflows are driven through `run.py`. Results are written incrementally to `outputs/summary.json`, progress logs to `outputs/run.log`, binary datasets to `outputs/data_exp0*.npz`, and figures to `outputs/figures/`.

### List available targets
```bash
python3 run.py --list
```

### 1. Fast sanity check (recommended first)
Runs all 13 unit tests (`pytest -v`), exact analytical verification modules (`exp02` + `exp06`), or a fast `--quick` smoke test of the entire pipeline:
```bash
# Unit tests only
python3 run.py --test

# Analytical theory & supplementary verification suites
python3 run.py --exp 2 6

# Fast smoke test of pytest + all 6 experiments + Figures 1–4
python3 run.py --all --quick --figures --fresh-log
```

### 2. Running individual experiments (full production scale)
Experiments can be selected by ID (`1`–`6`) or alias (`atlas`, `bistability`, `hysteresis`, `fss`, `greedy`, `rsa`, `diagnostics`, `supplements`):
```bash
python3 run.py --exp 1            # Atlas (N<=7) & ODE census (N<=6)
python3 run.py --exp 2            # Exact thresholds, period-2 & Thm. 5
python3 run.py --exp 3            # C_500 hysteresis, P_N FSS & mu=0.10 audit
python3 run.py --exp 4            # Greedy matching & Flory RSA crossover
python3 run.py --exp 5            # Boundary fronts, bistable audit & Fig. 4(c)
python3 run.py --exp 6            # Supplementary M1-M10 verification
```

### 3. Full paper reproduction (tests + all experiments + Figures 1–4)
```bash
python3 run.py --all --figures --fresh-log
```
*(Running `python3 run.py` with no flags defaults to `--all` without `--figures`; add `--skip-tests` to bypass `pytest`, or `--outdir <path>` to target a custom directory).*

### 4. Regenerating figures from existing `.npz` data
```bash
python3 run.py --figures
```

---

## 7. Reproducibility & Determinism Notes

- All stochastic initializations use explicit `numpy.random.default_rng` seeds (`202601` in `exp01`, `202603` in `exp03`, `202604` in `exp04`, `4242`/`7`/`12345`/`20261226` in `exp05`, `314` in `exp06`, and `42`/`7`/`99` in `tests/test_theory.py`).
- Running `python3 run.py --exp <id>` updates only the corresponding section and `last_run_meta` inside `outputs/summary.json`, preserving previously stored experiment entries.
```
