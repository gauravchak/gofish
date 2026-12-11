# How We Rank 18 Bots: Paired Duplicate Deals, Online Convex Optimization & Nash Averaging

Ranking AI agents in a stochastic hidden-information card game is surprisingly subtle. In **Two-Sets-of-3**, two equally skilled players will win and lose streaks of games purely because of the deal. If you evaluate 18 bots naively with unpaired games — or by pitting everyone against one fixed opponent — you either burn hundreds of thousands of games fighting card-luck noise, or you crown the wrong champion.

This guide explains the exact statistical and **Online Convex Optimization (OCO)** pipeline implemented in [`ml/oco_ranking.py`](../ml/oco_ranking.py) and [`scripts/benchmark_advantage.py`](../scripts/benchmark_advantage.py).

---

## 1. The Variance Problem — and Paired Duplicate Cancellation

Suppose Bot A has a genuine **+1.5% win-rate edge** over Bot B (`51.5%` vs `48.5%`).

- In **unpaired single games**, each game is a Bernoulli coin flip with variance $\approx 0.25$. Over $N$ total games, $\mathrm{Var}(\hat{p}_{\text{unpaired}}) \approx \frac{1}{4N}$.
- In **paired duplicate deals** (borrowed from Duplicate Bridge), every shuffled deck is played **twice** with seats swapped ($N/2$ pairs = $N$ total games):
  - **Game 1:** Bot A sits Seat 0, Bot B sits Seat 1.
  - **Game 2:** Bot B sits Seat 0, Bot A sits Seat 1 (exact same starting hands and deck order).

Because one seat often receives a much stronger draw sequence, roughly **66%–70% of deals between closely matched bots split `1–1`** ($q \approx 0.30\text{--}0.34$ decisive sweep rate, and even lower $q$ in luckier matchups) — both bots win in the lucky seat and lose in the unlucky seat. Those `1–1` splits cancel out!

### Exact Variance Math (Accounting for 2 Games per Pair)
Let $q$ be the decisive-sweep rate ($2\text{--}0$ or $0\text{--}2$). For each pair score $S \in \{0, 0.5, 1\}$ near 50/50, $\mathrm{Var}(S) \approx q/4$. Over $N/2$ pairs ($N$ total games):
$$\mathrm{Var}(\bar{S}) \approx \frac{q/4}{N/2} = \frac{q}{2N} = \mathbf{2q} \cdot \mathrm{Var}(\hat{p}_{\text{unpaired}})$$
Because each pair costs **2 games**, the sample-efficiency gain is **$\frac{1}{2q}$** (not $1/q$):
- At GoFish's empirical close-bot decisive rate **$q \approx 0.32$** (`~68%` splits), paired duplicate deals reduce standard error from `0.71%` to **`0.57%`** over 5,000 games — equivalent to **~1.6× fewer games** (and up to **2.5× fewer games** when $q = 0.20$).

### Why We Fit Bradley-Terry on Decisive Sweeps (Not Raw Single Games)
This separates two distinct statistical wins:
1. **Pairing** cancels seat/deal luck to reduce estimation variance by $2q$.
2. **Conditioning BTL on decisive sweeps (`2–0` vs `0–2`)** removes the strong **negative correlation** between Game 1 and Game 2 of the same deal. Treating correlated single games as independent Bernoulli trials mis-calibrates the Fisher Information Matrix and Elo confidence intervals. Conditioning on decisive deals yields genuine **independent Bernoulli($p_{ij}^{\text{dec}}$)** trials across distinct deck seeds — and we aren't "throwing away" `1–1` splits: splits are ancillary for the skill gap $\theta_i - \theta_j$ and still enter experimental design through the decisive rate $q_{ij}$.

We also track two intuitive paired-data metrics:
- **Excess Advantage / 100 deals** $= 100 \times \frac{\text{sweeps}_{2\text{--}0} - \text{sweeps}_{0\text{--}2}}{\text{total pairs}}$
- **McNemar $z$-score** $= \frac{\text{sweeps}_{2\text{--}0} - \text{sweeps}_{0\text{--}2}}{\sqrt{\text{sweeps}_{2\text{--}0} + \text{sweeps}_{0\text{--}2}}}$ (exact paired-data significance test)

---

## 2. Why Neither "Everyone vs. Baselines" Nor "Nearest-Neighbor Only" Is Optimal

Once we have $K = 18$ bots, which pairs $(i, j)$ should play each other under a finite compute budget?

Model each bot with a latent skill rating $\theta_i \in \mathbb{R}$ under the **Bradley-Terry-Luce (BTL)** model, where the probability that bot $i$ sweeps bot $j$ on a decisive deal is:

$$p_{ij}(\theta) = \sigma(\theta_i - \theta_j) = \frac{1}{1 + e^{-(\theta_i - \theta_j)}}$$

For any allocation $w_{ij} \ge 0$ of duplicate pairs across matchups ($\sum_{i<j} w_{ij} = 1$), the penalized negative log-likelihood is **strictly convex**, and its **expected Fisher Information Matrix (FIM)** per duplicate pair is a weighted graph Laplacian:

$$I(\theta; w) = \sum_{i < j} w_{ij} \, \underbrace{q_{ij} \, p_{ij}(\theta)\big(1 - p_{ij}(\theta)\big)}_{v_{ij}(\theta)} \, (e_i - e_j)(e_i - e_j)^\top$$

*(Note: when fitting the MLE, `fit_bradley_terry_mle()` uses the **observed** Hessian with realized decisive counts $n_{ij} p_{ij}(1-p_{ij})$; when planning the next round, experimental design uses the **expected** Fisher gain per duplicate pair replacing $n_{ij}$ with $w_{ij} q_{ij}$.)*

Here $q_{ij}$ is the decisive-sweep rate (~`0.28–0.35` for evenly matched bots, rising toward `0.90–0.99` on blowouts like `RL vs. Novice/Random`), while $p_{ij}(1 - p_{ij})$ is the **Bernoulli information curve**:

| Matchup Closeness ($p_{ij}$) | $p_{ij}(1 - p_{ij})$ | Relative Information / Decisive Sweep |
| :--- | :---: | :---: |
| **50% / 50%** (evenly matched) | `0.2500` | **1.00× (maximum)** |
| **70% / 30%** (1 tier apart) | `0.2100` | 0.84× |
| **95% / 5%** (RL vs. Novice) | `0.0475` | **0.19× (5.3× less info)** |
| **99.3% / 0.7%** (RL vs. Random) | `0.0069` | **0.03× (36× less info)** |

Looking at the Fisher Graph Laplacian immediately reveals why both naive tournament designs are suboptimal:

1. **Star Graph (everyone plays only `Heuristic` & `Tree 1-Ply`):**
   - Wastes games on blowouts (`Random`/`Novice` vs. `Heuristic`) where $p(1-p) \approx 0$.
   - Never directly compares two top RL bots — estimating $\theta_A - \theta_B$ takes a **2-hop path** ($A \to \text{Anchor} \to B$), incurring **2× variance per edge (4× variance for equal total game budget)** even before accounting for blowout losses, and hiding direct head-to-head style matchups!
2. **Path Graph (strictly nearest-neighbor chain $1\text{--}2, 2\text{--}3, \dots, 17\text{--}18$):**
   - Keeps $p_{ij}(1-p_{ij})$ high, *but* a 1D chain behaves like **resistors in series** (a 1D random walk): $\mathrm{Var}(\hat{\theta}_1 - \hat{\theta}_K) = (K-1)\sigma^2$, and the graph's algebraic connectivity shrinks as $\lambda_2(L) \sim O(1/K^2)$. Small local errors accumulate into global Elo drift across tiers!

---

## 3. Locally D-Optimal Experimental Design via Online Frank-Wolfe

For a fixed rating estimate $\hat{\theta}_t$, minimizing the joint uncertainty volume of the entire 18-bot rating vector is a **convex optimization problem** over the simplex of matchup allocations $w \in \Delta^{\binom{K}{2}}$:

$$\min_{w \in \Delta} \; f(w) = -\log \det\!\big(I(\hat{\theta}_t; w) + \lambda I\big)$$

Because $I(\theta; w)$ depends on unknown $\theta$, updating $\hat{\theta}_t$ after each round yields **sequential locally D-optimal design** (plug-in $\hat{\theta}_t$). For each convex subproblem, **Online Frank-Wolfe (Conditional Gradient)** has a remarkably clean closed-form linear minimization oracle (by Jacobi's formula):

$$\Delta^{\text{D-opt}}_{ij} = \underbrace{q_{ij}\,\hat{p}_{ij}(1 - \hat{p}_{ij})}_{\text{match closeness (peaks at 50/50)}} \;\times\; \underbrace{(e_i - e_j)^\top \Sigma_t (e_i - e_j)}_{\text{current Elo-gap variance}}$$

where $\Sigma_t = H_t^{-1}$ is the current inverse observed Fisher matrix!

### Why This Single Formula Beats Both Star and Path Graphs
- **Factor 1 ($q_{ij}\hat{p}_{ij}(1-\hat{p}_{ij})$)** automatically avoids blowouts and concentrates matches on closely ranked contenders.
- **Factor 2 ($(e_i - e_j)^\top \Sigma_t (e_i - e_j)$)** is the exact **effective resistance** between bot $i$ and bot $j$ in the Fisher graph — whenever drift starts building across tiers, this term automatically inserts a **cross-tier shortcut bridge**!

### Three Practical Engineering Upgrades in `ml/oco_ranking.py`
Pure unweighted D-optimal batch selection (`top_focus_weight=0, cost_exponent=0`) using greedy rank-1 **Sherman-Morrison** updates maximizes monotone submodular $\log\det(I + \Delta I)$ and therefore achieves a provable **$(1 - 1/e)$ submodular batch approximation**. In production, `select_next_matchups()` keeps that exact Sherman-Morrison backbone and adds two pragmatic tilts tailored to our 18-bot pool:

1. **Exact Rank-1 Sherman-Morrison Batching (No Redundant Parallel Picks):**
   We dispatch 6 distinct matchups per adaptive round across 12 CPU workers. After selecting each matchup $(i^*, j^*)$ for $m$ duplicate pairs, we immediately update the projected covariance:
   $$\Sigma \leftarrow \Sigma - \frac{a \, (\Sigma d)(\Sigma d)^\top}{1 + a \, d^\top \Sigma d}, \qquad d = e_{i^*} - e_{j^*}, \quad a = m \cdot q_{i^* j^*}\hat{p}_{i^* j^*}(1 - \hat{p}_{i^* j^*})$$
2. **Top-Tier Overlapping-CI Focus (Chernoff-Inspired Tilt):**
   We care most about certifying **who is #1** and separating the top contenders. Using the Gaussian tail bound $\Phi(-z) \le \tfrac{1}{2}e^{-z^2/2}$ on pairwise misranking probability, we multiply $\Delta^{\text{D-opt}}_{ij}$ by:
   $$\text{boost}_{ij} = 1 + \alpha \cdot \tau_{ij} \exp\!\big(-\tfrac{1}{2} z_{ij}^2\big), \qquad z_{ij} = \frac{|\hat{\theta}_i - \hat{\theta}_j|}{\sqrt{(e_i - e_j)^\top \Sigma (e_i - e_j)}}$$
   where $\tau_{ij} = 1.0$ if both bots are in the top-8 tier, `0.35` if one is in the top-8, and `0.0` otherwise ($\alpha = 2.0$).
3. **Cost-Aware Information per CPU-Second:**
   Lightweight MLP bots (`rl_q_learning`, `rl_deepsets`) play ~200+ games/sec across 12 cores, while lookahead search bots (`tree_2ply`, `ismcts`, `rl_alphazero`) are ~10–30× slower. Dividing the acquisition score by $\max\!\big(0.25,\, \tfrac{1}{2}(\tilde{c}_i + \tilde{c}_j)\big)^{0.5}$ (where $\tilde{c}_i$ is median-normalized per-pair wall time) maximizes **Fisher information per wall-clock second** without starving slower search bots.

*(Note: Once the overlapping-CI tilt and cost discounting are active, the acquisition score is a principled practical heuristic built on the D-optimal Frank-Wolfe / Sherman-Morrison engine rather than pure unweighted submodular $\log\det$ maximization.)*

---

## 4. Exact Convex Bradley-Terry MLE & Calibrated Confidence Intervals

After each round, `fit_bradley_terry_mle()` solves the globally convex penalized log-likelihood to machine precision ($\|\nabla \mathcal{L}\|_\infty < 10^{-9}$) using **damped Newton-Raphson with Armijo backtracking line search** (converges in ~6–10 iterations, `< 1 ms` for $K = 18$).

We anchor **Elo = 1000.0** to the mean of our two fixed baselines (`Heuristic` and `Tree 1-Ply`):
$$\text{BT-Elo}_i = 1000 + \frac{400}{\ln 10} \big(\hat{\theta}_i - \tfrac{1}{2}(\hat{\theta}_{\text{heur}} + \hat{\theta}_{\text{tree1}})\big)$$

> **Interpreting Decisive-Sweep BT-Elo in raw games:** Because BTL is fitted on *decisive sweeps* rather than correlated single games, Elo gaps are ~3× sharper than single-game Elo. At GoFish's typical $q \approx 0.32$, **`+50 BT-Elo`** corresponds to a **`57.1%` decisive-sweep win rate**, which equals **`52.3%` raw single-game win rate** (`+4.5` excess sweeps per 100 deals).

Because we have the exact inverse observed Fisher matrix $\Sigma = H^{-1}$, every bot gets an **exact asymptotic 95% confidence interval** relative to the `1000.0` baseline anchor:
$$\text{CI}_{95}(\text{BT-Elo}_i) = 1.96 \times \frac{400}{\ln 10} \sqrt{(e_i - a)^\top \Sigma (e_i - a)}, \qquad a = \tfrac{1}{2}(e_{\text{heur}} + e_{\text{tree1}})$$
*(Because `a` is the 2-bot average of `Heuristic` and `Tree 1-Ply`, each individual baseline still has a small non-zero SE relative to their midpoint!)*

---

## 5. Checking for Rock-Paper-Scissors: Approximate Nash Averaging via Hedge (OMD)

Bradley-Terry assumes **transitivity** (if $A > B$ and $B > C$, then $A > C$). What if Bot A beats Bot B, Bot B beats Bot C, and Bot C beats Bot A?

To detect and quantify non-transitivity, `compute_nash_averaging()` implements **Approximate Nash Averaging** inspired by Balduzzi et al. (ICML 2018, *"Re-evaluating Evaluation"*):

1. Build the $K \times K$ antisymmetric payoff matrix $M_{ij} \in [-0.5, 0.5]$ (blending direct empirical H2H decisive win rate with the BTL prior so sparse cells stay low-variance).
2. Treat $(M, -M)$ as a symmetric two-player zero-sum meta-game and run **Online Mirror Descent / Hedge (Exponentiated Gradient)** for $T = 2{,}500$ iterations with anytime step size $\eta_t = \sqrt{(\ln K)/t}$, averaging pre-update iterates $\bar{p} = \frac{1}{T}\sum_{t=1}^T p^{(t)}$ (Freund-Schapire):
   $$p^{(t+1)}_i \propto p^{(t)}_i \exp\!\big(\eta_t (M p^{(t)})_i\big)$$
   This guarantees an $O(\sqrt{(\ln K)/T})$-approximate Nash equilibrium (and coincides with the Max-Entropy Nash equilibrium whenever the equilibrium is unique or clone-symmetric).
3. Report:
   - **Nash Weight (`nash_weight_pct`)**: probability assigned to each bot in the equilibrium mixture (on a pure Rock-Paper-Scissors cycle, Hedge assigns **33.3%** to each; when one bot strictly dominates, weight concentrates near 100% on the champion).
   - **Standardized Non-Transitivity Diagnostic (`max_nontransitivity_z`)**: across all well-sampled direct matchups ($n_{\text{dec}} \ge 30$), ranks deviations by standardized $z$-score $|p^{\text{obs}}_{ij} - \hat{p}^{\text{BT}}_{ij}| / \sqrt{\hat{p}^{\text{BT}}_{ij}(1 - \hat{p}^{\text{BT}}_{ij}) / n_{\text{dec}}}$ so ordinary binomial sampling noise isn't mistaken for a Rock-Paper-Scissors cycle.

---

## 6. Why Two Stages? (Immutable Anchor + Adaptive OCO Playoff)

Wait — if Stage 2's D-Optimal graph is more efficient than a Star Graph, why does [`scripts/benchmark_advantage.py`](../scripts/benchmark_advantage.py) still run Stage 1 first?

Because **Stage 1 and Stage 2 solve two different engineering needs**:
- **Stage 1 (Fixed Baseline Anchor, 5,000 games/bot)** gives an **immutable PR-to-PR historical yardstick** ("did 30-feature DDQN beat 24-feature DDQN against the exact same `Heuristic` + `Tree 1-Ply` pool?") while simultaneously warm-starting $\hat{\theta}_0$, decisive rates $q_{ij}$, and per-bot CPU costs $c_i$ cleanly.
- **Stage 2 (Online Frank-Wolfe Adaptive Playoff, 12,000 extra H2H games)** invests all marginal compute exactly where Stage 1 is weakest — direct head-to-head tiebreakers among overlapping top contenders plus cross-tier Fisher bridges!

```text
Stage 1: Fixed Baseline Anchor (5,000 paired duplicate games / bot)
   ├── Evaluates all 18 bots vs Heuristic (2,500g) + Tree 1-Ply (2,500g)
   ├── Preserves apples-to-apples historical Excess Advantage across PRs
   └── Warm-starts Bradley-Terry MLE, Fisher matrix I_0, q_ij, and CPU costs c_i
         │
         ▼
Stage 2: Online Frank-Wolfe Adaptive Playoff (10 rounds × 6 pairs × 200g = 12,000g)
   ├── Round r: Fit convex BTL MLE -> Compute Sigma_r = H_r^{-1}
   ├── Select 6 diverse pairs via Sherman-Morrison D-Optimal + CI-Boost + Cost
   ├── Play 100 unseen duplicate deals (200 games) per pair in parallel
   └── Repeat -> watch log det(I) climb and top-tier 95% CIs shrink!
         │
         ▼
Final Output -> models/advantage_leaderboard.json & http://localhost:7171/league
   ├── Ranked by OCO Bradley-Terry Elo (±95% CI)
   ├── Fixed-baseline Excess/100, Decisive Win%, and McNemar z
   └── Hedge Nash Equilibrium weights + Key Head-to-Head Playoff table
```

### Reproducing the Benchmark
```bash
# Full Two-Stage Official Benchmark (Stage 1: 5,000g/bot + Stage 2: 12,000 adaptive OCO H2H games)
python3 -m scripts.benchmark_advantage --pairs-per-opp 1250 --oco-rounds 10

# Quick smoke run (fast preview)
python3 -m scripts.benchmark_advantage --pairs-per-opp 50 --oco-rounds 4 --oco-pairs-per-match 25
```

### Visual Explainer
Render the accompanying ManimCommunity animation explaining this entire pipeline (zero LaTeX required):
```bash
python3 -m animations.render_all --scene OCORankingScene --quality high
```

---

## 7. Empirical Results on GoFish's 18-Bot Pool

Running the full Two-Stage pipeline (`--pairs-per-opp 1250 --oco-rounds 10`, ~102,000 total evaluation games across 12 CPU cores):

- **Stage 2 Speed & Efficiency:** All 10 adaptive Online Frank-Wolfe rounds (`12,000` paired duplicate H2H games) completed in **34 seconds** and increased the Fisher log-determinant $\log\det(I)$ from **`80.89` → `88.98`** (**`+8.09`**).
- **Top Contenders Separated:**
  - **#1 `RL Ensemble — Soft Prob (Top-5)`:** **`1031.0 ± 20.9` BT-Elo**, **`+3.24 / 100`** Excess Advantage (`54.7%` decisive, `51.61% ± 0.59%`, **McNemar $z = +2.75$**, $p < 0.006$).
  - **#2 `RL Bot — Double DQN`:** **`1028.6 ± 18.0` BT-Elo**, **`+2.08 / 100`** Excess, **`61.3%` Nash Weight** (strongest direct H2H core across 4,800 adaptive OCO games).
  - **#3 `RL Ensemble — Mode Vote (Top-5)`:** **`1027.4 ± 19.9` BT-Elo**, **`+1.92 / 100`** Excess, **`23.1%` Nash Weight**.
  - **#4 `RL Bot — PPO Policy Gradient`:** **`1022.0 ± 18.1` BT-Elo**, **`+2.60 / 100`** Excess (**McNemar $z = +2.19$**, $p < 0.03$).
  - **#5 `RL + Tree Bot (AlphaZero-Lite)`:** **`1018.1 ± 20.0` BT-Elo**, outranking **#6 `Tree Bot (2-Level)`** (`1016.0 ± 24.5`) while running **5.4× faster**.
- **Transitivity Verified:** Standardized non-transitivity peaked at **`max_nontransitivity_z = 1.62`** (`p > 0.10`, across `rl_grpo_xray` vs `bold_collector`, 66 decisive sweeps), confirming that Two-Sets-of-3 bot strength is predominantly transitive rather than a strong Rock-Paper-Scissors cycle!

