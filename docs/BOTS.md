# How the Computer Players Think (From Rules to PyTorch RL, Search, & Ensembles)

> **The big idea:** Every computer player in this repo — from a coin-flipping starter bot to an AlphaZero-style neural search bot — plugs into the exact same two-method interface in [`bots/base.py`](../bots/base.py): `choose_draw(obs)` and `choose_discard(obs)`. That lets you start simple, benchmark fairly, and swap in stronger AI without changing a single line of the game engine.

*(For the statistical & Online Convex Optimization math behind how we rank all 18 bots, see **[How We Rank 18 Bots](RANKING.md)**.)*

---

## 1. Non-ML (Classical AI) Bots & Personalities (`bots/`)

Classical bots use hand-crafted card math, Bayesian belief sampling, and game-tree search instead of learned neural weights. They require zero training data and run cleanly even without PyTorch installed.

### Random Bot — Starter (`bots/base.py`)
**Lead:** Picks uniformly at random among legal moves, giving brand-new players a stress-free warm-up game.

- **How it works:** Calls `random.choice(obs['legal_actions'])` on both `DRAW` and `DISCARD`.
- **Role:** Baseline `800` Elo anchor for **Auto-Match by Elo** and RL benchmarks.

### Beginner Bot — Very Easy (`bots/novice.py`)
**Lead:** Mimics a human playing their first few hands — spots obvious winning cards, protects finished sets most of the time, and otherwise plays casually.

- **How it works:** Always takes `Shown` (`'S'`) if it immediately wins the game, notices a first-set-completing Shown card only 20% of the time (`take_set_prob = 0.20`), protects complete 3-card sets 60% of the time (`keep_set_prob = 0.60`), and otherwise discards casually at random without tracking pairs or dead cards.
- **Role:** Smooth stepping stone (`920` Elo) between Random and Heuristic play.

### Heuristic Bot — Easy (`bots/heuristic.py`)
**Lead:** Evaluates every 6-card hand mathematically by counting live winning outs across all 100 valid 3-card sets in a 52-card deck.

- **How it works:**
  - A 52-card deck has exactly **100 valid 3-card sets** (52 three-of-a-kinds + 48 suited sequences).
  - Any 6-card hand can be split into two 3-card groups in only **10 ways** (`C(6,3) / 2`).
  - `score_hand()` checks all 10 splits, counts how many **unseen cards** (not in your hand or buried in the discard pile) complete each group, and tracks what the next player picked from `Shown` so it avoids feeding them helpful cards.
- **Trade-off:** Instant (`0-ply`, no lookahead), baseline anchor — strong fundamentals, but blind to multi-turn probabilities.

### Human-Like Bot Personalities (`bots/personalities.py`)
**Lead:** Three distinct playstyles that make solo and mixed family-plus-bot games feel like playing against real personalities:

1. **🎯 Bold Collector (`bold_collector`, #8 overall, `1006.5` BT-Elo, `+1.00/100`):** Aggressively snatches `Shown` cards whenever they improve hand synergy — surprising benchmark finding: controlled aggression beats both `Heuristic` and `Tree 1-Ply`!
2. **⚡ Speed Runner (`speed_runner`, #9 overall, `1005.0` BT-Elo, `+0.36/100`):** High-tempo 1-ply lookahead focused purely on finishing its own two sets as fast as possible (`danger_weight = 0.35`, `gamma = 0.78`).
3. **🛡️ Defensive Blocker (`defensive_blocker`, #16 overall, `917.1` BT-Elo, `-5.92/100`):** Cautious blocker (`danger_weight = 3.5`) that refuses to feed the next player's `Shown` pickups — proving empirically that *over-blocking* sacrifices too much tempo in Two-Sets-of-3!

### Tree Bot — 1-Level & 2-Level Expectimax (`bots/tree_bot.py`)
**Lead:** Looks 1 or 2 turns into the future using **Expectimax** search, averaging over every unseen card that could be drawn from the Hidden Deck.

- **How it works:**
  - **1-Level (`tree_1ply`, Baseline):** On `DRAW`, compares the exact value of taking `Shown` (deterministic) against the average best-discard value across every unseen card in the deck (chance node). On `DISCARD`, scores each candidate 6-card hand by simulating next turn's draw.
  - **2-Level (`tree_2ply`, #6 overall, `1016.0` BT-Elo, `+1.44/100`):** Expands the top candidate moves a second full turn ahead (`Draw 1 → Discard 1 → Draw 2 → Discard 2`) with discount factor `gamma = 0.85` so faster wins always score higher.
- **Trade-off:** Very strong without any ML, but 2-ply search is much slower (~15–40 ms/move) than a forward pass through a small neural network.

### Belief Search Bot — ISMCTS (`bots/ismcts_bot.py`)
**Lead:** Uses **Bayesian belief-weighted determinization** (`num_worlds = 16`) to explicitly simulate the next player's intervening turn before our next draw.

- **How it works:** Weights unseen cards `2.5×` more likely to sit in the opponent's hand if they connect to cards the opponent picked from `Shown`, and `0.4×` if they match cards the opponent discarded. For each candidate discard, simulates whether the opponent takes our discard and wins or upgrades on their turn.
- **Empirical Lesson (#14, `933.9` BT-Elo):** Pure heuristic belief rollouts suffer from determinization variance and lack calibrated neural leaf values — demonstrating why combining learned `V(s)` with opponent-turn survival risk in `AlphaZero-Lite` (#5, `1018.1` BT-Elo) is vastly stronger!

---

## 2. Machine Learning (PyTorch RL) Bots (`ml/`)

All `CardMLP` RL bots share an upgraded **30-feature suit-invariant & multi-player encoder** in [`ml/features.py`](../ml/features.py) and lightweight PyTorch MLPs (`CardMLP` in [`ml/nn.py`](../ml/nn.py), hidden width `64`, saved safely as `weights_only=True` checkpoints in [`models/`](../models/)).

> **Why 30 suit-invariant + multi-player features?** `9♥ 9♦ 9♠` has the exact same strategic value as `9♣ 9♦ 9♠`. Instead of feeding a neural network 52 raw card IDs, `ml/features.py` encodes:
> - **24 core structural & defense features:** `complete_sets`, `one_away_groups`, `total_live_outs`, `deck_fraction`, `opp_danger_exact`, `opp_shown_pair_synergy`, `safe_discard_score`, etc.
> - **6 Next-Gen structural & 3P/4P table features:** `multi_use_cards` (overlapping 4-card clusters like `4♥ 4♦ 4♠ 5♠`), `rank_centrality` (middle ranks 4–10 participate in more runs than edge A/2/K), `all_live_completers`, `num_players_norm` (2P/3P/4P awareness), `any_opp_shown_picks`, and `opp_pick_recency`.
> - Every `DRAW`/`DISCARD` action adds 4 action-specific features (**`AFTERSTATE_DIM = 30`, `ACTION_DIM = 34`**).
> - **Curriculum:** [`scripts/league.py`](../scripts/league.py) trains all 5 league learners across a mixed **75% 2P / 15% 3P / 10% 4P** multi-player curriculum for **100,000 games**!

Upgrading from 24/28 → **30/34 features** lifted **every single `CardMLP` RL bot** above our baseline pool (`Heuristic` + `Tree 1-Ply`) and more than doubled our #1 Excess Advantage (`+1.56/100` → **`+3.24/100`**)!

---

### 1. TD Value Bot — Live Target-Network TD Blend (`ml/td_value.py`)

**Lead:** Learns a calibrated **state value function** $V(s) \in (0, 1)$ estimating win probability from any 6-card afterstate, trained off-policy from a 50,000-transition Experience Replay buffer using live Target-Network TD bootstrapping (inspired by *TD-Gammon*).

- **The RL Theory (Why Bootstrapping Centered at `0.5` Fits Card Games):**
  - Waiting until the end of a 15-turn match to reward Turn 1 (*Monte Carlo*) is noisy because 14 random draws happen in between.
  - **TD bootstrapping** nudges $V(s_t)$ toward $V_{\text{target}}(s_{t+1})$, blended with discounted Monte-Carlo return ($\gamma = 0.96, \lambda = 0.35$):
    $$v_{\text{boot}} = 0.5 + \gamma\big(V_{\text{target}}(s_{t+1}) - 0.5\big), \qquad y_t = (1 - \lambda)\,v_{\text{boot}} + \lambda\,G_t^{\text{MC}}$$
  - Centering discounting around `0.5` pulls uncertain early-game states smoothly toward neutral 50/50 rather than `0.0` (certain loss).
- **How It Works (`ml/td_value.py`):**
  - One `CardMLP(30, 64, output='sigmoid')` paired with a Polyak-averaged target network (`target_tau = 0.005`), minimized via `F.binary_cross_entropy`.
  - With the 30-dim features, standalone `TDValueBot` jumped from `-1.12/100` to **`+1.44/100` (`1012.2` BT-Elo, #7 overall)** — while continuing to power calibrated post-game **Play Quality %** ([`game/analyzer.py`](../game/analyzer.py))!

---

### 2. Double DQN Bot — Action-Value Q-Learning (`ml/q_learning.py`)

**Lead:** Learns explicit **action values** $Q(s, a) \in (-1, 1)$ for every legal `DRAW` and `DISCARD` move in **~0.2 ms** — ranking **#2 overall (`1028.6 ± 18.0` BT-Elo, `+2.08/100`)** and holding the **highest Hedge Nash Equilibrium weight (`61.3%`)** across 4,800 adaptive H2H games!

- **The RL Theory (Fixing DQN Overestimation Bias):**
  - Standard DQN uses the *same* noisy network to pick and evaluate $\max_{a'} Q(s_{t+1}, a')$, causing systematic overestimation bias.
  - **Double DQN** decouples action selection (`online`) from action valuation (`target`):
    $$a^* = \arg\max_{a'} Q_{\text{online}}(s_{t+1}, a'), \qquad y_t = r_t + \gamma Q_{\text{target}}(s_{t+1}, a^*)$$
- **How It Works (`ml/q_learning.py`):**
  - Separate `draw_net` and `discard_net` (`CardMLP(34, 64, output='tanh')`), Polyak targets (`target_tau = 0.005`), 50,000-entry Experience Replay ([`ml/replay.py`](../ml/replay.py)), `15%` MC return blend, and Huber (`smooth_l1`) loss.

---

### 3. PPO Policy Gradient Bot — Batched Actor-Critic (`ml/policy_gradient.py`)

**Lead:** Learns a **stochastic policy** $\pi_\theta(a \mid s)$ directly, stabilized with **Proximal Policy Optimization (PPO)** and **Generalized Advantage Estimation (GAE)** — surging to **#4 overall (`1022.0 ± 18.1` BT-Elo, `+2.60/100` Excess, McNemar $z = +2.19$, $p < 0.03$)** with the 30/34-dim features!

- **The RL Theory:** Clipped surrogate objective ($r_t = \pi_\theta / \pi_{\theta_{\text{old}}}$, `clip_eps = 0.20`) prevents destructive policy steps, while an action-independent 30-dim Critic baseline $V_\phi(s_t)$ keeps GAE advantages (`gamma = 0.95`, `gae_lam = 0.90`, `64`-game batches) unbiased.

---

### 4. X-Ray GRPO Bot — Omniscient Critic + Duplicate-Deal GRPO (`ml/grpo_bot.py`)

**Lead:** Combines an **Omniscient 60-dim "X-Ray" Critic** (inspired by Suphx Mahjong AI) with **Duplicate-Deal Mirror Blending** (inspired by DeepSeek-R1 GRPO) — while keeping deployed inference 100% fair!

- **How It Works (`ml/grpo_bot.py`, `scripts/train_variance_reduced.py`):**
  - During **training only**, `xray_critic` sees **both** players' `30`-dim hands (`60` dims total) and trains on swapped-seat mirror pairs (`0.65 * raw_rew + 0.35 * mirror_net`).
  - At **play time**, `xray_critic` is discarded — the deployed Actor only sees your legal `34`-dim `obs`.
  - With the 30/34-dim upgrade, `X-Ray GRPO` climbed to **`+0.84/100` (`1002.2` BT-Elo, #10 overall)**, beating both `Heuristic` and `Tree 1-Ply` and contributing a strong diverse voice to our Top-5 Ensembles!

---

### 5. Rollout Distilled Bot — Expert Iteration / Policy Distillation (`ml/distill_bot.py`)

**Lead:** Uses a slow 16-world **Common-Random-Number (CRN) Monte-Carlo Rollout Teacher** offline (3 iterations × 600 states = 1,800 teacher states), then distills its soft EV distribution into a **0.2 ms PyTorch Student** (`CardMLP(34, 64)`).

- **Performance:** **`+0.20/100` (`1002.0` BT-Elo, #11 overall)** — beating baseline with instant inference and providing the 5th diverse paradigm in our Top-5 Ensembles.

---

### 6. AlphaZero-Lite Bot — Policy Prior + Value Net + Opponent-Risk Expectimax (`ml/alphazero_bot.py`)

**Lead:** Combines a **learned Policy prior**, a **learned Value network**, **1-level Expectimax tree search**, and **explicit opponent-turn survival risk** — ranking **#5 overall (`1018.1 ± 20.0` BT-Elo)** and **outranking `Tree Bot (2-Level)` (`1016.0`) while running 5.4× faster**!

- **How It Works (`ml/alphazero_bot.py`):**
  1. Ranks candidate discards via `0.90 * V(s') + 0.10 * P(a | s)` and expands the top-3 candidates.
  2. Models the opponent's intervening-turn win probability (`opp_win_risk` driven by `opp_danger_exact`, `opp_shown_pair_synergy`, and `opp_shown_count`):
     $$\text{Score}(s') = (1 - p_{\text{opp\_win}}) \cdot V_{\text{lookahead}}(s') + \text{defense\_delta}$$
  3. Trains its Policy nets toward $\pi_{\text{search}}$ via Cross-Entropy while training its Value net strictly on unbiased game outcomes + live target-net TD.

---

### 7. Card-Attention DeepSets Bot — Permutation-Equivariant Neural Set Encoder (`ml/deepsets_bot.py`)

**Lead:** An experimental **per-card DeepSets + Attention Pooling** architecture (`CardAttentionNet`) that operates directly on raw 10-dim per-card embeddings (rank, rank-centrality, suit-cluster count, run-neighbor flags, opponent danger) rather than hand-crafted 10-split combinatorial counts!

- **Architecture:** Per-card MLP (`10 → 48 → 48` with SiLU) → learnable attention pooling + mean pooling concatenated with a 10-dim global table context → `64`-dim head → `tanh` Q-value, trained via Double DQN + Experience Replay in `scripts/league.py`.
- **Scientific Takeaway (#15, `922.7` BT-Elo):** Pure per-card attention decisively beats `Defensive Blocker`, `Beginner`, and `Random` from raw card features alone, while demonstrating why explicit 10-split combinatorial features in `CardMLP(30/34)` still provide a massive inductive-bias advantage on 6-card set/run detection!

---

## 3. Ensemble Bots (`ml/ensemble_bot.py`)

**Lead:** Combines our **Top-5 diverse 30/34-dim RL architectures** (`TD Value`, `Double DQN`, `X-Ray GRPO`, `PPO`, `Rollout Distilled`) into a single ~1 ms "council of experts" so individual blind spots cancel out.

1. **Soft Probability Ensemble (`rl_ensemble_soft`, #1 Overall Champion):**
   - Converts each of the 5 members' legal-action scores/logits into calibrated probabilities (including `TDValueBot.score_draw_options()` on `DRAW`) and averages them (`sum(p_i) / 5`).
   - Leads our Two-Stage OCO Benchmark at **`1031.0 ± 20.9` BT-Elo** and **`+3.24 / 100` Excess Advantage** (**`54.7%` decisive win rate, `51.61% ± 0.59%`, McNemar $z = +2.75$, $p < 0.006$**) — also serves as the top tier of **Auto-Match by Elo**!
2. **Mode / Majority Vote Ensemble (`rl_ensemble_mode`, #3 Overall):**
   - Each of the 5 members casts one vote for its #1 legal action (`argmax`), breaking ties via soft consensus probability.
   - Finishes **#3 at `1027.4 ± 19.9` BT-Elo (`+1.92/100`)** with **`23.1%` Nash Equilibrium weight** (forming an unexploitable `84.4%` Nash core alongside #2 `Double DQN`!).

---

## Two-Stage OCO Official Leaderboard (18 Bots, ~102,000 Evaluation Games)

Every bot played **5,000 paired duplicate anchor games** vs. our Standard Baseline Pool (`50% Heuristic + 50% Tree 1-Level`), followed by **10 adaptive Online Frank-Wolfe D-Optimal + Top-Tier CI-Boost rounds (`12,000` direct H2H games, $\log\det(I): 80.89 \to 88.98$)** and **Hedge Nash Averaging** (`max_nontransitivity_z = 1.62`, confirming a predominantly transitive meta). See **[`docs/RANKING.md`](RANKING.md)** for full methodology.

| Rank | Strategy | Category | BT-Elo (±95% CI) | Excess / 100 | Decisive Win% | McNemar $z$ | Nash % | Speed / Move |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **Ensemble Soft (`rl_ensemble_soft`)** | Ensemble | **1031.0 ± 20.9** | **+3.24** | **54.7%** | **+2.75** | 1.2% | ~1 ms |
| **#2** | **Double DQN (`rl_q_learning`)** | PyTorch RL | **1028.6 ± 18.0** | **+2.08** | 53.2% | +1.82 | **61.3%** | ~0.2 ms |
| **#3** | **Ensemble Mode (`rl_ensemble_mode`)** | Ensemble | **1027.4 ± 19.9** | **+1.92** | 52.8% | +1.63 | **23.1%** | ~1 ms |
| **#4** | **PPO (`rl_policy_gradient`)** | PyTorch RL | **1022.0 ± 18.1** | **+2.60** | 53.7% | **+2.19** | 4.7% | ~0.2 ms |
| **#5** | **AlphaZero-Lite (`rl_alphazero`)** | RL + Search | **1018.1 ± 20.0** | +1.20 | 51.8% | +1.04 | 0.9% | ~3 ms |
| #6 | Tree 2-Ply (`tree_2ply`) | Classical | 1016.0 ± 24.5 | +1.44 | 52.3% | +1.29 | 3.3% | ~25 ms |
| #7 | TD Value (`rl_td_value`) | PyTorch RL | 1012.2 ± 20.1 | +1.44 | 52.2% | +1.26 | 0.6% | ~1 ms |
| #8 | 🎯 Bold Collector (`bold_collector`) | Personality | 1006.5 ± 20.1 | +1.00 | 51.7% | +0.93 | 0.7% | <0.2 ms |
| #9 | ⚡ Speed Runner (`speed_runner`) | Personality | 1005.0 ± 28.4 | +0.36 | 50.8% | +0.37 | 1.0% | ~3 ms |
| #10 | X-Ray GRPO (`rl_grpo_xray`) | PyTorch RL | 1002.2 ± 21.7 | +0.84 | 51.2% | +0.72 | 0.7% | ~0.2 ms |
| #11 | Distilled (`rl_distilled`) | PyTorch RL | 1002.0 ± 22.9 | +0.20 | 50.3% | +0.17 | 0.8% | ~0.2 ms |
| #12 | Tree 1-Ply (`tree_1ply`) | Baseline | 1001.3 ± 6.0 | +0.16 | 50.5% | +0.20 | 0.8% | ~3 ms |
| #13 | Heuristic (`heuristic`) | Baseline | 998.7 ± 6.0 | -0.16 | 49.5% | -0.20 | 0.8% | <0.2 ms |
| #14 | Belief Search (`ismcts`) | Classical | 933.9 ± 21.1 | -8.12 | 40.6% | -6.17 | 0.1% | ~15 ms |
| #15 | DeepSets (`rl_deepsets`) | PyTorch RL | 922.7 ± 22.1 | -8.72 | 39.1% | -6.91 | 0.0% | ~0.4 ms |
| #16 | 🛡️ Defensive Blocker (`defensive_blocker`) | Personality | 917.1 ± 28.1 | -5.92 | 38.2% | -5.91 | 0.0% | <0.2 ms |
| #17 | Beginner (`novice`) | Starter | -100.3 ± 170.0 | -89.48 | 0.2% | -47.21 | 0.0% | <0.1 ms |
| #18 | Random (`random`) | Starter | -929.3 ± 293.2 | -99.76 | 0.0% | -49.94 | 0.0% | <0.1 ms |

---

## Try Them Yourself (No Browser Needed)

```bash
# Pit any two bots head-to-head on duplicated deals
python3 -m scripts.evaluate --bot-a rl_ensemble_soft --bot-b rl_q_learning --games 60

# Train TD Value, Double DQN, DeepSets, PPO, & AlphaZero-Lite (2P/3P/4P, 100,000 games)
python3 -m scripts.league --generations 10 --games-per-gen 10000

# Train X-Ray GRPO & Rollout Teacher Distillation
python3 -m scripts.train_variance_reduced --grpo-batches 10 --games-per-batch 10000 --distill-iters 3 --distill-states 600 --distill-worlds 16

# Recompute the Two-Stage Official Advantage + Online Frank-Wolfe OCO Leaderboard
python3 -m scripts.benchmark_advantage --pairs-per-opp 1250 --oco-rounds 10

# Render all 5 animated ManimCommunity explainer videos (zero LaTeX required):
# pip install -r requirements-viz.txt
python3 -m animations.render_all --quality high

# Inspect live Bot Brain probabilities, OCO Leaderboard, & Training Progression in browser:
# Start python3 app.py and visit http://localhost:7171/league
```

---

## Animated RL & OCO Explainers (`animations/`, ManimCommunity)

Want to *watch* how these algorithms work visually? The `animations/` directory contains **5 modular [ManimCommunity](https://github.com/ManimCommunity/manim/) scripts** (pure Pango text + Unicode math — zero LaTeX install needed):

1. [`animations/scene_01_features.py`](../animations/scene_01_features.py) (`SuitInvariantFeaturesScene`) — Suit symmetry, 10-way hand splits, live vs. buried outs, fair opponent memory, 30/34-dim structural + 3P/4P features, and `CardMLP(34→64→64→1)`.
2. [`animations/scene_02_td_and_ddqn.py`](../animations/scene_02_td_and_ddqn.py) (`ValueAndDDQNScene`) — Monte Carlo noise vs. `0.5`-centered Target-Net TD bootstrapping (`+1.44/100`), batched afterstate scoring, and Double DQN's overestimation fix (**#2, `1028.6` BT-Elo, `61.3%` Nash**).
3. [`animations/scene_03_ppo_and_grpo.py`](../animations/scene_03_ppo_and_grpo.py) (`PolicyGradientAndXRayGRPOScene`) — PPO's `[0.8, 1.2]` clipping wall (**#4, `+2.60/100`**), X-Ray Critic fairness proof (60-dim training vs. blind 34-dim inference + `0.35` mirror blend), and 16-world CRN Rollout Distillation.
4. [`animations/scene_04_alphazero_and_ensemble.py`](../animations/scene_04_alphazero_and_ensemble.py) (`AlphaZeroAndEnsembleScene`) — AlphaZero-Lite (`0.90·V + 0.10·P` + opponent-turn survival risk, **#5, `1018.1` BT-Elo**), Top-5 Soft Prob (**#1, `+3.24/100`, $z=+2.75$**) vs. Mode Vote ensembles, and the official 18-bot leaderboard finale.
5. [`animations/scene_05_oco_ranking.py`](../animations/scene_05_oco_ranking.py) (`OCORankingScene`) — Paired duplicate-deal variance cancellation (`1/(2q)`), Star vs. Path vs. D-Optimal comparison graphs, Fisher Information curve `p(1−p)` + Online Frank-Wolfe shrinking 95% CIs, and Approximate Nash Averaging via Hedge.

---

## Student Challenges

1. **Upgrade `DeepSetsBot` with Pairwise Self-Attention:** Add a 1-layer multi-head self-attention block between the 6 card embeddings in [`ml/deepsets_bot.py`](../ml/deepsets_bot.py) so cards can directly discover 3-card sets and runs without explicit 10-split enumeration — can it surpass `Heuristic`?
2. **Neural Leaf Values for `ISMCTSBot`:** Replace `HeuristicBot.score_hand()` inside [`bots/ismcts_bot.py`](../bots/ismcts_bot.py) with `TDValueBot.predict_batch()` and measure whether belief-weighted neural search beats `AlphaZero-Lite` (`1018.1` BT-Elo)!
3. **Pure D-Optimal vs. Top-Tier CI-Boost:** Compare `--oco-cost-exp 0.0` vs `0.5` in [`scripts/benchmark_advantage.py`](../scripts/benchmark_advantage.py) and inspect how Fisher `log det(I)` and `#1 vs #2` CI width trade off per CPU-second.
